# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Numerics of the FlexAttention kernels, launched directly on BlockMask
metadata and checked against eager fp64 attention. PyTorch's lowering tests
cover mods, layouts, block sizes and routing; these sweep shapes, head dims,
dtypes and masks over the 128x128 blocks the kernels take."""

import math

import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("FlexAttention kernels need a GPU", allow_module_level=True)

from torch.nn.attention.flex_attention import create_block_mask  # noqa: E402

import flydsl.compiler as flyc  # noqa: E402
from flydsl.kernels.flex_attention import (  # noqa: E402
    build_flex_attn_bwd_module,
    build_flex_attn_fwd_module,
)
from flydsl.kernels.flex_attention.bwd_utils import (  # noqa: E402
    MASK_TRAVERSAL_BLOCK_LIST,
    classify_mask_traversal,
)
from flydsl.kernels.flex_attention.plan import backward_plan, forward_single_pass  # noqa: E402
from flydsl.kernels.flex_attention.split_bwd_common import tile_width_for  # noqa: E402
from flydsl.kernels.flex_attention.split_bwd_dkdv import build_split_bwd_dkdv  # noqa: E402
from flydsl.kernels.flex_attention.split_bwd_dq import build_split_bwd_dq  # noqa: E402
from flydsl.kernels.flex_attention.target import FLEX_ARCH  # noqa: E402

pytestmark = [
    pytest.mark.l2_device,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != FLEX_ARCH,
        reason=f"FlexAttention kernels target {FLEX_ARCH}",
    ),
]

LOG2E = math.log2(math.e)
DTYPES = {torch.bfloat16: "bf16", torch.float16: "fp16"}
bf16, fp16 = torch.bfloat16, torch.float16


def _program(build):
    """Mask bytecode from ``build(op)``; ``op`` appends an instruction and
    returns its register. Registers 0-3 hold b, h, q_idx and kv_idx."""
    instructions = []

    def op(*instruction):
        instructions.append(instruction)
        return 3 + len(instructions)

    output = build(op)
    return tuple(instructions), output


def _mask(kind, seq_q, seq_kv):
    """``(mask_mod, (program, output))`` of ``kind``; offset masks are bottom-right."""
    offset = seq_kv - seq_q
    if kind == "dense":
        return lambda b, h, q, kv: q >= 0, _program(lambda op: op("const_bool", True))
    if kind == "causal":
        return lambda b, h, q, kv: q >= kv, _program(lambda op: op("ge", 2, 3))
    if kind == "bottom_right":
        return lambda b, h, q, kv: q + offset >= kv, _program(
            lambda op: op("ge", op("add", 2, op("const_i32", offset)), 3)
        )
    if kind.startswith("window"):
        size = int(kind[len("window") :] or 1000)

        def window(op):
            shifted = op("add", 2, op("const_i32", offset))
            near = op("lt", op("sub", shifted, 3), op("const_i32", size))
            return op("and", op("ge", shifted, 3), near)

        return lambda b, h, q, kv: (q + offset >= kv) & (q + offset - kv < size), _program(window)
    if kind.startswith("document"):
        size = int(kind[len("document") :] or 300)

        def document(op):
            width = op("const_i32", size)
            same = op("eq", op("floordiv", 2, width), op("floordiv", 3, width))
            return op("and", same, op("ge", 2, 3))

        return lambda b, h, q, kv: (q // size == kv // size) & (q >= kv), _program(document)
    if kind == "empty_rows":
        return lambda b, h, q, kv: kv + 200 <= q, _program(lambda op: op("le", op("add", 3, op("const_i32", 200)), 2))
    if kind == "skip_rows":

        def skip_rows(op):
            row = op("remainder", 2, op("const_i32", 64))
            return op("and", op("ge", 2, 3), op("ne", row, op("const_i32", 7)))

        return lambda b, h, q, kv: (q >= kv) & (q % 64 != 7), _program(skip_rows)
    if kind == "per_head_window":
        # Each query head h keeps (h % 2 + 1) * 128 keys, so heads get their own lists.
        def per_head(op):
            width = op(
                "mul", op("add", op("remainder", 1, op("const_i32", 2)), op("const_i32", 1)), op("const_i32", 128)
            )
            return op("and", op("ge", 2, 3), op("lt", op("sub", 2, 3), width))

        return lambda b, h, q, kv: (q >= kv) & (q - kv < (h % 2 + 1) * 128), _program(per_head)
    if kind == "block_sparse":
        # Keeps whole 128x128 blocks, so only the block lists select keys.
        def block_sparse(op):
            blocks = op(
                "add",
                op("floordiv", 2, op("const_i32", 128)),
                op("mul", op("floordiv", 3, op("const_i32", 128)), op("const_i32", 2)),
            )
            return op("ne", op("remainder", blocks, op("const_i32", 3)), op("const_i32", 0))

        return lambda b, h, q, kv: (q // 128 + kv // 128 * 2) % 3 != 0, _program(block_sparse)
    raise AssertionError(kind)


class Case:
    def __init__(self, shape, dims=(128, 128), mask="causal", dtype=bf16, *, mask_heads=1, **options):
        self.batch, self.q_heads, self.kv_heads, self.seq_q, self.seq_kv = shape
        self.qk_dim, self.v_dim = dims
        self.mask, self.dtype, self.mask_heads = mask, dtype, mask_heads
        self.options = options

    def inputs(self, seed=0):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        shapes = (
            (self.q_heads, self.seq_q, self.qk_dim),
            (self.kv_heads, self.seq_kv, self.qk_dim),
            (self.kv_heads, self.seq_kv, self.v_dim),
        )
        return tuple(
            torch.randn(self.batch, h, s, d, device="cuda", dtype=self.dtype, generator=generator) for h, s, d in shapes
        )

    def block_mask(self):
        mask_mod, _ = _mask(self.mask, self.seq_q, self.seq_kv)
        return create_block_mask(mask_mod, 1, self.mask_heads, self.seq_q, self.seq_kv, device="cuda")

    def allowed(self):
        mask_mod, _ = _mask(self.mask, self.seq_q, self.seq_kv)
        return _expand_mask(mask_mod, self.batch, self.q_heads, self.seq_q, self.seq_kv)


def _expand_mask(mask_mod, batch, heads, seq_q, seq_kv):
    b, h, q, kv = (
        torch.arange(n, device="cuda").view(*(n if i == j else 1 for j in range(4)))
        for i, n in enumerate((batch, heads, seq_q, seq_kv))
    )
    return mask_mod(b, h, q, kv).expand(batch, heads, seq_q, seq_kv)


def _metadata(block_mask):
    return (block_mask.kv_num_blocks, block_mask.kv_indices, block_mask.full_kv_num_blocks, block_mask.full_kv_indices)


def _launch(launch, *tensors):
    launch(*(flyc.from_torch_tensor(t) for t in tensors), torch.cuda.current_stream())
    torch.cuda.synchronize()


def _reference(query, key, value, allowed, scale, grad_out=None, grad_lse=None, dtype=torch.float64):
    """Output, natural-log LSE and, given ``grad_out``, (dQ, dK, dV), one KV
    head at a time; fully masked rows get zeros and a -inf LSE."""
    group = query.size(1) // key.size(1)
    out = torch.empty(*query.shape[:3], value.size(-1), device="cuda", dtype=dtype)
    lse = torch.empty(query.shape[:3], device="cuda", dtype=dtype)
    grads = [torch.empty_like(t, dtype=dtype) for t in (query, key, value)]
    for b in range(query.size(0)):
        for g in range(key.size(1)):
            heads = slice(g * group, (g + 1) * group)
            inputs = [
                t[b, s].to(dtype).requires_grad_(grad_out is not None)
                for t, s in zip((query, key, value), (heads, g, g))
            ]
            q, k, v = inputs
            with torch.set_grad_enabled(grad_out is not None):
                scores = (q @ k.transpose(-2, -1) * scale).masked_fill(~allowed[b, heads], -math.inf)
                row_lse = scores.logsumexp(-1)
                row_out = torch.exp(scores - row_lse.unsqueeze(-1)).nan_to_num(0.0) @ v
            out[b, heads], lse[b, heads] = row_out.detach(), row_lse.detach()
            if grad_out is None:
                continue
            loss = (row_out * grad_out[b, heads].to(dtype)).sum()
            if grad_lse is not None:
                loss = loss + (row_lse.masked_fill(row_lse.isinf(), 0) * grad_lse[b, heads].to(dtype)).sum()
            for grad, part, s in zip(grads, torch.autograd.grad(loss, inputs), (heads, g, g)):
                grad[b, s] = part
    return out, lse, grads


def _assert_close(actual, reference, golden, atol=0.03, rtol=0.03):
    """``actual`` is within ``atol``/``rtol`` of the fp64 ``golden``, plus twice
    the low-precision ``reference``'s error at each element up to that
    tolerance again, and about as accurate as ``reference`` overall."""
    assert actual.shape == golden.shape and actual.dtype == reference.dtype
    golden = golden.double()
    finite = golden.isfinite()
    assert torch.equal(actual.isfinite(), finite), "non-finite elements differ"
    assert torch.equal(actual.double()[~finite], golden[~finite])
    error = (actual.double() - golden)[finite]
    reference_error = (reference.double() - golden)[finite]
    tolerance = atol + rtol * golden[finite].abs()
    excess = error.abs() - (tolerance + torch.minimum(2 * reference_error.abs(), tolerance))
    assert (excess <= 0).all(), f"error exceeds its bound by up to {excess.max().item():.4g}"
    bound = 1.5 * reference_error.norm().item() + 1e-3 * golden[finite].norm().item()
    assert error.norm().item() <= bound, f"error norm {error.norm().item():.4g} exceeds {bound:.4g}"


def _forward(case, query, key, value, metadata):
    _, (program, output) = _mask(case.mask, case.seq_q, case.seq_kv)
    single_pass = forward_single_pass(case.qk_dim, case.v_dim)
    launch = build_flex_attn_fwd_module(
        batch_size=case.batch,
        num_q_heads=case.q_heads,
        num_kv_heads=case.kv_heads,
        seq_q=case.seq_q,
        seq_kv=case.seq_kv,
        qk_head_dim=case.qk_dim,
        v_head_dim=case.v_dim,
        block_mask_batch=metadata[0].size(0),
        block_mask_heads=metadata[0].size(1),
        num_q_blocks=metadata[0].size(2),
        max_partial_blocks=metadata[1].size(-1),
        max_full_blocks=metadata[3].size(-1),
        sparse_q_block_size=128,
        sparse_kv_block_size=128,
        mask_program=program,
        mask_program_output=output,
        scale=case.qk_dim**-0.5,
        output_stats_in_log2=True,
        dtype=DTYPES[case.dtype],
        single_pass=single_pass,
    )
    lse, max_scores = (torch.empty(query.shape[:3], device="cuda") for _ in range(2))
    out = torch.empty(*query.shape[:3], case.v_dim, device="cuda", dtype=case.dtype)
    _launch(launch, query, key, value, lse, max_scores, *metadata, out)
    return out, lse / LOG2E


def _backward(case, query, key, value, out, lse, grad_out, grad_lse, metadata):
    """dQ, dK and dV from the fused backward; ``lse`` is natural-log."""
    dense = case.mask == "dense"
    program, output = ((), 0) if dense else _mask(case.mask, case.seq_q, case.seq_kv)[1]
    traversal = classify_mask_traversal(program, block_mask_is_dense=dense)
    dq_accum_fp32 = case.options.get("dq_accum_fp32", True)
    plan = backward_plan(
        batch_size=case.batch,
        num_heads=case.q_heads,
        num_kv_heads=case.kv_heads,
        sequence_length=case.seq_q,
        kv_sequence_length=case.seq_kv,
        qk_head_dim=case.qk_dim,
        value_head_dim=case.v_dim,
        mask_traversal=traversal,
        workspace_element_bytes=4 if dq_accum_fp32 else 2,
        strides=tuple(t.stride() for t in (query, key, value, out, grad_out, query, key, value)),
    )
    launch = build_flex_attn_bwd_module(
        case.batch,
        case.q_heads,
        case.seq_q,
        case.qk_dim,
        case.v_dim,
        DTYPES[case.dtype],
        128,
        128,
        scale=case.qk_dim**-0.5,
        max_partial_blocks=metadata[1].size(-1),
        max_full_blocks=metadata[3].size(-1),
        block_mask_batch=metadata[0].size(0),
        block_mask_heads=metadata[0].size(1),
        mask_program=program,
        mask_program_output=output,
        block_mask_is_dense=dense,
        lse_in_log2=True,
        dq_accum_fp32=dq_accum_fp32,
        num_kv_heads=case.kv_heads,
        kv_sequence_length=case.seq_kv,
        has_grad_logsumexp=grad_lse is not None,
        plan=plan,
    )
    padded = -(-case.seq_q // 128) * 128
    rows = case.batch * case.q_heads
    # Delta holds the stored-LSE gradient on entry; the kernel adds rowsum(dO * O).
    delta = torch.zeros(rows, padded, device="cuda")
    if grad_lse is not None:
        delta[:, : case.seq_q] = grad_lse.reshape(rows, -1) / LOG2E
    q_chunks, kv_chunks = (-(-n // 128) for n in (case.seq_q, case.seq_kv))
    if traversal != MASK_TRAVERSAL_BLOCK_LIST:
        q_chunks = kv_chunks = 1
    scratch = [
        torch.zeros(numel, dtype=torch.int32, device="cuda")
        for numel in (rows * kv_chunks, rows * kv_chunks * q_chunks) * 2
    ]
    workspace = torch.empty(
        rows * plan["dq_partitions"] * padded * case.qk_dim,
        device="cuda",
        dtype=torch.float32 if dq_accum_fp32 else case.dtype,
    )
    grads = [torch.empty_like(t) for t in (query, key, value)]
    tensors = (query, key, value, out, (lse * LOG2E).contiguous(), grad_out, *grads, *metadata)
    _launch(launch, *tensors, delta.view(-1), *scratch, *[metadata[0]] * 4, workspace)
    return grads


def _split_backward(case, query, key, value, out, lse, grad_out, grad_lse):
    """dQ, dK and dV from the split dQ and dK/dV kernels, which take Q, K, V
    and dO zero-padded to one tile width and support causal and window masks."""
    width = tile_width_for(max(case.qk_dim, case.v_dim))
    window = {"dense": None, "causal": case.seq_q}.get(case.mask)
    if window is None and case.mask.startswith("window"):
        window = int(case.mask[len("window") :])
    padded = [F.pad(t, (0, width - t.size(-1))).contiguous() for t in (query, key, value, grad_out)]
    delta = (grad_out.float() * out.float()).sum(-1)
    if grad_lse is not None:
        delta = delta - grad_lse
    rows = ((lse * LOG2E).reshape(-1, case.seq_q).contiguous(), delta.reshape(-1, case.seq_q).contiguous())
    options = dict(
        head_dim=width,
        num_heads=case.q_heads,
        num_kv_heads=case.kv_heads,
        causal=window is not None,
        window=window is not None,
        dtype_str="bf16" if case.dtype == bf16 else "f16",
    )
    kwargs = dict(
        seqlen_k=case.seq_kv,
        scale=case.qk_dim**-0.5,
        window=None if window is None else (window - 1, 0),
        stream=torch.cuda.current_stream(),
    )
    grads = [torch.empty_like(t) for t in padded[:3]]
    build_split_bwd_dq(**options)(*padded, grads[0], *rows, case.batch, case.seq_q, **kwargs)
    build_split_bwd_dkdv(**options)(*padded, *grads[1:], *rows, case.batch, case.seq_q, **kwargs)
    torch.cuda.synchronize()
    return [grad[..., : t.size(-1)] for grad, t in zip(grads, (query, key, value))]


def _cases(**cases):
    return [pytest.param(case, id=name, marks=case.options.pop("marks", ())) for name, case in cases.items()]


# Decode (Sq < 128) packs a GQA group's rows into one tile; prefill runs 128-row tiles.
FORWARD_CASES = _cases(
    **{
        f"d{qk}_v{v}": Case((1, 4, 2, 384, 384), (qk, v))
        for qk, v in ((64, 64), (64, 256), (96, 96), (128, 64), (128, 256), (192, 128), (256, 256))
    },
    **{
        f"wide_d{qk}_v{v}": Case((1, 4, 2, 512, 512), (qk, v), "document")
        for qk, v in ((384, 384), (512, 512), (128, 384), (512, 256))
    },
    fp16_d128=Case((1, 4, 2, 384, 384), (128, 128), dtype=fp16),
    fp16_gqa_decode_d128=Case((1, 16, 4, 4, 2048), (128, 128), "bottom_right", fp16),
    gqa_decode_d64=Case((1, 16, 4, 1, 2048), (64, 64), "bottom_right"),
    gqa_decode_d256_v128=Case((1, 16, 4, 4, 2048), (256, 128), "bottom_right", fp16),
    gqa_decode_d512=Case((1, 32, 4, 4, 4096), (512, 512), "bottom_right", fp16),
    gqa_decode_256_rows=Case((1, 32, 2, 16, 2048), (128, 128), "bottom_right"),
    short_kv_decode=Case((1, 8, 8, 3, 100), (256, 256), "bottom_right", fp16),
    mqa_decode_77=Case((1, 4, 1, 1, 77), mask="bottom_right"),
    gqa_decode_300=Case((1, 8, 2, 4, 300), mask="bottom_right"),
    ragged_dense=Case((2, 2, 2, 1000, 1000), mask="dense"),
    ragged_causal=Case((1, 2, 2, 1000, 1000)),
    empty_rows=Case((1, 2, 2, 1000, 1000), mask="empty_rows"),
    skip_rows=Case((1, 2, 2, 512, 512), mask="skip_rows"),
    gqa_dense_long_kv=Case((1, 8, 2, 333, 4097), mask="dense"),
    gqa_window_long_kv=Case((1, 8, 2, 333, 4097), mask="window"),
    causal_long_q=Case((1, 2, 2, 4097, 333)),
    mqa_causal_130=Case((1, 2, 1, 130, 129)),
    document=Case((1, 16, 4, 1000, 1000), (192, 128), "document"),
    per_head_window=Case((1, 4, 2, 512, 512), mask="per_head_window", mask_heads=4),
    block_sparse=Case((1, 4, 2, 1024, 1024), mask="block_sparse"),
    ragged_block_sparse=Case((1, 4, 2, 1000, 1100), mask="block_sparse"),
)


@pytest.mark.parametrize("case", FORWARD_CASES)
def test_forward(case):
    query, key, value = case.inputs()
    out, lse = _forward(case, query, key, value, _metadata(case.block_mask()))
    allowed, scale = case.allowed(), case.qk_dim**-0.5
    golden_out, golden_lse, _ = _reference(query, key, value, allowed, scale)
    low_out, low_lse, _ = _reference(query, key, value, allowed, scale, dtype=torch.float32)
    _assert_close(out, low_out.to(case.dtype), golden_out)
    _assert_close(lse, low_lse, golden_lse, atol=0.01)
    assert not out[golden_lse.isinf()].any()


def _allowed_from_lists(metadata, mask_mod, seq_q, seq_kv):
    """The [Sq, Sk] keys one BlockMask head row selects: full blocks whole and
    partial blocks where ``mask_mod`` holds."""
    counts, partial, full_counts, full = (t[0, 0].tolist() for t in metadata)
    q, kv = torch.arange(seq_q, device="cuda")[:, None], torch.arange(seq_kv, device="cuda")
    elements = mask_mod(0, 0, q, kv).expand(seq_q, seq_kv)
    allowed = torch.zeros(seq_q, seq_kv, dtype=torch.bool, device="cuda")
    for q_block in range(len(counts)):
        rows = slice(q_block * 128, (q_block + 1) * 128)
        for block in full[q_block][: full_counts[q_block]]:
            allowed[rows, block * 128 : (block + 1) * 128] = True
        for block in partial[q_block][: counts[q_block]]:
            columns = slice(block * 128, (block + 1) * 128)
            allowed[rows, columns] = elements[rows, columns]
    return allowed


@pytest.mark.parametrize(
    "case",
    _cases(
        gqa=Case((1, 4, 2, 512, 512)),
        gqa_d192_long=Case((1, 16, 4, 8192, 8192), (192, 192), marks=pytest.mark.large_shape),
    ),
)
def test_forward_reads_full_and_partial_lists(case):
    """In each group of four Q blocks the first three list one causal partial
    block, the second and third also full block 0, and the fourth none."""
    groups = case.seq_q // 512
    metadata = (
        torch.tensor([[[1, 1, 1, 0] * groups]], device="cuda", dtype=torch.int32),
        torch.tensor([[[[0], [1], [2], [0]] * groups]], device="cuda", dtype=torch.int32),
        torch.tensor([[[0, 1, 1, 0] * groups]], device="cuda", dtype=torch.int32),
        torch.zeros(1, 1, 4 * groups, 1, device="cuda", dtype=torch.int32),
    )
    query, key, value = case.inputs(seed=1)
    out, lse = _forward(case, query, key, value, metadata)
    allowed = _allowed_from_lists(metadata, lambda b, h, q, kv: q >= kv, case.seq_q, case.seq_kv)
    allowed = allowed.expand(1, case.q_heads, -1, -1)
    scale = case.qk_dim**-0.5
    golden_out, golden_lse, _ = _reference(query, key, value, allowed, scale)
    low_out, low_lse, _ = _reference(query, key, value, allowed, scale, dtype=torch.float32)
    _assert_close(out, low_out.to(case.dtype), golden_out)
    _assert_close(lse, low_lse, golden_lse, atol=0.01)
    for start in range(384, case.seq_q, 512):
        assert not out[:, :, start : start + 128].any()


BACKWARD_CASES = _cases(
    d128_dense=Case((1, 2, 2, 256, 256), (128, 128), "dense"),
    d192_causal_dq16=Case((1, 2, 2, 256, 256), (192, 128), dq_accum_fp32=False),
    d192_document=Case((1, 2, 2, 256, 256), (192, 192), "document128"),
    fp16_d128=Case((1, 2, 2, 512, 512), (128, 128), dtype=fp16),
    fp16_d64_mqa=Case((1, 2, 1, 512, 512), (64, 64), dtype=fp16),
    d128_v64=Case((1, 2, 2, 512, 512), (128, 64)),
    fp16_d256_v128_dq16=Case((1, 2, 2, 512, 512), (256, 128), dtype=fp16, dq_accum_fp32=False),
    d64_v256_mqa=Case((1, 2, 1, 512, 512), (64, 256)),
    gqa4_causal_d192_dq16=Case((1, 8, 2, 512, 512), (192, 128), dq_accum_fp32=False),
    gqa8_document=Case((1, 16, 2, 512, 512), mask="document192"),
    gqa4_per_head_window=Case((1, 8, 2, 512, 512), mask="per_head_window", mask_heads=8),
    mqa_dense=Case((1, 4, 1, 256, 256), mask="dense"),
    cross_causal=Case((1, 2, 2, 512, 256)),
    cross_gqa_dense=Case((1, 4, 2, 384, 640), mask="dense"),
    cross_mqa_causal=Case((1, 4, 1, 640, 384)),
    cross_window=Case((1, 2, 2, 256, 1024), mask="window256"),
    ragged_causal=Case((1, 2, 2, 1000, 1000)),
    ragged_gqa_77=Case((1, 4, 2, 77, 77), mask="bottom_right"),
    ragged_gqa_cross=Case((1, 8, 2, 333, 200), mask="bottom_right"),
    ragged_long_kv=Case((1, 2, 2, 256, 1000), mask="bottom_right"),
    skip_rows=Case((1, 2, 2, 512, 512), mask="skip_rows"),
    block_sparse=Case((1, 4, 2, 1024, 1024), mask="block_sparse"),
    ragged_window=Case((1, 4, 2, 1000, 1300), mask="window"),
    # Many KV owners add to each private dQ slot.
    long_causal_d192=Case((1, 16, 16, 16384, 16384), (192, 192), marks=pytest.mark.large_shape),
)


def _backward_inputs(case, grad_lse):
    query, key, value = case.inputs(seed=2)
    generator = torch.Generator(device="cuda").manual_seed(3)
    grad_out = torch.randn(*query.shape[:3], case.v_dim, device="cuda", dtype=case.dtype, generator=generator)
    dlse = torch.randn(query.shape[:3], device="cuda", generator=generator) if grad_lse else None
    allowed, scale = case.allowed(), case.qk_dim**-0.5
    out, lse, low = _reference(query, key, value, allowed, scale, grad_out, dlse, torch.float32)
    *_, golden = _reference(query, key, value, allowed, scale, grad_out, dlse)
    return (query, key, value, out.to(case.dtype), lse, grad_out, dlse), low, golden


@pytest.mark.parametrize("grad_lse", [False, True], ids=["dout", "dlse"])
@pytest.mark.parametrize("case", BACKWARD_CASES)
def test_backward(case, grad_lse):
    inputs, low, golden = _backward_inputs(case, grad_lse)
    grads = _backward(case, *inputs, _metadata(case.block_mask()))
    for actual, expected, exact in zip(grads, low, golden):
        _assert_close(actual, expected.to(case.dtype), exact)
    empty = ~case.allowed().any(-1)
    assert not grads[0][empty].any()


SPLIT_BACKWARD_CASES = _cases(
    d128=Case((2, 4, 4, 512, 512), (128, 128), "dense"),
    d64_causal_ragged=Case((2, 4, 4, 1000, 1000), (64, 64)),
    d96_gqa_causal_long_kv=Case((1, 8, 2, 700, 1300), (96, 96)),
    fp16_mqa_causal_long_q=Case((1, 4, 1, 1300, 700), (128, 128), dtype=fp16),
    qk192_v128=Case((1, 4, 2, 640, 384), (192, 128), "dense"),
    d512=Case((1, 2, 2, 300, 300), (512, 512), "dense"),
    gqa_window_ragged=Case((1, 4, 2, 1000, 1000), (128, 128), "window300"),
    long_causal_d128=Case((1, 16, 16, 16384, 16384), (128, 128), marks=pytest.mark.large_shape),
)


@pytest.mark.parametrize("grad_lse", [False, True], ids=["dout", "dlse"])
@pytest.mark.parametrize("case", SPLIT_BACKWARD_CASES)
def test_split_backward(case, grad_lse):
    inputs, low, golden = _backward_inputs(case, grad_lse)
    grads = _split_backward(case, *inputs)
    for actual, expected, exact in zip(grads, low, golden):
        _assert_close(actual, expected.to(case.dtype), exact)


def test_backward_reads_edited_lists():
    """A causal BlockMask whose full block was dropped attends only the diagonal blocks."""
    case = Case((2, 2, 2, 256, 256))
    counts, partial, full_counts, full = _metadata(case.block_mask())
    metadata = (counts, partial, torch.zeros_like(full_counts), full)
    allowed = _allowed_from_lists(metadata, _mask("causal", 256, 256)[0], 256, 256)
    case.allowed = lambda: allowed.expand(2, 2, -1, -1)
    inputs, low, golden = _backward_inputs(case, grad_lse=False)
    grads = _backward(case, *inputs, metadata)
    for actual, expected, exact in zip(grads, low, golden):
        _assert_close(actual, expected.to(case.dtype), exact)
