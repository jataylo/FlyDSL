# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Building blocks of the FlexAttention kernels, launched on their own:
buffer views, the dual-wave BlockMask union, capture-table readers, the
split-KV combine, the score_mod math and the backward's LSE gradient over
many dQ slots."""

import itertools
import math

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("FlexAttention kernels need a GPU", allow_module_level=True)

import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from flydsl._mlir.dialects import fly  # noqa: E402
from flydsl.expr.typing import Vector  # noqa: E402
from flydsl.kernels.flex_attention import fwd_dualwave_gfx950 as dualwave  # noqa: E402
from flydsl.kernels.flex_attention import mod_runtime as runtime  # noqa: E402
from flydsl.kernels.flex_attention.bwd_gfx950 import build_flex_attn_bwd_module  # noqa: E402
from flydsl.kernels.flex_attention.bwd_utils import MASK_TRAVERSAL_BLOCK_LIST  # noqa: E402
from flydsl.kernels.flex_attention.plan import backward_plan  # noqa: E402
from flydsl.kernels.flex_attention.split_kv_combine import (  # noqa: E402
    build_flex_attn_split_kv_combine_module,
)
from flydsl.kernels.flex_attention.target import FLEX_ARCH, GFX950_LIMITS  # noqa: E402
from flydsl.kernels.flex_attention.utils import (  # noqa: E402
    CaptureTable,
    layout_extents,
    make_global_view,
    make_score_mod_readers,
    make_tile_score_mod_readers,
)
from tests.kernels.test_flex_attention_kernels import _assert_close  # noqa: E402

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

requires_flex_arch = pytest.mark.skipif(
    torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != FLEX_ARCH,
    reason=f"FlexAttention kernels target {FLEX_ARCH}",
)


@pytest.fixture(autouse=True)
def _no_disk_cache(monkeypatch):
    # FlyDSL's disk cache key leaves out the source of the helpers these kernels call.
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")


def _launch(launch, *args):
    launch(*args, torch.cuda.current_stream())
    torch.cuda.synchronize()


def _tensors(*tensors):
    return tuple(flyc.from_torch_tensor(t) for t in tensors)


# Past 2**26 32-bit elements, a byte bound counted in i32 bits wraps.
@pytest.mark.parametrize("elements", [(1 << 26) + 64, (1 << 27) + 64])
def test_runtime_extent_buffer_views_bound_large_tensors(elements):
    threads = 64

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def copy_kernel(source: fx.Tensor, target: fx.Tensor, start: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        source_view = make_global_view(source, None, layout_extents(source)[0][0], 1)
        target_view = make_global_view(target, None, threads, 1)
        copy_32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        value = fly.copy_atom_call_ssa(
            [Vector.make_type(1, fx.Int32)],
            copy_32,
            fx.slice(fx.logical_divide(source_view, fx.make_layout(1, 1)), (None, start + tid)),
        )
        register = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
        fx.memref_store_vec(value, register)
        fx.copy(copy_32, register, fx.slice(fx.logical_divide(target_view, fx.make_layout(1, 1)), (None, tid)))

    @flyc.jit
    def launch(source: fx.Tensor, target: fx.Tensor, start: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        copy_kernel(source, target, start).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    # Nonzero memory follows the source.
    backing = torch.arange(1, elements + threads + 1, device="cuda", dtype=torch.int32)
    for start in (elements - threads // 2, elements - threads):
        target = torch.full((threads,), -1, device="cuda", dtype=torch.int32)
        source = flyc.from_torch_tensor(backing[:elements]).mark_layout_dynamic()
        _launch(launch, source, flyc.from_torch_tensor(target), start)
        expected = backing[start : start + threads].clone()
        expected[expected > elements] = 0
        assert torch.equal(target, expected)


# A tile past the end of the source, as the last K/V tile of the first K/V
# batch past Sk, must read zeros too.
@pytest.mark.parametrize("offset,dim", [(0, 16), (640, 24), (2048 + 64, 16)])
def test_dualwave_flat_buffer_views_address_memory(offset, dim):
    batch, seq, heads = 2, 16, 4
    elements = batch * seq * heads * dim
    threads = elements // 8
    stats_size = batch * heads * seq

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def copy_kernel(source: fx.Tensor, target: fx.Tensor, stats: fx.Tensor, offset: fx.Int32):
        tid = fx.Index(fx.thread_idx.x)
        # Like a ragged K/V tail: the bound ends where the source does.
        source_view = dualwave.tile_buffer_view(source, fx.Int32(elements), offset)
        target_view = dualwave.flat_buffer_view(target, fx.Int32(elements * 2))
        stats_view = dualwave.flat_buffer_view(stats)
        copy_128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        pack = fly.copy_atom_call_ssa(
            [Vector.make_type(4, fx.Int32)], copy_128, fx.slice(source_view, (None, fx.Int32(tid * 8)))
        )
        register = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
        fx.memref_store_vec(pack, register)
        fx.copy(copy_128, register, fx.slice(target_view, (None, fx.Int32(tid * 8))))
        if tid < stats_size:
            bits = Vector.from_elements([fx.Float32(fx.Int32(tid))], fx.Float32).bitcast(fx.Int32)
            stats_register = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
            fx.memref_store_vec(bits, stats_register)
            fx.copy(
                fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32),
                stats_register,
                fx.slice(stats_view, (None, fx.Int32(tid))),
            )

    @flyc.jit
    def launch(
        source: fx.Tensor, target: fx.Tensor, stats: fx.Tensor, offset: fx.Int32, stream: fx.Stream = fx.Stream(None)
    ):
        copy_kernel(source, target, stats, offset).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    # BHSD views of [B, S, H, D] memory, as the dual-wave kernel receives them;
    # nonzero memory follows the source.
    backing = torch.randn(2, batch, seq, heads, dim, device="cuda").bfloat16()
    source = backing[0]
    target = torch.zeros_like(source)
    stats = torch.full((batch, heads, seq), -1.0, device="cuda")
    _launch(launch, *_tensors(source.transpose(1, 2), target.transpose(1, 2), stats), offset)
    expected = torch.zeros_like(source).flatten()
    expected[: max(elements - offset, 0)] = source.flatten()[offset:]
    assert torch.equal(target.flatten(), expected)
    assert torch.equal(stats.flatten(), torch.arange(stats_size, device="cuda").float())


def _dense_block_states(counts, indices, full_counts, full_indices, kv_blocks):
    """BLOCK_STATE_* per listed (b, h, q block, kv block) of BlockMask lists;
    blocks at or past ``kv_blocks`` are dropped."""
    states = torch.zeros(*counts.shape, kv_blocks + 1, dtype=torch.int8)
    for (count, index), value in (((counts, indices), 1), ((full_counts, full_indices), 2)):
        slots = torch.arange(index.size(-1))
        listed = (slots < count[..., None]) & (index >= 0) & (index < kv_blocks)
        states.scatter_(-1, torch.where(listed, index, kv_blocks).long(), value)
        states[..., kv_blocks] = 0
    return states[..., :kv_blocks]


@pytest.mark.parametrize(
    "q_blocks,kv_blocks,width,rows",
    [
        # Rows with no block, one block at 0, one past it, and a full row.
        pytest.param(4, 5, 5, ((), (0,), (3,), (4, 3, 2, 1, 0)), id="edges"),
        pytest.param(7, 200, 200, None, id="random_multi_chunk"),
    ],
)
def test_dualwave_block_union_matches_lists(q_blocks, kv_blocks, width, rows):
    generator = torch.Generator().manual_seed(q_blocks * kv_blocks)
    shape = (1, 1, q_blocks)
    lists = []
    for full in (False, True):
        # Unsorted, duplicated and out-of-range blocks, garbage past each count.
        counts = torch.randint(0, width + 1, shape, generator=generator)
        indices = torch.randint(-3, kv_blocks + 3, (*shape, width), generator=generator)
        if rows is not None:
            counts.zero_()
            for row, blocks in enumerate(rows):
                if not full:
                    counts[0, 0, row] = len(blocks)
                    indices[0, 0, row, : len(blocks)] = torch.tensor(blocks)
        lists += [counts.int(), indices.int()]
    pairs = -(-q_blocks // 2)
    slots = kv_blocks + 4

    @fx.struct
    class Storage:
        states: fx.Array[fx.Int32, 2 * kv_blocks + 1, 16]
        union: fx.Array[fx.Int32, slots, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def union_kernel(
        counts: fx.Tensor, indices: fx.Tensor, full_counts: fx.Tensor, full_indices: fx.Tensor, union: fx.Tensor
    ):
        lds = fx.SharedAllocator().allocate(Storage).peek()
        state_ptr, union_ptr = (
            dualwave._lds_ptr_from_index(fx.Index(fx.ptrtoint(array.ptr))) for array in (lds.states, lds.union)
        )
        pair = fx.Int32(fx.block_idx.x)
        views = tuple(
            (make_global_view(c, None, q_blocks, 1), make_global_view(i, None, q_blocks * width, 1), fx.Int32(width))
            for c, i in ((counts, indices), (full_counts, full_indices))
        )
        dualwave.build_block_union(
            views,
            pair * fx.Int32(2),
            pair * fx.Int32(2) + fx.Int32(1) < fx.Int32(q_blocks),
            fx.Int32(kv_blocks),
            state_ptr,
            union_ptr,
            kv_blocks,
            512,
        )
        thread = fx.Int32(fx.thread_idx.x)
        if thread < fx.Int32(slots):
            fx.ptr_store(
                dualwave._lds_load_i32(union_ptr, thread),
                fx.add_offset(fx.get_iter(union), pair * fx.Int32(slots) + thread),
            )

    @flyc.jit
    def launch(
        counts: fx.Tensor,
        indices: fx.Tensor,
        full_counts: fx.Tensor,
        full_indices: fx.Tensor,
        union: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        union_kernel(counts, indices, full_counts, full_indices, union).launch(
            grid=(pairs, 1, 1), block=(512, 1, 1), stream=stream
        )

    union = torch.full((pairs, slots), -1, dtype=torch.int32, device="cuda")
    _launch(launch, *_tensors(*(t.cuda() for t in lists), union))
    states = _dense_block_states(*lists, kv_blocks)[0, 0]
    for pair in range(pairs):
        rows_states = states[2 * pair : 2 * pair + 2]
        if rows_states.size(0) == 1:
            rows_states = torch.cat((rows_states, torch.zeros_like(rows_states)))
        listed = (rows_states != 0).any(0).nonzero().flatten().tolist()
        expected = [block | int(rows_states[0, block]) << 24 | int(rows_states[1, block]) << 26 for block in listed]
        if not expected:
            expected = [0, 1]
        elif len(expected) == 1:
            first = listed[0]
            expected = [expected[0], 1] if first == 0 else [first - 1, expected[0]]
        count = int(union[pair, kv_blocks + 2])
        assert union[pair, :count].tolist() == expected


def test_tile_score_mod_readers_match_captures():
    # The last two 32-key tiles read past Sk, partly and wholly.
    seq_q, seq_kv, tiles = 3, 72, 4
    captures = [
        torch.randn(seq_kv, device="cuda"),
        torch.randn(seq_kv, device="cuda").bfloat16(),
        torch.randn(seq_q, device="cuda"),
        torch.randint(-9, 9, (seq_q, seq_kv), device="cuda", dtype=torch.int32),
    ]
    aux = (
        (0, (0, 0, 0, 1), seq_kv),
        (1, (0, 0, 0, 1), seq_kv),
        (2, (0, 0, 1, 0), seq_q),
        (3, (0, 0, seq_kv, 1), seq_q * seq_kv),
    )
    sizes = tuple(capture.numel() for capture in captures)
    dtypes = tuple(str(capture.dtype).removeprefix("torch.") for capture in captures)
    values = tiles * 64 * 16 * len(aux)

    @flyc.kernel(known_block_size=[64, 1, 1])
    def read_kernel(table: fx.Tensor, tiled: fx.Tensor, scalar: fx.Tensor):
        lane = fx.Int32(fx.thread_idx.x)
        tile = fx.Int32(fx.block_idx.x)
        capture_table = CaptureTable(table, sizes, dtypes)
        # Keys as in a 32x32 MFMA accumulator: runs of four per lane half.
        keys = [
            tile * fx.Int32(32) + fx.Int32(element % 4 + 8 * (element // 4)) + lane // fx.Int32(32) * fx.Int32(4)
            for element in range(16)
        ]
        readers = (
            make_tile_score_mod_readers(aux, capture_table, keys, sizes=()),
            make_score_mod_readers(None, aux, capture_table, sizes=()),
        )
        query = lane % fx.Int32(seq_q)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        for element in fx.range_constexpr(16):
            for slot in fx.range_constexpr(len(aux)):
                index = ((tile * fx.Int32(64) + lane) * fx.Int32(16) + fx.Int32(element)) * fx.Int32(
                    len(aux)
                ) + fx.Int32(slot)
                for output, read in zip((tiled, scalar), readers):
                    register = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
                    fx.memref_store_vec(
                        Vector.from_elements([read[slot](fx.Int32(0), fx.Int32(0), query, keys[element])], fx.Float32),
                        register,
                    )
                    fx.copy(
                        store,
                        register,
                        fx.slice(
                            fx.logical_divide(make_global_view(output, None, values, 1), fx.make_layout(1, 1)),
                            (None, index),
                        ),
                    )

    @flyc.jit
    def launch(table: fx.Tensor, tiled: fx.Tensor, scalar: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        read_kernel(table, tiled, scalar).launch(grid=(tiles, 1, 1), block=(64, 1, 1), stream=stream)

    table = torch.tensor([capture.data_ptr() for capture in captures], dtype=torch.int64, device="cuda")
    tiled, scalar = (torch.full((values,), float("nan"), device="cuda") for _ in range(2))
    _launch(launch, *_tensors(table, tiled, scalar))
    lane = torch.arange(64, device="cuda")
    element = torch.arange(16, device="cuda")
    key = (
        torch.arange(tiles, device="cuda")[:, None, None] * 32
        + (element % 4 + 8 * (element // 4))[None, None, :]
        + (lane // 32 * 4)[None, :, None]
    )
    query = (lane % seq_q)[None, :, None].expand_as(key)

    def gather(flat, offset):
        return torch.cat((flat.float(), flat.new_zeros(256).float()))[offset]

    expected = torch.stack(
        [
            gather(captures[0], key),
            gather(captures[1], key),
            captures[2][query],
            gather(captures[3].flatten(), query * seq_kv + key),
        ],
        dim=-1,
    ).flatten()
    assert torch.equal(scalar, expected)
    assert torch.equal(tiled, expected)


def _combine_kv_splits(partials, split_lse, split_max, output, **kwargs):
    """``output`` and the merged log2 LSE and max the combine kernel writes."""
    splits, batch, heads, seq_q, head_dim = partials.shape
    stats = [torch.full((batch, heads + 1, seq_q), 7.0, device="cuda")[:, 1:] for _ in range(2)]
    launch = build_flex_attn_split_kv_combine_module(
        kv_splits=splits,
        batch_size=batch,
        num_heads=heads,
        seq_q=seq_q,
        head_dim=head_dim,
        partial_stride=partials.stride(),
        stats_stride=split_lse.stride(),
        o_stride=output.stride(),
        lse_stride=stats[0].stride(),
        dtype="bf16" if output.dtype == torch.bfloat16 else "fp16",
        **kwargs,
    )
    _launch(launch, *_tensors(partials, split_lse, split_max, *stats, output))
    return output, *stats


@pytest.mark.parametrize(
    "splits,batch,heads,seq_q,head_dim,layout",
    [
        pytest.param(4, 2, 3, 1, 128, "contiguous", id="contiguous"),
        pytest.param(7, 2, 8, 3, 128, "bshd", id="bshd_output"),
        pytest.param(5, 3, 4, 2, 96, "odd_strides", id="odd_strides"),
        pytest.param(33, 2, 2, 4, 256, "fp16", id="fp16_many_splits"),
    ],
)
def test_split_kv_combine_matches_merge(splits, batch, heads, seq_q, head_dim, layout):
    generator = torch.Generator(device="cuda").manual_seed(splits)
    rows = (batch, heads, seq_q)
    if layout == "odd_strides":
        # Odd row strides and a head stride above the batch's.
        storage = torch.randn(splits, heads + 1, batch, seq_q, head_dim + 3, device="cuda")
        partials = storage[:, 1:, :, :, 1 : head_dim + 1].transpose(1, 2)
        split_lse, split_max = (
            torch.randn(splits, heads, batch, seq_q + 1, device="cuda", generator=generator)[..., 1:].transpose(1, 2)
            for _ in range(2)
        )
    else:
        partials = torch.randn(splits, *rows, head_dim, device="cuda", generator=generator)
        split_lse, split_max = (torch.randn(splits, *rows, device="cuda", generator=generator) for _ in range(2))
    split_lse.mul_(8)
    split_max.copy_(split_lse - split_max.abs())
    # Splits without keys leave -inf statistics; their outputs are unread.
    empty = torch.rand(split_lse.shape, device="cuda", generator=generator) < 0.3
    empty[:, 0, 0, 0] = True
    split_lse.masked_fill_(empty, float("-inf"))
    split_max.masked_fill_(empty, float("-inf"))
    partials.masked_fill_(empty[..., None], float("nan"))
    dtype = torch.float16 if layout == "fp16" else torch.bfloat16
    if layout == "bshd":
        output = torch.empty(batch, seq_q, heads, head_dim, device="cuda").to(dtype).transpose(1, 2)
    elif layout == "odd_strides":
        output = torch.empty(batch, heads, seq_q, head_dim + 1, device="cuda").to(dtype)[..., :head_dim]
    else:
        output = torch.empty(*rows, head_dim, device="cuda", dtype=dtype)
    output, lse, max_scores = _combine_kv_splits(partials, split_lse, split_max, output)

    lse64 = split_lse.double()
    weights = torch.exp2(lse64 - lse64.amax(0).nan_to_num(neginf=0.0))
    total = weights.sum(0)
    expected = (torch.where(weights[..., None] > 0, partials.double(), 0.0) * weights[..., None]).sum(
        0
    ) / total.clamp_min(1e-300)[..., None]
    expected_lse = lse64.amax(0).nan_to_num(neginf=0.0) + torch.log2(total)
    assert not output.isnan().any()
    torch.testing.assert_close(output, expected.to(dtype), atol=0.02, rtol=0.01)
    torch.testing.assert_close(lse, expected_lse.float(), atol=1e-5, rtol=1e-6)
    assert torch.equal(max_scores, split_max.amax(0))
    assert torch.isneginf(lse[0, 0, 0])
    assert torch.equal(output[0, 0, 0], torch.zeros_like(output[0, 0, 0]))


def _normalized_attention(scores, v):
    row_max = scores.detach().amax(-1, keepdim=True).nan_to_num(0.0, neginf=0.0)
    weights = torch.exp(scores - row_max)
    return (weights @ v) / weights.sum(-1, keepdim=True).clamp_min(1e-30)


@pytest.mark.parametrize("write_max_scores", [False, True])
def test_split_kv_combine_matches_gqa_attention(write_max_scores):
    """Partials of split key ranges of a GQA attention merge to the full attention."""
    batch, q_heads, kv_heads, seq_q, seq_kv = 3, 8, 2, 2, 1000
    generator = torch.Generator(device="cuda").manual_seed(9)
    query, key, value = (
        torch.randn(batch, h, s, 128, device="cuda", generator=generator).bfloat16()
        for h, s in ((q_heads, seq_q), (kv_heads, seq_kv), (kv_heads, seq_kv))
    )
    positions = torch.arange(seq_kv, device="cuda")
    # Rows of different lengths per head, so the last split has no keys for
    # most heads, and one head of one batch with no keys at all.
    heads = torch.arange(q_heads, device="cuda")[:, None, None]
    keep = positions <= (700 + 37 * heads + torch.arange(seq_q, device="cuda")[:, None])
    keep = keep.expand(batch, -1, -1, -1).clone()
    keep[2, 5] = False
    k, v = (t.float().repeat_interleave(q_heads // kv_heads, dim=1) for t in (key, value))
    scores = (query.float() @ k.transpose(-1, -2) * 0.1).masked_fill(~keep, float("-inf"))
    bounds = [0, 128, 256, 400, 640, 900, seq_kv]
    partials, split_lse, split_max = [], [], []
    for start, end in itertools.pairwise(bounds):
        part = torch.full_like(scores, float("-inf"))
        part[..., start:end] = scores[..., start:end]
        partials.append(_normalized_attention(part, v))
        split_lse.append(part.logsumexp(-1) / math.log(2))
        split_max.append(part.amax(-1) / math.log(2))
    output, lse, max_scores = _combine_kv_splits(
        *(torch.stack(t) for t in (partials, split_lse, split_max)),
        torch.empty_like(query),
        write_max_scores=write_max_scores,
    )
    scores64 = scores.double()
    expected = _normalized_attention(scores64, v.double())
    torch.testing.assert_close(output, expected.to(output.dtype), atol=0.01, rtol=0.01)
    torch.testing.assert_close(lse, (scores64.logsumexp(-1) / math.log(2)).float(), atol=1e-5, rtol=1e-6)
    if write_max_scores:
        torch.testing.assert_close(max_scores, (scores64.amax(-1) / math.log(2)).float())
    else:
        assert torch.equal(max_scores, torch.full_like(max_scores, 7.0))
    assert torch.isneginf(lse[2, 5]).all()
    assert torch.equal(output[2, 5], torch.zeros_like(output[2, 5]))


def _unary_launch(op, blocks):
    @flyc.kernel
    def kernel(x: fx.Tensor, out: fx.Tensor):
        i = fx.Int32(fx.block_idx.x) * fx.Int32(256) + fx.Int32(fx.thread_idx.x)
        fx.get_iter(out)[i] = fx.Float32(op(fx.Float32(fx.get_iter(x)[i])))

    @flyc.jit
    def launch(x: fx.Tensor, out: fx.Tensor, stream: fx.Stream):
        kernel(x, out).launch(grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


def _binary_launch(op, blocks):
    @flyc.kernel
    def kernel(x: fx.Tensor, y: fx.Tensor, out: fx.Tensor):
        i = fx.Int32(fx.block_idx.x) * fx.Int32(256) + fx.Int32(fx.thread_idx.x)
        fx.get_iter(out)[i] = fx.Float32(op(fx.Float32(fx.get_iter(x)[i]), fx.Float32(fx.get_iter(y)[i])))

    @flyc.jit
    def launch(x: fx.Tensor, y: fx.Tensor, out: fx.Tensor, stream: fx.Stream):
        kernel(x, y, out).launch(grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


def test_mod_runtime_atan2_edges():
    values = torch.tensor([0.0, -0.0, 1.0, -1.0, float("inf"), -float("inf"), float("nan"), 0.25], device="cuda")
    y, x = (t.flatten() for t in torch.meshgrid(values, values, indexing="ij"))
    # One block of 256 lanes reads past the 64 pairs into padding.
    y, x = (torch.cat([t, t.new_zeros(256 - t.numel())]).contiguous() for t in (y, x))
    out = torch.empty_like(x)
    _launch(_binary_launch(runtime.atan2, 1), *_tensors(y, x, out))
    expected = torch.atan2(y, x)
    assert torch.equal(out.isnan(), expected.isnan())
    finite = expected.isfinite()
    torch.testing.assert_close(out[finite], expected[finite], atol=1e-5, rtol=1e-5)
    assert torch.equal(torch.signbit(out[expected == 0]), torch.signbit(expected[expected == 0]))


def test_mod_runtime_float_remainder_matches_aten():
    # Tiny dividends of either sign, exact multiples and infinite divisors,
    # then quotients up to 2**100.
    values = torch.tensor(
        [0.0, -0.0, 1e-6, -1e-6, 3.0, -3.0, 61.0, -61.0, 0.1, float("inf"), -float("inf"), 1e10], device="cuda"
    )
    x, y = (t.flatten() for t in torch.meshgrid(values, values, indexing="ij"))
    generator = torch.Generator(device="cuda").manual_seed(0)
    count = 64 * 256 - x.numel()
    divisor = torch.exp2(torch.empty(count, device="cuda").uniform_(-10, 10, generator=generator))
    signs = torch.randint(0, 2, (count,), device="cuda", generator=generator)
    divisor = divisor * (signs * 2 - 1)
    quotient = torch.exp2(torch.empty(count, device="cuda").uniform_(-20, 100, generator=generator))
    fraction = torch.rand(count, device="cuda", generator=generator) - 0.5
    x = torch.cat([x, divisor * quotient * fraction]).contiguous()
    y = torch.cat([y, divisor]).contiguous()
    out = torch.empty_like(x)
    _launch(_binary_launch(runtime.remainder, 64), *_tensors(x, y, out))
    expected = torch.remainder(x, y)
    assert torch.equal(out.isnan(), expected.isnan())
    defined = ~expected.isnan()
    assert torch.equal(out[defined], expected[defined])
    assert torch.equal(out[defined].signbit(), expected[defined].signbit())


@pytest.mark.parametrize(
    "name,low,high",
    [
        ("exp", -104.0, 88.0),
        ("expm1", -20.0, 20.0),
        ("log1p", -0.999, 1e4),
        ("atan", -1e4, 1e4),
        ("asin", -1.0, 1.0),
        ("acos", -1.0, 1.0),
        ("erf", -6.0, 6.0),
        ("erfc", -6.0, 9.0),
        ("asinh", -1e4, 1e4),
        ("acosh", 1.0, 1e4),
        ("atanh", -0.999, 0.999),
        ("tanh", -20.0, 20.0),
        ("sinh", -89.0, 89.0),
        ("cosh", -89.0, 89.0),
        ("sigmoid", -104.0, 80.0),
    ],
)
def test_mod_runtime_math_is_accurate(name, low, high):
    # Tiny arguments and arguments near +-1 catch cancellation, large ones early
    # overflow, and those outside the domain must give NaN; the rest span the domain.
    edges = torch.tensor(
        [1e-30, 1e-12, -1e-8, 1e-6, -1e-4, 1e-3, 1 - 2**-24, -1 + 2**-24]
        + [1 - 2**-20, 1.5, -2.0, 87.0, 89.0, -89.0, 5e36],
        device="cuda",
    )
    x = torch.cat([edges, torch.linspace(low, high, 4096 - len(edges), device="cuda")]).contiguous()
    out = torch.empty_like(x)
    _launch(_unary_launch(getattr(runtime, name), 16), *_tensors(x, out))
    expected = getattr(torch, name)(x.double()).float()
    # Subnormal results may be off by their last bit.
    torch.testing.assert_close(out, expected, atol=2**-149, rtol=2e-6, equal_nan=True)


@requires_flex_arch
@pytest.mark.parametrize("lse_in_log2", [False, True])
def test_block_list_backward_lse_gradient_over_32_dq_slots(lse_in_log2):
    heads, kv_heads, seq_q, seq_kv, dim = 2, 1, 128, 4096, 128
    kv_blocks = seq_kv // 128
    scale = dim**-0.5
    contiguous = (heads * seq_q * dim, seq_q * dim, dim, 1)
    kv_contiguous = (kv_heads * seq_kv * dim, seq_kv * dim, dim, 1)
    plan = backward_plan(
        batch_size=1,
        num_heads=heads,
        num_kv_heads=kv_heads,
        sequence_length=seq_q,
        kv_sequence_length=seq_kv,
        qk_head_dim=dim,
        value_head_dim=dim,
        mask_traversal=MASK_TRAVERSAL_BLOCK_LIST,
        workspace_element_bytes=4,
        strides=(contiguous, kv_contiguous, kv_contiguous) + (contiguous,) * 3 + (kv_contiguous,) * 2,
        target=GFX950_LIMITS,
    )
    assert plan["dq_partitions"] == 32

    # Head h lists blocks 4i + h as full and 4i + h + 1 as partial, so every dQ
    # slot of both heads gets owners and the lists differ per head.
    full, partial = (
        torch.tensor(
            [[block for block in range(kv_blocks) if block % 4 == h + offset] for h in range(heads)],
            dtype=torch.int32,
            device="cuda",
        )
        for offset in (0, 1)
    )
    listed = full.size(-1)

    def padded(indices):
        out = torch.zeros(1, heads, 1, kv_blocks, dtype=torch.int32, device="cuda")
        out[..., :listed] = indices[None, :, None]
        return out

    counts = torch.full((1, heads, 1), listed, dtype=torch.int32, device="cuda")
    allowed = torch.zeros(heads, kv_blocks, dtype=torch.bool, device="cuda")
    allowed.scatter_(1, torch.cat([full, partial], 1).long(), True)
    allowed = allowed.repeat_interleave(128, 1)[None, :, None, :]

    torch.manual_seed(5)
    query, key, value, grad_output = (
        torch.randn(1, h, length, dim, device="cuda", dtype=torch.bfloat16)
        for h, length in ((heads, seq_q), (kv_heads, seq_kv), (kv_heads, seq_kv), (heads, seq_q))
    )
    grad_logsumexp = 4 * torch.randn(1, heads, seq_q, device="cuda")

    def attention_grads(dtype):
        inputs = [t.to(dtype).requires_grad_() for t in (query, key, value)]
        q, k, v = inputs
        k, v = (t.expand(1, heads, -1, -1) for t in (k, v))
        scores = (q @ k.transpose(-2, -1) * scale).masked_fill(~allowed, -math.inf)
        lse = scores.logsumexp(-1)
        out = scores.softmax(-1) @ v
        loss = (out * grad_output.to(dtype)).sum() + (lse * grad_logsumexp.to(dtype)).sum()
        return out, lse, torch.autograd.grad(loss, inputs)

    out, lse, reference = attention_grads(torch.float32)
    _, _, golden = attention_grads(torch.float64)
    log2e = math.log2(math.e)
    logsumexp = (lse * log2e if lse_in_log2 else lse).detach().contiguous()
    # The gradient of the stored LSE, log2(e) times smaller for a log2 LSE.
    delta = (grad_logsumexp / log2e if lse_in_log2 else grad_logsumexp).clone()
    grads = [torch.empty_like(t) for t in (query, key, value)]
    workspace = torch.full((heads * plan["dq_partitions"] * seq_q * dim,), math.nan, device="cuda")
    scratch = [torch.zeros(numel, dtype=torch.int32, device="cuda") for numel in (heads * kv_blocks,) * 4]
    launch = build_flex_attn_bwd_module(
        1,
        heads,
        seq_q,
        dim,
        dim,
        "bf16",
        128,
        128,
        scale=scale,
        max_partial_blocks=kv_blocks,
        max_full_blocks=kv_blocks,
        block_mask_heads=heads,
        mask_program=(("const_bool", True),),
        mask_program_output=4,
        lse_in_log2=lse_in_log2,
        num_kv_heads=kv_heads,
        kv_sequence_length=seq_kv,
        has_grad_logsumexp=True,
        plan=plan,
        target_limits=GFX950_LIMITS,
    )
    metadata = [counts, padded(partial), counts, padded(full)]
    tensors = (query, key, value, out.detach().to(torch.bfloat16), logsumexp, grad_output, *grads, *metadata)
    _launch(launch, *_tensors(*tensors, delta, *scratch, *[counts] * 4, workspace))
    for actual, expected, exact in zip(grads, reference, golden, strict=True):
        _assert_close(actual, expected.to(torch.bfloat16), exact, atol=0.03, rtol=0.03)
