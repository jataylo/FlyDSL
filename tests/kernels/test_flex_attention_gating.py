# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""``flex_attention.interface`` gating on ``TensorSpec``s: which inputs each
kernel takes, why it refuses the rest, and how symbolic sizes guard their
choices. None of these compile or launch a kernel."""

import functools
import operator

import pytest
import sympy
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from flydsl.kernels.flex_attention import interface
from flydsl.kernels.flex_attention.interface import TensorSpec
from flydsl.kernels.flex_attention.mask_compiler import MaskCapture, MaskProgram, compile_mask_graph
from flydsl.kernels.flex_attention.plan import forward_plan, forward_value_slice
from flydsl.kernels.flex_attention.target import GFX950_LIMITS
from tests.kernels.test_flex_attention_mask_compiler import _TensorIndexMode

pytestmark = [pytest.mark.l0_backend_agnostic]

bf16, fp16 = torch.bfloat16, torch.float16
CAUSAL = MaskProgram((("ge", 2, 3),), 4, (), ())


def _contiguous(shape):
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))


def _bshd(shape):
    batch, heads, seq, dim = shape
    return (seq * heads * dim, dim, heads * dim, 1)


def _spec(shape, dtype=bf16, stride=None, bshd=False):
    shape = tuple(shape)
    if stride is None:
        stride = _bshd(shape) if bshd else _contiguous(shape)
    return TensorSpec(shape, tuple(stride), dtype)


def _lists(batch=1, heads=1, q_blocks=1, partial=1, full=None, dtype=torch.int32):
    counts = (batch, heads, q_blocks)
    return tuple(
        _spec(shape, dtype)
        for shape in (counts, (*counts, partial), counts, (*counts, partial if full is None else full))
    )


def _causal_lists(seq_q, seq_kv, heads=1, batch=1):
    kv_blocks = -(-seq_kv // 128)
    return _lists(batch, heads, -(-seq_q // 128), kv_blocks, kv_blocks)


def _mask(fn, *captures):
    indices = tuple(torch.tensor(0, dtype=torch.int32) for _ in range(4))
    with _TensorIndexMode():
        graph = make_fx(fn)(*indices, *captures)
    specs = [MaskCapture(tuple(c.shape) or (1,), c.stride() or (1,), c.dtype) for c in captures]
    program, reason = compile_mask_graph(graph, specs)
    assert program is not None, reason
    return program


# --- forward -----------------------------------------------------------------


def _forward(
    q=(1, 64, 512, 128),
    k=(1, 4, 1024, 128),
    v=None,
    *,
    dtype=bf16,
    lists=None,
    mask=CAUSAL,
    mask_heads=1,
    index_width=8,
    bshd=False,
    overrides=(),
    **options,
):
    v = k[:3] + (k[3],) if v is None else v
    specs = {
        "query": _spec(q, dtype, bshd=bshd),
        "key": _spec(k, dtype, bshd=bshd),
        "value": _spec(v, dtype, bshd=bshd),
    }
    specs.update(dict(overrides))
    query, value = specs["query"], specs["value"]
    out_shape = (*query.shape[:3], value.shape[3])
    order = sorted(range(4), key=lambda dim: -query.stride[dim])
    out_stride = [0] * 4
    step = 1
    for dim in reversed(order):
        out_stride[dim] = step
        step *= out_shape[dim]
    out = _spec(out_shape, value.dtype, out_stride)
    if lists is None:
        lists = _lists(1, mask_heads, -(-q[2] // 128), index_width, index_width)
    mods = {key: options.pop(key) for key in ("has_score_mod", "score_mod_buffers") if key in options}
    options = interface.ForwardOptions(scale=q[3] ** -0.5, target_limits=GFX950_LIMITS, **options)
    return interface.forward_config(
        specs["query"], specs["key"], specs["value"], out, lists, options=options, mask=mask, **mods
    )


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        pytest.param({"dtype": torch.float32}, "supports BF16 and FP16 only", id="fp32"),
        pytest.param(
            {"lists": _lists(1, 1, 4, 8, 8, torch.float32)}, "requires int32 BlockMask metadata", id="count_dtype"
        ),
        pytest.param(
            {"q": (4, 8, 512, 128), "k": (2, 2, 512, 128), "index_width": 4},
            "K/V batch of 1 or B",
            id="kv_batch_2_of_4",
        ),
        pytest.param(
            {
                "q": (4, 8, 512, 128),
                "k": (4, 2, 512, 128),
                "overrides": {"key": _spec((4, 2, 512, 128), stride=(65536, 0, 128, 1))},
            },
            "contiguous head dimensions",
            id="zero_head_stride",
        ),
        pytest.param(
            {"q": (1, 2, 1000, 128), "k": (1, 2, 1000, 128), "lists": _lists(1, 1, 7, 8, 8)},
            "ceil(Sq / 128) BlockMask rows",
            id="ragged_prefill_rows",
        ),
        pytest.param(
            {"q": (32, 64, 4, 128), "k": (32, 4, 8192, 128), "mask_heads": 64, "index_width": 16},
            "requires prefill Sq >= 128",
            id="decode_per_q_head_mask",
        ),
        pytest.param(
            {"q": (1, 16, 1, 128), "k": (1, 1, 1 << 24, 128), "index_width": 16},
            "requires every per-head tensor slice to be smaller than 4 GiB",
            id="four_gib_head_slice",
        ),
        pytest.param(
            # BSHD query head slices of 1 GiB; the V-256 output's spans over 4 GiB.
            {
                "q": (1, 32, (1 << 18) + 1024, 64),
                "k": (1, 4, 1024, 64),
                "v": (1, 4, 1024, 256),
                "mask": None,
                "overrides": {"query": _spec((1, 32, (1 << 18) + 1024, 64), bshd=True)},
            },
            "per-head output slice",
            id="wide_value_output_slice_over_4gib",
        ),
    ],
)
def test_forward_rejects(kwargs, reason):
    config, message = _forward(**kwargs)
    assert config is None and reason in message


def test_forward_reads_a_4gib_kv_buffer_through_rebased_head_slices():
    config, reason = _forward((64, 64, 4, 128), (64, 4, 65536, 128), mask_heads=4, index_width=16)
    assert config is not None, reason


# The kernels take 1, Hkv or Hq BlockMask rows; prefill and the backward read
# row h % Hkv of an Hkv-row mask, and decode the rows the lowering merges per KV head.
@pytest.mark.parametrize("seq_q", [4, 256])
@pytest.mark.parametrize("mask_heads", [1, 2, 3, 4])
def test_gqa_block_mask_heads(seq_q, mask_heads):
    q, k = (1, 4, seq_q, 128), (1, 2, 256, 128)
    supported = mask_heads != 3
    config, reason = _forward(q, k, mask_heads=mask_heads, index_width=2)
    assert (config is not None) == (supported and (seq_q >= 128 or mask_heads < 4)), reason
    config, reason = _backward(q, k, lists=_lists(1, mask_heads, -(-seq_q // 128), 2, 2))
    assert (config is not None) == supported, reason
    if not supported:
        assert "1, KV heads or Q heads" in reason


@pytest.mark.parametrize(
    "enabled,q_heads,seq_q,expected",
    [(True, 8, 16384, True), (False, 8, 16384, False), (True, 8, 8192, False), (True, 4, 16384, False)],
)
def test_head_slow_order(enabled, q_heads, seq_q, expected):
    config, reason = _forward((1, q_heads, seq_q, 128), (1, q_heads, 1024, 128), head_slow_order=enabled)
    assert config is not None, reason
    assert config.kwargs.get("head_slow_order", False) == expected


@pytest.mark.parametrize(
    "head_dims,reason",
    [
        *(
            pytest.param(dims, None, id=f"qk{dims[0]}_v{dims[1]}")
            for dims in (
                (64, 64),
                (128, 64),
                (96, 96),
                (192, 192),
                (256, 128),
                (256, 256),
                (64, 128),
                (64, 256),
                (96, 128),
                (128, 256),
                (512, 512),
                (384, 384),
                (128, 512),
                (512, 64),
            )
        ),
        *(
            pytest.param(dims, "lowering pads narrower heads", id=f"d{dims[0]}")
            for dims in ((80, 80), (160, 160), (320, 320))
        ),
        pytest.param((576, 512), "head dims up to 512", id="qk576_v512"),
        pytest.param((128, 640), "head dims up to 512", id="qk128_v640"),
    ],
)
def test_head_dims(head_dims, reason):
    qk_dim, v_dim = head_dims
    for seq_q in (512, 4):
        config, message = _forward((1, 8, seq_q, qk_dim), (1, 2, 1024, qk_dim), (1, 2, 1024, v_dim))
        if reason is None:
            assert config is not None, message
            value_slice = forward_value_slice(qk_dim, v_dim, GFX950_LIMITS)
            assert (config.kwargs["qk_head_dim"], config.kwargs["v_head_dim"]) == (qk_dim, value_slice)
            assert config.value_slices == v_dim // value_slice
        else:
            assert config is None and reason in message
    config, message = _backward((1, 2, 256, qk_dim), v_dim=v_dim)
    assert (config is not None) == (reason is None), message
    if reason is not None:
        assert reason in message


@pytest.mark.parametrize(
    "head_dims,expected",
    [
        ((128, 128), (128, 128)),
        ((64, 256), (64, 256)),
        ((80, 80), (96, 96)),
        ((80, 64), (96, 96)),
        ((72, 128), (96, 128)),
        ((160, 160), (192, 192)),
        ((160, 128), (192, 128)),
        ((112, 112), (128, 128)),
        ((32, 32), (64, 64)),
        ((64, 200), (64, 256)),
        ((200, 200), (256, 256)),
        ((512, 512), (512, 512)),
        ((64, 384), (64, 384)),
        ((320, 320), (384, 384)),
        ((448, 448), (512, 512)),
        ((300, 100), (384, 128)),
        ((96, 300), (128, 384)),
        ((448, 40), (512, 64)),
        ((576, 512), None),
        ((64, 513), None),
    ],
)
def test_kernel_head_dims(head_dims, expected):
    assert interface.kernel_head_dims(*head_dims) == expected


# --- dual-wave forward -------------------------------------------------------


def _dualwave(
    *,
    batch=1,
    q_heads=8,
    kv_heads=None,
    seq_q=1024,
    seq_kv=None,
    qk_dim=128,
    v_dim=None,
    dtype=bf16,
    mask=CAUSAL,
    dense=False,
    partial_width=None,
    mask_heads=1,
    overrides=(),
    **options,
):
    kv_heads = q_heads if kv_heads is None else kv_heads
    seq_kv = seq_q if seq_kv is None else seq_kv
    v_dim = qk_dim if v_dim is None else v_dim
    kv_blocks = -(-seq_kv // 128)
    if dense:
        mask = MaskProgram((("const_bool", True),), 4, (), ())
        partial_width = 1 if partial_width is None else partial_width
    partial_width = kv_blocks if partial_width is None else partial_width
    options.setdefault("dualwave_causal", True)
    return _forward(
        (batch, q_heads, seq_q, qk_dim),
        (batch, kv_heads, seq_kv, qk_dim),
        (batch, kv_heads, seq_kv, v_dim),
        dtype=dtype,
        lists=_lists(1, mask_heads, -(-seq_q // 128), partial_width, kv_blocks),
        mask=mask,
        bshd=True,
        overrides=overrides,
        variant="dualwave",
        block_mask_is_dense=dense,
        **options,
    )


def _documents(count):
    docs = tuple(torch.zeros(1024, dtype=torch.int64) for _ in range(count))
    return _mask(
        lambda b, h, q, kv, *docs: functools.reduce(operator.and_, (doc[q] == doc[kv] for doc in docs), q >= kv), *docs
    )


_WIDE_HEAD_DIMS = ((64, 256), (128, 256), (192, 128), (192, 192), (256, 128), (256, 256))
_SCORE_CAPTURES = {"has_score_mod": True, "score_mod_buffers": (_spec((1024,), fp16),) * 5}


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        pytest.param(
            {"overrides": {"query": _spec((1, 8, 1024, 128), stride=(8 * 1024 * 132, 1024 * 132, 132, 1))}},
            "multiples of 8 elements",
            id="unaligned_rows",
        ),
        *(
            pytest.param({"qk_dim": qk, "v_dim": v}, "(QK, V) head dims", id=f"qk{qk}_v{v}")
            for qk, v in ((64, 64), (192, 128), (256, 256), (128, 256), (128, 64), (96, 128))
        ),
        pytest.param(
            {"qk_dim": 96, "overrides": {"key": _spec((1, 8, 1024, 80), bshd=True)}},
            "(QK, V) head dims",
            id="key_narrower_than_query",
        ),
        pytest.param({"seq_q": 256}, "Sk >= 384", id="too_short"),
        pytest.param({"seq_q": 1024, "seq_kv": 256}, "Sk >= 384", id="cross_kv_too_short"),
        pytest.param({"seq_q": 1000, "seq_kv": 383}, "Sk >= 384", id="ragged_kv_too_short"),
        pytest.param({"seq_q": 4, "seq_kv": 4096}, "Sq < 128 to the decode forward", id="decode"),
        pytest.param({"has_score_mod": True}, "only without a BlockMask", id="score_mod_with_causal_block_mask"),
        pytest.param({"mask_heads": 3}, "BlockMask rows per batch and head", id="block_mask_heads_3"),
        pytest.param(
            {"seq_q": 256, "seq_kv": 128 * 8193, "partial_width": 1},
            "at most 8192 128-key blocks",
            id="too_many_kv_blocks",
        ),
        pytest.param({"dense": True, **_SCORE_CAPTURES}, "at most 4 captures", id="score_capture_table"),
        pytest.param({"mask": _documents(5)}, "at most 4 captures", id="mask_capture_table"),
        pytest.param({"q_heads": 8, "kv_heads": 3}, "Hq divisible by Hkv", id="gqa_indivisible"),
        pytest.param({"dtype": torch.float32}, "BF16 or FP16", id="fp32"),
        pytest.param(
            {"dtype": fp16, "overrides": {"value": _spec((1, 8, 1024, 128), bshd=True)}},
            "of one dtype",
            id="mixed_dtypes",
        ),
        *(
            pytest.param({"qk_dim": qk, "v_dim": v}, "and ((64, 256)", id=f"qk{qk}_v{v}_without_wide")
            for qk, v in _WIDE_HEAD_DIMS
        ),
        pytest.param(
            {
                "qk_dim": 192,
                "dualwave_wide": True,
                "mask": _mask(lambda b, h, q, kv, w: (q >= kv) & (q - kv < w), torch.tensor(256, dtype=torch.int64)),
            },
            "widens to int64",
            id="wide_window_capture",
        ),
        pytest.param(
            {"qk_dim": 256, "dualwave_wide": True, "mask": _documents(4)}, "at most 3 captures", id="wide_documents"
        ),
        pytest.param(
            {
                "qk_dim": 256,
                "dualwave_wide": True,
                "dense": True,
                "has_score_mod": True,
                "score_mod_buffers": (_spec((1024,), fp16),) * 4,
            },
            "at most 3 captures",
            id="wide_score_captures",
        ),
        pytest.param(
            {"qk_dim": 256, "dualwave_wide": True, "seq_q": 256, "seq_kv": 128 * 6909, "partial_width": 1},
            "at most 6908 128-key blocks",
            id="wide_too_many_kv_blocks",
        ),
    ],
)
def test_dualwave_rejects(kwargs, reason):
    config, message = _dualwave(**kwargs)
    assert config is None and reason in message


@pytest.mark.parametrize(
    "kwargs,causal",
    [
        pytest.param({"seq_q": 2048, "seq_kv": 1024}, True, id="causal_longer_q"),
        pytest.param({"seq_q": 128, "seq_kv": 2048}, True, id="causal_longer_kv"),
        pytest.param({"seq_q": 1024, "seq_kv": 2048, "dense": True}, False, id="dense_longer_kv"),
        pytest.param({"q_heads": 16, "kv_heads": 4, "seq_q": 512, "seq_kv": 4096}, True, id="causal_gqa"),
        pytest.param({"seq_q": 1000, "dense": True}, False, id="dense_ragged"),
        pytest.param({"seq_q": 1024, "seq_kv": 1050}, True, id="causal_ragged_kv"),
        pytest.param({"batch": 2, "q_heads": 16, "kv_heads": 4, "seq_q": 333, "seq_kv": 1000}, True, id="gqa_ragged"),
        pytest.param({"seq_q": 129, "seq_kv": 384}, True, id="causal_short_ragged"),
        pytest.param({"dtype": fp16, "seq_q": 777, "seq_kv": 1300}, True, id="fp16_ragged_cross"),
    ],
)
def test_dualwave_sequence_lengths_and_dtypes(kwargs, causal):
    config, reason = _dualwave(**kwargs)
    assert config is not None, reason
    batch, q_heads, seq_q = kwargs.get("batch", 1), kwargs.get("q_heads", 8), kwargs.get("seq_q", 1024)
    kv_heads, seq_kv = kwargs.get("kv_heads", q_heads), kwargs.get("seq_kv", seq_q)
    config = config.kwargs
    assert (config["seq_len"], config["kv_seq_len"], config["causal"]) == (seq_q, seq_kv, causal)
    assert config["dtype_str"] == ("f16" if kwargs.get("dtype") == fp16 else "bf16")
    assert config["q_stride"] == _bshd((batch, q_heads, seq_q, 128))
    assert config["k_stride"] == _bshd((batch, kv_heads, seq_kv, 128))


# --- fused backward ----------------------------------------------------------


def _backward(q=(1, 2, 256, 128), k=None, *, v_dim=128, dtype=bf16, lists=None, overrides=(), **options):
    k = q if k is None else k
    shapes = {
        "query": q,
        "key": k,
        "value": (*k[:3], v_dim),
        "out": (*q[:3], v_dim),
        "grad_out": (*q[:3], v_dim),
    }
    specs = {name: _spec(shape, dtype) for name, shape in shapes.items()}
    specs.update(dict(overrides))
    query, key, value = specs["query"], specs["key"], specs["value"]
    grads = (
        _spec(query.shape, dtype),
        _spec((query.shape[0], *key.shape[1:]), dtype),
        _spec((query.shape[0], *value.shape[1:]), dtype),
    )
    if lists is None:
        lists = _causal_lists(q[2], k[2])
    options = interface.BackwardOptions(scale=q[3] ** -0.5, target_limits=GFX950_LIMITS, **options)
    return interface.backward_config(
        query, key, value, specs["out"], specs["grad_out"], *grads, lists, options=options, mask=CAUSAL
    )


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        pytest.param({"q": (1, 3, 256, 128), "k": (1, 2, 256, 128)}, "Q heads divisible by KV heads", id="uneven_gqa"),
        pytest.param(
            {"q": (1, 2, 300, 128), "lists": _lists(1, 1, 2, 2, 2)}, "one BlockMask row per 128 Q rows", id="mask_rows"
        ),
        pytest.param(
            {"overrides": {"value": _spec((1, 2, 128, 128))}}, "K and V to share heads and length", id="kv_mismatch"
        ),
        pytest.param({"lists": _lists(2, 1, 2, 2, 2)}, "BlockMask batch dimension must be 1 or B", id="mask_batch"),
        pytest.param({"overrides": {"out": _spec((1, 2, 128, 128))}}, "OUT shape [B, Hq, Sq, Dv]", id="out_shape"),
        pytest.param(
            {"overrides": {"grad_out": _spec((1, 2, 256, 128), fp16)}},
            "grad_out in the query dtype",
            id="grad_out_dtype",
        ),
        pytest.param(
            {"q": (4, 8, 512, 128), "k": (2, 2, 512, 128), "lists": _causal_lists(512, 512)},
            "K/V batch of 1 or the Q batch",
            id="kv_batch_2_of_4",
        ),
        pytest.param(
            {
                "q": (4, 8, 512, 128),
                "k": (4, 2, 512, 128),
                "lists": _causal_lists(512, 512),
                "overrides": {"key": _spec((4, 2, 512, 128), stride=(65536, 0, 128, 1))},
            },
            "contiguous head dimensions",
            id="zero_head_stride",
        ),
        pytest.param(
            {"q": (32, 64, 16384, 192), "v_dim": 128, "lists": _causal_lists(16384, 16384)},
            "workspace of at most 16 GiB",
            id="workspace",
        ),
        pytest.param(
            # One dQ slot of a 32-head workspace group exceeds the 32-bit buffer
            # range while the whole workspace is still below 16 GiB.
            {"q": (1, 32, 1366 * 128, 192), "k": (1, 8, 256, 192), "v_dim": 192},
            "fit a 32-bit buffer range",
            id="workspace_view",
        ),
        pytest.param(
            {"q": (1, 1, 16385 * 128, 128), "k": (1, 1, 256, 128)}, "at most 16384 query blocks", id="reverse_lists"
        ),
    ],
)
def test_backward_rejects(kwargs, reason):
    config, message = _backward(**kwargs)
    assert config is None and reason in message


@pytest.mark.parametrize("dtype,expected", [(bf16, "bf16"), (fp16, "fp16")])
def test_dtypes(dtype, expected):
    forward, reason = _forward(dtype=dtype)
    assert forward is not None, reason
    backward, reason = _backward(dtype=dtype)
    assert backward is not None, reason
    assert (forward.kwargs["dtype"], backward.kwargs["dtype_str"]) == (expected, expected)


# --- symbolic sizes ----------------------------------------------------------


def _symbols(*hints):
    from torch._dynamo.source import ConstantSource
    from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

    shape_env = ShapeEnv()
    symbols = [
        shape_env.create_symbol(hint, ConstantSource(f"size_{index}"), dynamic_dim=DimDynamic.DYNAMIC)
        for index, hint in enumerate(hints)
    ]
    return shape_env, symbols, [shape_env.create_symintnode(symbol, hint=None) for symbol in symbols]


def _holds(shape_env, symbols, values):
    replacements = dict(zip(symbols, map(sympy.Integer, values)))
    return all(bool(guard.expr.xreplace(replacements)) for guard in shape_env.guards)


@pytest.mark.parametrize("rows,fits", [(100, True), (6000, False)])
def test_symbolic_block_mask_metadata_fits_32_bit_buffers(rows, fits):
    _, _, (row,) = _symbols(rows)
    counts = TensorSpec((1, 32, row), (32 * row, row, 1), torch.int32)
    indices = TensorSpec((1, 32, row, row), (32 * row * row, row * row, row, 1), torch.int32)
    reason = interface._block_mask_reason((counts, indices, counts, indices))
    assert reason == ("" if fits else "requires BlockMask metadata smaller than 4 GiB")


def test_symbolic_head_slice_guards_32_bit_buffers():
    shape_env, symbols, (seq,) = _symbols(1024)
    query = TensorSpec((1, 2, seq, 128), (2 * seq * 128, seq * 128, 128, 1), bf16)
    assert interface.fits_u32_head_slice(query)
    # A bf16 [S, 128] head slice reaches 4 GiB at S = 2**24.
    assert _holds(shape_env, symbols, [(1 << 24) - 1])
    assert not _holds(shape_env, symbols, [1 << 24])


@pytest.mark.parametrize(
    "hints,heads,expected,same,different",
    [
        # A graph recompiles only for sizes that change a choice: four-wave
        # owners, an aligned Sk or decode.
        pytest.param(
            (3, 1000, 1500),
            (8, 2),
            {"owner_waves": 2, "paired": False},
            (5, 600, 900),
            [(5, 1000, 1500), (3, 1000, 1536), (3, 64, 1500)],
            id="two_wave_ragged_prefill",
        ),
        # Paired rows need 512 CTAs, Sq % 256 = 0 and Sk % 128 = 0, and unroll
        # over at most 32 KV blocks here.
        pytest.param(
            (2, 2048, 2048),
            (32, 8),
            {"owner_waves": 8, "paired": True, "paired_kv_blocks": 32},
            (4, 1024, 3072),
            [(1, 2048, 2048), (2, 2000, 2048), (2, 2048, 1920), (2, 2048, 2000), (2, 2048, 4224)],
            id="paired_prefill",
        ),
    ],
)
def test_forward_plan_guards_its_choices(hints, heads, expected, same, different):
    shape_env, symbols, sizes = _symbols(*hints)
    plan = forward_plan(
        batch_size=sizes[0],
        num_q_heads=heads[0],
        num_kv_heads=heads[1],
        seq_q=sizes[1],
        seq_kv=sizes[2],
        qk_head_dim=128,
        v_head_dim=128,
        target=GFX950_LIMITS,
    )
    assert {name: plan[name] for name in expected} == expected
    assert _holds(shape_env, symbols, hints)
    assert _holds(shape_env, symbols, same)
    for values in different:
        assert not _holds(shape_env, symbols, values), values
