# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""``flex_attention.mask_compiler``: mask_mod FX graphs lower to bytecode that a
Python evaluator of the kernels' semantics runs like eager, or are rejected
with a reason. None of these compile or launch a kernel."""

import operator

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from flydsl.kernels.flex_attention.mask_compiler import MaskCapture, add_block_states, compile_mask_graph
from flydsl.kernels.flex_attention.utils import is_sliding_window_mask_program

pytestmark = [pytest.mark.l0_backend_agnostic]


class _TensorIndexMode(torch.overrides.TorchFunctionMode):
    """Trace ``capture[index]`` with 0-d index tensors to aten.index, as Dynamo does."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.__getitem__:
            index = args[1] if isinstance(args[1], tuple) else (args[1],)
            if all(isinstance(item, torch.Tensor) for item in index):
                return torch.ops.aten.index.Tensor(args[0], list(index))
        return func(*args, **(kwargs or {}))


def _mask_graph(fn, *captures):
    indices = tuple(torch.tensor(0, dtype=torch.int32) for _ in range(4))
    with _TensorIndexMode():
        return make_fx(fn)(*indices, *captures)


def _capture(tensor, **kwargs):
    return MaskCapture(tuple(tensor.shape) or (1,), tensor.stride() or (1,), tensor.dtype, **kwargs)


def _lower(fn, *captures):
    return compile_mask_graph(_mask_graph(fn, *captures), [_capture(c) for c in captures])


_KINDS = {"bool": torch.bool, "i32": torch.int32, "i64": torch.int64, "f32": torch.float32}
_CONSTANTS = {"const_bool": torch.bool, "const_i32": torch.int32, "const_i64": torch.int64, "const_f32": torch.float32}
_BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "floordiv": lambda a, b: torch.div(a, b, rounding_mode="floor"),
    "remainder": torch.remainder,
    "fmod": torch.fmod,
    "div": operator.truediv,
    "ge": operator.ge,
    "gt": operator.gt,
    "le": operator.le,
    "lt": operator.lt,
    "eq": operator.eq,
    "ne": operator.ne,
    "and": torch.bitwise_and,
    "or": torch.bitwise_or,
    "xor": torch.bitwise_xor,
    "shl": torch.bitwise_left_shift,
    "shr": torch.bitwise_right_shift,
    "min": torch.minimum,
    "max": torch.maximum,
}


def _load(capture, offset, dtype):
    """Read a capture the way the kernels' bounds-checked buffer views do."""
    if not isinstance(capture, torch.Tensor):
        return torch.full_like(offset, capture, dtype=torch.int32)
    extent = 1 + sum((size - 1) * stride for size, stride in zip(capture.shape, capture.stride()))
    flat = capture.as_strided((extent,), (1,))
    element = torch.where(
        (offset >= 0) & (offset < extent), flat[offset.clamp(0, extent - 1)], torch.zeros((), dtype=flat.dtype)
    )
    if dtype == torch.bool:
        return element.to(torch.bool)
    if dtype.is_floating_point:
        return element.to(torch.float32)
    return element.to(torch.int64 if dtype == torch.int64 else torch.int32)


def _evaluate(program, b, h, q, kv, captures=()):
    """Python reference for the kernels' mask bytecode evaluator; ``captures``
    are tensors, or ints every load of that buffer returns."""
    values = [torch.as_tensor(value).to(torch.int32) for value in (b, h, q, kv)]
    for instruction in program.instructions:
        op = instruction[0]
        if op in _CONSTANTS:
            value = torch.tensor(instruction[1], dtype=_CONSTANTS[op])
        elif op in ("load_i32", "load"):
            buffer_index, index_ids = instruction[1:3]
            dtype = torch.int32 if op == "load_i32" else getattr(torch, instruction[3])
            offset = sum(
                values[index].long() * stride for index, stride in zip(index_ids, program.buffer_strides[buffer_index])
            )
            offset = torch.remainder(offset + (1 << 31), 1 << 32) - (1 << 31)
            value = _load(captures[buffer_index], offset, dtype)
        elif op == "cast":
            source, kind = values[instruction[1]], instruction[2]
            if kind in ("bf16", "fp16"):
                rounded = torch.bfloat16 if kind == "bf16" else torch.float16
                value = source.to(torch.float32).to(rounded).to(torch.float32)
            else:
                value = source.to(_KINDS[kind])
        elif op == "where":
            condition, true_value, false_value = (values[index] for index in instruction[1:])
            value = torch.where(condition, true_value, false_value)
        elif op == "not":
            value = torch.bitwise_not(values[instruction[1]])
        elif op == "neg":
            value = -values[instruction[1]]
        elif op == "abs":
            value = torch.abs(values[instruction[1]])
        else:
            value = _BINARY[op](values[instruction[1]], values[instruction[2]])
        values.append(value)
    result = values[program.output]
    return bool(result) if result.dim() == 0 else result.to(torch.bool)


_BATCH, _HEADS, _SEQ = 2, 4, 256


def _documents(generator, dtype, scale=1, offset=0):
    ids = torch.randint(0, 6, (_SEQ,), generator=generator).sort().values
    return (ids * scale + offset).to(dtype)


def _flags(g):
    return (torch.rand(_SEQ, generator=g) > 0.5,)


# name: (mask_mod, captures(generator)); index captures hold negative and
# out-of-int32 values so narrowing or sign mistakes change the mask.
_PARITY_CASES = {
    "document_int64": (
        lambda b, h, q, kv, doc: doc[q] == doc[kv],
        lambda g: (_documents(g, torch.int64, 1 << 33, -(1 << 34)),),
    ),
    "document_int32_causal": (
        lambda b, h, q, kv, doc: (doc[q] == doc[kv]) & (q >= kv),
        lambda g: (_documents(g, torch.int32, 7, -20),),
    ),
    "document_int16": (
        lambda b, h, q, kv, doc: doc[q] == doc[kv],
        lambda g: (_documents(g, torch.int16, 10000, -25000),),
    ),
    "document_int8_sum_wraps": (
        lambda b, h, q, kv, doc: doc[q] + doc[kv] > 0,
        lambda g: (_documents(g, torch.int8, 40, -100),),
    ),
    "document_uint8_sum_wraps": (
        lambda b, h, q, kv, doc: doc[q] < doc[kv] + 10,
        lambda g: (_documents(g, torch.uint8, 50),),
    ),
    "uint8_invert": (lambda b, h, q, kv, doc: ~doc[kv] > 128, lambda g: (_documents(g, torch.uint8, 50),)),
    "bool_flags": (lambda b, h, q, kv, flags: flags[q] | flags[kv] | (q == kv), _flags),
    "bool_not_causal": (lambda b, h, q, kv, flags: ~flags[kv] & (q >= kv), _flags),
    "bool_ordering": (lambda b, h, q, kv, flags: flags[q] < flags[kv], _flags),
    "prefix_lm_int64": (
        lambda b, h, q, kv, prefix: (kv <= prefix[b]) | (q >= kv),
        lambda g: (torch.randint(0, _SEQ, (_BATCH,), generator=g),),
    ),
    "causal_padding": (
        lambda b, h, q, kv, lengths: (q >= kv) & (kv < lengths[b]),
        lambda g: (torch.randint(0, _SEQ, (_BATCH,), generator=g, dtype=torch.int32),),
    ),
    "nested_negative_offsets": (
        lambda b, h, q, kv, doc, offsets: doc[offsets[b] + q] == doc[kv],
        lambda g: (_documents(g, torch.int64, 1 << 33), torch.tensor([-64, 0])),
    ),
    "nested_documents": (
        lambda b, h, q, kv, doc: doc[doc[q] % _SEQ] == doc[kv],
        lambda g: (_documents(g, torch.int64, 37, -(1 << 35)),),
    ),
    "document_starts": (
        lambda b, h, q, kv, doc, starts: kv >= starts[doc[q]],
        lambda g: (_documents(g, torch.int32), torch.randint(0, _SEQ, (6,), generator=g)),
    ),
    "alibi_bf16_threshold": (
        lambda b, h, q, kv, slopes: (q - kv).abs() * slopes[h] < 3.0,
        lambda g: (torch.rand(_HEADS, generator=g).to(torch.bfloat16),),
    ),
    "alibi_fp16_threshold": (
        lambda b, h, q, kv, slopes: (q - kv).abs() * slopes[h] < 3.0,
        lambda g: (torch.rand(_HEADS, generator=g).to(torch.float16),),
    ),
    "alibi_fp32_threshold": (
        lambda b, h, q, kv, slopes: (q - kv).abs().float() * slopes[h] <= 2.5,
        lambda g: (torch.rand(_HEADS, generator=g),),
    ),
    "float_table": (
        lambda b, h, q, kv, table: table[q, kv] > 0.25,
        lambda g: (torch.randn(_SEQ, _SEQ, generator=g),),
    ),
    "transposed_float_table": (
        lambda b, h, q, kv, table: table[h, kv] < table[h, q],
        lambda g: (torch.randn(_SEQ, _HEADS, generator=g).t(),),
    ),
    "dilated": (lambda b, h, q, kv: (q - kv) % 4 == 0, lambda g: ()),
    "dilated_causal": (lambda b, h, q, kv: ((q - kv) % 3 == 0) & (q >= kv), lambda g: ()),
    "strided_blocks": (lambda b, h, q, kv: (q // 64) >= (kv // 64), lambda g: ()),
    "trunc_divide": (lambda b, h, q, kv: torch.div(q - kv, 3, rounding_mode="trunc") == -1, lambda g: ()),
    "fmod": (lambda b, h, q, kv: torch.fmod(q - kv, 5) == -2, lambda g: ()),
    "true_divide": (lambda b, h, q, kv: (q - kv) / 7.0 < 1.5, lambda g: ()),
    "where": (lambda b, h, q, kv: torch.where(q > 100, q >= kv, kv < 10), lambda g: ()),
    "minimum_maximum": (lambda b, h, q, kv: torch.minimum(q, kv) > torch.maximum(q - 64, kv * 0), lambda g: ()),
    "clamp": (lambda b, h, q, kv: torch.clamp(q - kv, 0, 64) < 32, lambda g: ()),
    "shift_xor": (lambda b, h, q, kv: ((q >> 6) == (kv >> 6)) | (((q ^ kv) & 1) == 0), lambda g: ()),
    "right_shift_by_index": (lambda b, h, q, kv: (kv - 128 >> (q % 40)) < -1, lambda g: ()),
    "left_shift_by_index": (lambda b, h, q, kv: ((kv + 1 << (q % 40)) & 0xFF0) == 0, lambda g: ()),
    "float_cast": (lambda b, h, q, kv: (q.to(torch.float32) * 0.5) >= kv.float(), lambda g: ()),
    "int8_cast_wraps": (lambda b, h, q, kv: (q + 100).to(torch.int8) < kv.to(torch.int8), lambda g: ()),
    "bf16_cast_rounds": (lambda b, h, q, kv: q.to(torch.bfloat16) > (kv + 1).to(torch.bfloat16), lambda g: ()),
    "int64_constants": (
        lambda b, h, q, kv: q.to(torch.int64) * (1 << 33) >= kv.to(torch.int64) * (1 << 33) + (1 << 32),
        lambda g: (),
    ),
    "logical_ops": (
        lambda b, h, q, kv: torch.logical_xor(torch.logical_and(q >= kv, torch.logical_not(kv > 200)), q == 7),
        lambda g: (),
    ),
    "negate": (lambda b, h, q, kv: -q < -kv + 3, lambda g: ()),
    "scalar_captures": (
        lambda b, h, q, kv, window, flag, threshold: ((q - kv < window) & flag | ((q - kv).float() < threshold)),
        lambda g: (torch.tensor(96), torch.tensor(True), torch.tensor(-3.5)),
    ),
}


@pytest.mark.parametrize("name", list(_PARITY_CASES))
def test_matches_eager(name):
    mask_mod, make_captures = _PARITY_CASES[name]
    generator = torch.Generator().manual_seed(len(name))
    captures = make_captures(generator)
    program, reason = _lower(mask_mod, *captures)
    assert program is not None, reason
    buffers = [capture.reshape(-1) if not capture.dim() else capture for capture in captures]
    indices = torch.stack(
        [torch.randint(0, extent, (256,), generator=generator) for extent in (_BATCH, _HEADS, _SEQ, _SEQ)], dim=1
    ).tolist()
    outcomes = set()
    for b, h, q, kv in indices:
        expected = bool(mask_mod(*(torch.tensor(i, dtype=torch.int32) for i in (b, h, q, kv)), *captures))
        outcomes.add(expected)
        assert _evaluate(program, b, h, q, kv, buffers) == expected, f"{name} at b={b} h={h} q={q} kv={kv}"
    assert outcomes == {False, True}, f"{name} samples one outcome"


@pytest.mark.parametrize(
    "mask_mod,q,kv,expected",
    [
        pytest.param(lambda b, h, q, kv: q + -0.5 >= kv, 3, 2, True, id="float_constant"),
        pytest.param(lambda b, h, q, kv: torch.add(q, 64, alpha=2) >= kv, 0, 100, True, id="add_alpha"),
        pytest.param(lambda b, h, q, kv: torch.sub(q, 64, alpha=2) >= kv, 200, 100, False, id="sub_alpha"),
        pytest.param(lambda b, h, q, kv: q + 8188 >= kv, 3, 8191, True, id="decode_boundary_inside"),
        pytest.param(lambda b, h, q, kv: q + 8188 >= kv, 2, 8191, False, id="decode_boundary_outside"),
        pytest.param(lambda b, h, q, kv: (q >= kv) & (q - kv < 96), 95, 0, True, id="window_boundary_inside"),
        pytest.param(lambda b, h, q, kv: (q >= kv) & (q - kv < 96), 96, 0, False, id="window_boundary_outside"),
        pytest.param(lambda b, h, q, kv: (q - kv) % 8 == 1, 1, 8, True, id="negative_lhs_remainder"),
        pytest.param(
            lambda b, h, q, kv: q > torch.full((), 3, dtype=torch.bool, device=q.device), 2, 0, True, id="full_bool"
        ),
    ],
)
def test_edge_cases(mask_mod, q, kv, expected):
    program, reason = compile_mask_graph(_mask_graph(mask_mod), ())
    assert program is not None, reason
    assert _evaluate(program, 0, 0, q, kv) == expected


@pytest.mark.parametrize(
    "mask_mod,captures,reason",
    [
        pytest.param(
            lambda b, h, q, kv, table: table[q] > 0.5,
            (torch.rand(8, dtype=torch.float64),),
            "captured buffers must be bool, int8",
            id="float64_capture",
        ),
        pytest.param(lambda b, h, q, kv: q + (1 << 40) >= kv, (), "does not fit int32", id="int32_constant_overflow"),
        pytest.param(lambda b, h, q, kv: q.to(torch.int8) < 300, (), "300 does not fit int8", id="int8_overflow"),
        pytest.param(
            lambda b, h, q, kv: q + float("inf") >= kv, (), "float constant inf is unsupported", id="non_finite"
        ),
        pytest.param(lambda b, h, q, kv: q.double() > kv, (), "dtype torch.float64 is unsupported", id="float64"),
        pytest.param(
            lambda b, h, q, kv: torch.sin(q.float()) > 0,
            (),
            "operation aten.sin.default is unsupported",
            id="unsupported_op",
        ),
        pytest.param(
            lambda b, h, q, kv, table: table[q].sum() > 0,
            (torch.zeros(8, 8),),
            "index rank mismatch",
            id="partial_index",
        ),
    ],
)
def test_rejects(mask_mod, captures, reason):
    program, message = _lower(mask_mod, *captures)
    assert program is None and reason in message


def _document_graph(dtype):
    return _mask_graph(lambda b, h, q, kv, doc: doc[q] == doc[kv], torch.zeros(8, dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.float8_e4m3fn])
def test_rejects_capture_dtype(dtype):
    program, reason = compile_mask_graph(_document_graph(torch.int32), [MaskCapture((8,), (1,), dtype)])
    assert program is None and "captured buffers must be bool, int8" in reason


@pytest.mark.parametrize(
    "dtype,elements", [(torch.int64, 1 << 29), (torch.int8, 1 << 31)], ids=["int64_4gib", "int8_2g"]
)
def test_rejects_large_capture(dtype, elements):
    graph = _document_graph(dtype)
    program, reason = compile_mask_graph(graph, [MaskCapture((elements,), (1,), dtype)])
    assert program is None and "smaller than 4 GiB" in reason
    program, reason = compile_mask_graph(graph, [MaskCapture((elements // 2,), (1,), dtype)])
    assert program is not None, reason


@pytest.mark.parametrize(
    "capture,reason",
    [
        pytest.param(MaskCapture((2,), (1,), torch.int32), "is not scalar-lowered", id="multi_element"),
        pytest.param(
            MaskCapture((1,), (1,), torch.int32, on_device=False), "must live on the attention device", id="cpu"
        ),
    ],
)
def test_rejects_direct_capture(capture, reason):
    indices = tuple(torch.tensor(0, dtype=torch.int32) for _ in range(4))
    graph = make_fx(lambda b, h, q, kv, w: q - kv < w)(*indices, torch.tensor(8, dtype=torch.int32))
    program, message = compile_mask_graph(graph, (capture,))
    assert program is None and reason in message


def test_direct_scalar_capture():
    indices = tuple(torch.tensor(0, dtype=torch.int32) for _ in range(4))
    graph = make_fx(lambda b, h, q, kv, w: (q >= kv) & (q - kv < w) & (kv + w >= q))(
        *indices, torch.tensor(96, dtype=torch.int32)
    )
    program, reason = compile_mask_graph(graph, (MaskCapture((1,), (1,), torch.int32),))
    assert program is not None, reason
    (load,) = [op for op in program.instructions if op[0] == "load_i32"]
    assert program.instructions[load[2][0] - 4] == ("const_i32", 0)
    assert _evaluate(program, 0, 0, 95, 0, (96,))
    assert not _evaluate(program, 0, 0, 96, 0, (96,))
    assert _evaluate(program, 0, 0, 96, 0, (97,))


@pytest.mark.parametrize(
    "dtype,load",
    [
        (torch.int32, ("load_i32", 0, (2,))),
        (torch.int64, ("load", 0, (2,), "int64")),
        (torch.bool, ("load", 0, (2,), "bool")),
        (torch.bfloat16, ("load", 0, (2,), "bfloat16")),
    ],
)
def test_reads_native_capture_dtype(dtype, load):
    program, reason = _lower(lambda b, h, q, kv, doc: doc[q] == doc[kv], torch.zeros(8, dtype=dtype))
    assert program is not None, reason
    assert program.instructions[0] == load
    assert not any(op[0] == "cast" for op in program.instructions)


@pytest.mark.parametrize("count", [8, 16])
def test_many_captures(count):
    dtypes = (torch.int32, torch.int64, torch.int16, torch.uint8, torch.int8)
    generator = torch.Generator().manual_seed(count)
    captures = tuple(torch.randint(0, 3, (64,), generator=generator).to(dtypes[i % 5]) for i in range(count))

    def mask_mod(b, h, q, kv, *docs):
        allowed = q >= kv
        for index, doc in enumerate(docs):
            same = doc[q] == doc[kv]
            allowed = (allowed | same) if index % 3 == 2 else (allowed & same)
        return allowed

    program, reason = _lower(mask_mod, *captures)
    assert program is not None, reason
    assert program.buffer_count == count
    assert program.buffer_dtypes == tuple(str(c.dtype).removeprefix("torch.") for c in captures)
    for q, kv in torch.randint(0, 64, (64, 2), generator=generator).tolist():
        expected = mask_mod(*(torch.tensor(i, dtype=torch.int32) for i in (0, 0, q, kv)), *captures)
        assert _evaluate(program, 0, 0, q, kv, captures) == bool(expected)


@pytest.mark.parametrize(
    "mask,state_heads,block_sizes",
    [
        pytest.param("none", 1, (64, 64), id="noop_shared"),
        pytest.param("causal", 4, (16, 32), id="causal_per_q_head"),
        pytest.param("document", 2, (128, 16), id="document_per_kv_head"),
        pytest.param("causal", 2, (384, 64), id="causal_384x64"),
        pytest.param("causal", 2, (96, 24), id="causal_96x24"),
        pytest.param("document", 4, (7, 192), id="document_7x192"),
    ],
)
def test_block_states(mask, state_heads, block_sizes):
    batch, q_heads, seq_q, seq_kv = 2, 4, 300, 200
    documents = torch.arange(max(seq_q, seq_kv), dtype=torch.int16) // 70
    masks = {
        "causal": (lambda b, h, q, kv: q >= kv, ()),
        "document": (lambda b, h, q, kv, docs: docs[q] == docs[kv], (documents,)),
    }
    program, captures = None, ()
    if mask != "none":
        fn, captures = masks[mask]
        program, reason = _lower(fn, *captures)
        assert program is not None, reason
    state_shape = (batch, state_heads, -(-seq_q // block_sizes[0]), -(-seq_kv // block_sizes[1]))
    states = torch.randint(0, 3, state_shape, dtype=torch.int8)
    merged = add_block_states(
        program, shape=state_shape, strides=states.stride(), block_sizes=block_sizes, num_q_heads=q_heads
    )
    assert merged.buffer_dtypes[-1] == "int8"
    b, h, q, kv = (
        torch.arange(size).view([-1 if dim == axis else 1 for dim in range(4)])
        for axis, size in enumerate((batch, q_heads, seq_q, seq_kv))
    )
    keep = _evaluate(merged, b, h, q, kv, (*captures, states))
    state = states[b, h % state_heads, q // block_sizes[0], kv // block_sizes[1]]
    allowed = True if program is None else masks[mask][0](b, h, q, kv, *captures)
    expected = (state == 2) | ((state == 1) & allowed)
    assert torch.equal(keep.expand_as(expected), expected)


@pytest.mark.parametrize(
    "mask_mod,expected",
    [
        pytest.param(lambda b, h, q, kv: (q >= kv) & (q - kv < 96), True, id="window"),
        # and_masks seeds a const_bool True that the bare lambda never emits.
        pytest.param(lambda b, h, q, kv: torch.full((), True) & (q >= kv) & (q - kv < 96), True, id="and_masks_window"),
        # Unbounded causal is the ragged-tail case the reversed Q-block order serves.
        pytest.param(lambda b, h, q, kv: q >= kv, False, id="causal"),
    ],
)
def test_sliding_window_programs(mask_mod, expected):
    program, reason = _lower(mask_mod)
    assert program is not None, reason
    assert is_sliding_window_mask_program(program.instructions, program.output, program.buffer_strides) == expected
