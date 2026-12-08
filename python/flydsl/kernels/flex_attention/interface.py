# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Run the flex kernels on torch tensors, as ``flash_attn.cute.interface`` runs FA4's.

``forward_config`` checks and plans a forward from ``TensorSpec``s whose sizes
are ints or SymInts. A compiler calls it on symbolic shapes to decide whether
the kernels take an attention; ``flex_forward`` calls it again on the tensors
it is given, and caches the plan and the kernels built for it. ``runtime``
(``ForwardConfig.runtime``, from the symbolic call) keeps the extents that were
symbolic at runtime, so one build serves every size.
"""

import functools
import importlib
import math
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from . import bwd_utils, plan, target
from .block_mask import BLOCK_SIZE
from .mask_compiler import MaskProgram

MAX_BUFFER_BYTES = 1 << 32
DTYPES = {torch.bfloat16: "bf16", torch.float16: "fp16"}
SCORE_MOD_CAPTURE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
# Below this the main forward is faster on dense prefill.
DUALWAVE_DEFAULT_MIN_SEQ_LEN = 512
# (QK, V) head dims where the 4-wave dual-wave forward is the dense prefill
# default. At (192, 128) and (64, 256) the main forward is faster.
DUALWAVE_WIDE_DEFAULT_HEAD_DIMS = ((128, 256), (192, 192), (256, 128), (256, 256))
# Builder arguments that can hold runtime extents.
_RUNTIME_KEYS = (
    "batch_size",
    "seq_q",
    "seq_kv",
    "seq_len",
    "kv_seq_len",
    "block_mask_batch",
    "num_q_blocks",
    "max_partial_blocks",
    "max_full_blocks",
    "q_stride",
    "k_stride",
    "v_stride",
    "o_stride",
)


@dataclass(frozen=True)
class TensorSpec:
    """A tensor's sizes and strides, ints or SymInts. ``layout``: the strides
    as the kernels bake them in, an int, ``("seq", c)`` for ``c`` times the
    tensor's sequence length, or None to read at runtime; default the strides."""

    shape: tuple
    stride: tuple
    dtype: torch.dtype
    layout: tuple | None = None

    @classmethod
    def of(cls, tensor) -> "TensorSpec":
        return cls(tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)

    @property
    def encoded_stride(self) -> tuple:
        return self.stride if self.layout is None else self.layout


@dataclass(frozen=True)
class ScoreMod:
    """A rendered score_mod: ``fn(score, b, h, q_idx, kv_idx, aux)``; ``aux``
    and ``key`` are as the builders take them."""

    fn: Callable | None
    aux: tuple = ()
    key: str | None = None


@dataclass(frozen=True)
class ForwardOptions:
    """How a forward runs, beyond its tensors.

    - ``variant``: ``"fused"``, ``"dualwave"``, or ``"auto"`` for dual-wave on
      dense prefill where it is faster, else fused.
    - ``kv_head_dims``: the stored K/V widths, read in place at the query's
      padded head dims; ``qo_head_dims`` also keeps Q and O at their stored
      widths (see ``build_flex_attn_fwd_module``).
    - ``block_states``: the mask program reads BlockMask block states.
    - ``head_slow_order``: allow head-slow workgroup order, for BlockMask lists
      that list every block as full.
    - ``split_kv``: split decode KV lists across CTAs (True), not (False), or
      into that many.
    - ``single_pass``: run V in one launch where ``forward_single_pass`` holds.
    - ``dualwave_causal``: read a causal BlockMask as top-left causal tiles.
    - ``dualwave_wide``: also offer the 4-wave dual-wave variant.
    - ``block_mask_is_dense``: the BlockMask lists every block as full.
    """

    scale: float
    write_max_scores: bool = True
    variant: str = "fused"
    kv_head_dims: tuple | None = None
    qo_head_dims: tuple | None = None
    block_states: bool = False
    head_slow_order: bool = False
    split_kv: Any = False
    single_pass: bool = False
    dualwave_causal: bool = False
    dualwave_wide: bool = False
    block_mask_is_dense: bool = False
    target_limits: tuple | None = None


@dataclass(frozen=True)
class ForwardConfig:
    """A planned forward: ``variant`` built with ``kwargs``, run over
    ``value_slices`` V slices and ``kv_splits`` KV splits. ``runtime`` holds the
    builder arguments with runtime extents and ``runtime_sizes`` whether there
    are any; pass it to calls on concrete tensors."""

    variant: str
    kwargs: dict = field(hash=False)
    value_slices: int = 1
    kv_splits: int = 1
    capture_table: bool = False
    block_lists: bool = True
    runtime_sizes: bool = False
    runtime: dict = field(default_factory=dict, hash=False)


def _template_int(value):
    """A size for the builders: the int, or None to read it at runtime."""
    return value if isinstance(value, int) else None


def _is_runtime(value) -> bool:
    if isinstance(value, (tuple, list)):
        return any(_is_runtime(item) for item in value)
    return value is None


def _ceil_div(value, divisor):
    return -(-value // divisor)


def _contiguous_strides(shape):
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step = step * size
    return tuple(reversed(strides))


def kernel_head_dims(qk_dim: int, v_dim: int) -> tuple[int, int] | None:
    """The supported (QK, V) head dims with the fewest zero-padded columns that
    cover ``(qk_dim, v_dim)``; dims above 256 only if none up to 256 does."""
    for table in (bwd_utils.SUPPORTED_HEAD_DIMS, bwd_utils.WIDE_HEAD_DIMS):
        covering = [dims for dims in table if dims[0] >= qk_dim and dims[1] >= v_dim]
        if covering:
            return min(covering, key=lambda dims: (dims[0] + dims[1], dims[0]))
    return None


def head_dim_reason(qk_dim: int, v_dim: int) -> str:
    supported = bwd_utils.SUPPORTED_HEAD_DIMS + bwd_utils.WIDE_HEAD_DIMS
    if (qk_dim, v_dim) in supported:
        return ""
    if kernel_head_dims(qk_dim, v_dim) is None:
        widest = max(max(dims) for dims in bwd_utils.WIDE_HEAD_DIMS)
        return f"supports QK and V head dims up to {widest}, got ({qk_dim}, {v_dim})"
    return f"supports only (QK head dim, V head dim) in {supported}; the lowering pads narrower heads to one of them"


def bhsd_stride(spec: TensorSpec, *, broadcast_batch=False) -> tuple | None:
    """The strides of a 4D tensor the kernels read in place, or None."""
    sizes, strides = spec.shape, spec.stride
    if len(sizes) != 4 or len(strides) != 4:
        return None
    if tuple(strides) == _contiguous_strides(sizes):
        return tuple(strides)
    # A zero stride is not a broadcast when the corresponding extent is one.
    if strides[-1] == 1 and all(
        stride > 0 or (stride == 0 and (size == 1 or (dim == 0 and broadcast_batch)))
        for dim, (size, stride) in enumerate(zip(sizes, strides))
    ):
        return tuple(strides)
    return None


def fits_u32_head_slice(spec: TensorSpec, heads=1) -> bool:
    sizes, strides = spec.shape, spec.stride
    if len(sizes) != 4 or len(strides) != 4 or any(stride < 0 for stride in strides):
        return False
    elements = 1 + sum((size - 1) * stride for size, stride in zip((heads, *sizes[-2:]), strides[-3:]))
    return elements * spec.dtype.itemsize < MAX_BUFFER_BYTES


def _is_contiguous(spec: TensorSpec) -> bool:
    if len(spec.shape) != len(spec.stride):
        return False
    expected = _contiguous_strides(tuple(max(size, 1) for size in spec.shape))
    return all(actual == contiguous or size == 1 for size, actual, contiguous in zip(spec.shape, spec.stride, expected))


def _block_mask_reason(lists, prefix="") -> str:
    if any(spec.dtype != torch.int32 for spec in lists):
        return f"{prefix}requires int32 BlockMask metadata"
    if not all(_is_contiguous(spec) for spec in lists):
        return f"{prefix}requires contiguous BlockMask metadata"
    # The kernels read each tensor through one 32-bit buffer descriptor.
    if any(math.prod(spec.shape) * 4 >= MAX_BUFFER_BYTES for spec in lists):
        return f"{prefix}requires BlockMask metadata smaller than 4 GiB"
    return ""


def _rows_match(lists, batch, heads, num_q_blocks) -> bool:
    """Whether BlockMask lists have one row per ``num_q_blocks`` Q block for a
    batch of 1 or ``batch`` and one of ``heads``."""
    counts, indices, full_counts, full_indices = (tuple(spec.shape) for spec in lists)
    return (
        len(counts) == 3
        and counts[0] in (1, batch)
        and counts[1] in heads
        and counts[2] == num_q_blocks
        and full_counts == counts
        and all(len(shape) == 4 and shape[:3] == counts for shape in (indices, full_indices))
    )


def is_causal_mask_program(mask: MaskProgram | None) -> bool:
    """Whether a mask program is ``q_idx >= kv_idx``, alone or and-ed with True."""
    if mask is None:
        return False
    # Value ids 0 to 3 are b, h, q_idx and kv_idx.
    values: list[object] = [None, None, "q", "kv"]
    for op, *args in mask.instructions:
        value = None
        if op == "const_bool" and args[0] is True:
            value = True
        elif op in ("ge", "le"):
            operands = tuple(values[index] for index in args)
            if operands == (("q", "kv") if op == "ge" else ("kv", "q")):
                value = "causal"
        elif op == "and":
            lhs, rhs = (values[index] for index in args)
            value = rhs if lhs is True else lhs if rhs is True else None
        values.append(value)
    return values[mask.output] == "causal"


def causal_block_mask_window(query: TensorSpec, key: TensorSpec, mask: MaskProgram | None, lists):
    """``(causal, width)``: whether ``mask`` is top-left causal, with ``width``
    its lookback ``W`` if it also keeps only ``q - kv < W``, and ``lists`` have
    the shape of ``create_block_mask``'s 128-block lists for it. The lists'
    contents are not read."""
    from .utils import sliding_window_mask_width

    if mask is None or mask.buffer_count or _block_mask_reason(lists):
        return False, None
    batch, q_heads, seq_q, _ = query.shape
    _, kv_heads, seq_kv, _ = key.shape
    num_kv_blocks = _ceil_div(seq_kv, BLOCK_SIZE)
    if not (
        _rows_match(lists, batch, (1, kv_heads, q_heads), _ceil_div(seq_q, BLOCK_SIZE))
        and (lists[1].shape[-1], lists[3].shape[-1]) == (num_kv_blocks, num_kv_blocks)
    ):
        return False, None
    width = sliding_window_mask_width(mask.instructions, mask.output, ())
    if width is not None:
        return True, width
    return is_causal_mask_program(mask), None


def _capture_config(query, mask, score_mod_buffers, has_score_mod):
    """``(capture_table, score_mod_runtime_extents, reason)``."""
    mask_count = 0 if mask is None else mask.buffer_count
    if not has_score_mod:
        return mask_count > bwd_utils.MAX_DIRECT_CAPTURES, False, ""
    capture_table = mask_count + len(score_mod_buffers) > bwd_utils.MAX_DIRECT_CAPTURES
    runtime_extents = False
    for spec in score_mod_buffers:
        if spec.dtype not in (*SCORE_MOD_CAPTURE_DTYPES, torch.int64):
            return None, None, f"requires float32/bfloat16/float16 score_mod captures, got {spec.dtype}"
        # Capture table entries have static extents; direct captures read
        # theirs from the runtime layout.
        sizes, strides = spec.shape, spec.stride
        if capture_table:
            sizes, strides = tuple(map(int, sizes)), tuple(map(int, strides))
        runtime_extents |= not all(isinstance(value, int) for value in (*sizes, *strides))
        if len(sizes) > 4:
            return None, None, "requires score_mod captures of rank <= 4"
        if any(stride < 0 for stride in strides):
            return None, None, "requires score_mod captures with non-negative strides"
        span = 1 + sum((size - 1) * stride for size, stride in zip(sizes, strides))
        if span * spec.dtype.itemsize >= MAX_BUFFER_BYTES:
            return None, None, "requires score_mod captures smaller than 4 GiB"
    if capture_table and mask is not None:
        # Each mask capture with a runtime extent also takes a slot after the table.
        runtime = sum(
            _is_runtime(shape) or _is_runtime(strides)
            for shape, strides in zip(mask.buffer_shapes, mask.buffer_strides)
        )
        if runtime >= bwd_utils.MAX_DIRECT_CAPTURES:
            return (
                None,
                None,
                f"requires at most {bwd_utils.MAX_DIRECT_CAPTURES - 1} captures with runtime extents next to "
                "a capture table",
            )
    return capture_table, runtime_extents, ""


def _mask_kwargs(mask: MaskProgram | None) -> dict:
    if mask is None:
        return {
            "mask_program": (),
            "mask_program_output": 0,
            "mask_buffer_shapes": (),
            "mask_buffer_strides": (),
            "mask_buffer_dtypes": (),
        }
    return {
        "mask_program": mask.instructions,
        "mask_program_output": mask.output,
        "mask_buffer_shapes": mask.buffer_shapes,
        "mask_buffer_strides": mask.buffer_strides,
        "mask_buffer_dtypes": mask.buffer_dtypes,
    }


def _common_reason(query, key, value, out):
    if query.dtype not in DTYPES:
        return f"supports BF16 and FP16 only, got {query.dtype}"
    if query.dtype != key.dtype or query.dtype != value.dtype:
        return "requires query, key, and value to have the same dtype"
    named = (("Q", query, False), ("K", key, True), ("V", value, True), ("O", out, False))
    if any(bhsd_stride(spec, broadcast_batch=broadcast) is None for _, spec, broadcast in named):
        return "requires 4D BHSD tensors with contiguous head dimensions"
    if not all(fits_u32_head_slice(spec) for _, spec, _ in named[:3]):
        return "requires every per-head tensor slice to be smaller than 4 GiB"
    return ""


def _kv_batch_strides(spec, batch, kv_batch):
    """``spec``'s encoded strides, reading a single K/V batch for every query
    batch through a zero stride."""
    stride = spec.encoded_stride
    return (0, *stride[1:]) if kv_batch == 1 < batch else stride


def _runtime_overrides(kwargs, runtime):
    """``kwargs`` with the runtime extents of ``runtime``."""
    return {**kwargs, **{name: value for name, value in runtime.items() if name in kwargs}}


def forward_kv_splits(split_kv, query, key, head_dims, target_limits) -> tuple[int, str]:
    """``split_kv``'s CTAs per decode CTA and why it is 1; 1 unless static and
    V runs in one launch."""
    if split_kv is False or (split_kv is not True and split_kv == 1):
        return 1, ""
    (batch, q_heads, seq_q, _), (_, kv_heads, seq_kv, _) = query.shape, key.shape
    if not all(isinstance(size, int) for size in (batch, q_heads, kv_heads, seq_q, seq_kv)):
        return 1, "dynamic batch, head or sequence sizes"
    if min(batch, seq_q, seq_kv) <= 0:
        return 1, "empty batch or sequence"
    if kv_heads <= 0 or q_heads % kv_heads or head_dims is None:
        return 1, "unsupported heads or head dims"
    if seq_q >= BLOCK_SIZE:
        return 1, ""
    if plan.forward_value_slice(head_dims[0], head_dims[1], target_limits) != head_dims[1]:
        return 1, "V spans more than one forward V slice"
    splits = plan.forward_kv_splits(
        batch_size=batch,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        seq_q=seq_q,
        seq_kv=seq_kv,
        qk_head_dim=head_dims[0],
        v_head_dim=head_dims[1],
        requested=split_kv,
        target=target_limits,
    )
    # The partial outputs are fp32.
    if splits * batch * q_heads * seq_q * head_dims[1] * 4 >= MAX_BUFFER_BYTES:
        return 1, "split partial outputs of 4 GiB or more"
    return splits, ""


def prefers_dualwave_forward(query: TensorSpec, target_limits) -> bool:
    """Whether the dual-wave forward beats the main forward on dense prefill:
    measured on gfx950, once every CU has more than one 128-row Q block and Sq
    is past ``DUALWAVE_DEFAULT_MIN_SEQ_LEN``."""
    batch, q_heads, seq_q, _ = query.shape
    if not all(isinstance(size, int) for size in (batch, seq_q)):
        return False
    q_blocks = batch * q_heads * _ceil_div(seq_q, BLOCK_SIZE)
    return seq_q > DUALWAVE_DEFAULT_MIN_SEQ_LEN and q_blocks > target.resolve_target(target_limits).num_cus


def fused_forward_config(
    query: TensorSpec,
    key: TensorSpec,
    value: TensorSpec,
    out: TensorSpec,
    lists,
    *,
    options: ForwardOptions,
    mask: MaskProgram | None = None,
    has_score_mod: bool = False,
    score_mod_buffers=(),
    runtime=None,
) -> tuple[ForwardConfig | None, str]:
    """The main forward's config, or None and why it cannot run. ``out`` is
    the [B, Hq, Sq, Dv] output, at the stored V width with ``qo_head_dims``."""
    kv_head_dims, qo_in_place = options.kv_head_dims, options.qo_head_dims is not None
    (b, hq, sq, qk_dim), (bkv, hkv, sk, key_dim), (bv, hv, sv, v_dim) = query.shape, key.shape, value.shape
    if qo_in_place and (kv_head_dims is None or qk_dim != kv_head_dims[0]):
        return None, "keeps Q and O at their stored widths only with kv_head_dims"
    if kv_head_dims is not None:
        if (key_dim, v_dim) != tuple(kv_head_dims):
            return None, "received K/V widths that differ from kv_head_dims"
        padded = kernel_head_dims(key_dim, v_dim)
        if padded is None:
            return None, "kv_head_dims must require head-dimension padding"
        key_dim, v_dim = padded
    if qo_in_place:
        qk_dim = key_dim
    if b <= 0 or sq <= 0 or sk <= 0:
        return None, "requires positive B, Sq and Sk"
    reason = _block_mask_reason(lists)
    if reason:
        return None, reason
    count_shape, index_shape, full_count_shape, full_index_shape = (tuple(spec.shape) for spec in lists)
    reason = _common_reason(query, key, value, out)
    if reason:
        return None, reason
    capture_table, runtime_extents, reason = _capture_config(query, mask, score_mod_buffers, has_score_mod)
    if capture_table is None:
        return None, f"unsupported score_mod: {reason}"
    if (bkv, hkv, sk) != (bv, hv, sv):
        return None, "requires key and value to have matching B/Hkv/Sk dimensions"
    if bkv not in (1, b):
        return None, "requires a K/V batch of 1 or B"
    if qk_dim != key_dim:
        return None, "requires query and key to have the same head dimension"
    reason = head_dim_reason(qk_dim, v_dim)
    if reason:
        return None, reason
    limits = target.resolve_target(options.target_limits)
    # The caller keeps Q and O in place only for an unsplit forward.
    kv_splits = 1
    if runtime:
        kv_splits = runtime.get("kv_splits", 1)
    elif not qo_in_place:
        kv_splits, _ = forward_kv_splits(options.split_kv, query, key, (qk_dim, v_dim), options.target_limits)
    value_slice = plan.forward_value_slice(qk_dim, v_dim, limits)
    single_pass = options.single_pass and not capture_table and plan.forward_single_pass(qk_dim, v_dim, limits)
    if single_pass:
        value_slice = v_dim
    if value_slice != v_dim and kv_head_dims is not None:
        return None, "reads K/V in place only with V in one kernel launch"
    if hkv <= 0 or hq % hkv != 0:
        return None, "requires positive lengths and Hq divisible by Hkv"
    decode = 0 < sq < BLOCK_SIZE
    if len(count_shape) != 3 or len(index_shape) != 4:
        return None, "requires 3D BlockMask counts and 4D BlockMask indices"
    if index_shape[:3] != count_shape:
        return None, "requires matching BlockMask count/index leading dimensions"
    if count_shape[0] not in (1, b):
        return None, "BlockMask batch dimension must be 1 or B"
    if count_shape[1] not in (1, hkv, hq):
        return None, "BlockMask head dimension must be 1, Hkv, or Hq"
    full_numel = math.prod(full_count_shape)
    max_full_blocks = 1
    if full_numel != 0:
        if full_count_shape != count_shape:
            return None, "requires matching partial/full BlockMask count dimensions"
        if len(full_index_shape) != 4 or full_index_shape[:3] != count_shape:
            return None, "requires matching full BlockMask count/index dimensions"
        max_full_blocks = full_index_shape[-1]
    group = hq // hkv
    supports_prefill = not decode and count_shape[2] == (sq + 127) // 128
    supports_decode = decode and count_shape[1] in (1, hkv) and count_shape[2] == 1
    if full_numel == 0 or max_full_blocks <= 0 or index_shape[-1] <= 0:
        return None, "requires non-empty partial and full BlockMask storage"
    if not (supports_prefill or supports_decode):
        return (
            None,
            "requires prefill Sq >= 128 with ceil(Sq / 128) BlockMask rows, or decode 0 < Sq < 128 with one "
            "BlockMask Q block, a BlockMask head dimension of 1, or of Hkv or Hq that the lowering can merge "
            "per KV head",
        )
    # Decode reads the query rows of a whole GQA group through one buffer view.
    if decode and not fits_u32_head_slice(query, group):
        return None, "requires every GQA group's query slice to be smaller than 4 GiB"
    stored_v = options.qo_head_dims[1] if qo_in_place else v_dim
    output_stride, encoded_output_stride = out.stride, out.encoded_stride
    if kv_splits > 1:
        output_stride = encoded_output_stride = _contiguous_strides((b * kv_splits, hq, sq, v_dim))
    # With V wider than QK the output's slices can outgrow the query's.
    output_elements = 1 + sum(
        (size - 1) * stride for size, stride in zip((group if decode else 1, sq, stored_v), output_stride[1:])
    )
    if output_elements * query.dtype.itemsize >= MAX_BUFFER_BYTES:
        return None, "requires every per-head output slice to be smaller than 4 GiB"
    # The logsumexp and max-score outputs are each one fp32 buffer view.
    if b * kv_splits * hq * sq * 4 >= MAX_BUFFER_BYTES:
        return None, "requires logsumexp outputs smaller than 4 GiB"
    mask_count = 0 if mask is None else mask.buffer_count
    kwargs = {
        "batch_size": _template_int(b),
        "num_q_heads": hq,
        "num_kv_heads": hkv,
        "seq_q": _template_int(sq),
        "seq_kv": _template_int(sk),
        "qk_head_dim": qk_dim,
        "v_head_dim": value_slice,
        "block_mask_batch": _template_int(count_shape[0]),
        "block_mask_heads": count_shape[1],
        "num_q_blocks": _template_int(count_shape[2]),
        "max_partial_blocks": _template_int(index_shape[-1]),
        "max_full_blocks": _template_int(max_full_blocks),
        "sparse_q_block_size": BLOCK_SIZE,
        "sparse_kv_block_size": BLOCK_SIZE,
        **_mask_kwargs(mask),
        "q_stride": query.encoded_stride,
        "k_stride": _kv_batch_strides(key, b, bkv),
        "v_stride": _kv_batch_strides(value, b, bkv),
        "o_stride": encoded_output_stride,
        "scale": float(options.scale),
        "output_stats_in_log2": True,
        "write_max_scores": bool(options.write_max_scores),
        "dtype": DTYPES[query.dtype],
        "target_limits": tuple(limits),
    }
    if runtime:
        kwargs = _runtime_overrides(kwargs, runtime)
    runtime_sizes = (
        _is_runtime([kwargs[name] for name in _RUNTIME_KEYS if name in kwargs])
        or _is_runtime(kwargs["mask_buffer_shapes"])
        or _is_runtime(kwargs["mask_buffer_strides"])
        or bool(runtime_extents or (runtime or {}).get("score_mod_runtime_extents"))
    )
    if runtime_sizes:
        kwargs["plan"] = plan.forward_plan(
            batch_size=b,
            num_q_heads=hq,
            num_kv_heads=hkv,
            seq_q=sq,
            seq_kv=sk,
            qk_head_dim=qk_dim,
            v_head_dim=value_slice,
            has_score_mod=has_score_mod,
            padded_kv=kv_head_dims is not None,
            has_mask_buffers=bool(mask_count),
            kv_index_widths=(index_shape[-1], max_full_blocks),
            **({"single_pass": True} if single_pass else {}),
            target=limits,
            runtime_sizes=_runtime_dims(kwargs, {"batch_size": "batch_size", "seq_q": "seq_q", "seq_kv": "seq_kv"}),
        )
    if kv_head_dims is not None:
        kwargs["kv_head_dims"] = tuple(kv_head_dims)
    if qo_in_place:
        kwargs["qo_head_dims"] = (query.shape[3], stored_v)
    if options.block_states:
        # The block-state lookup schedules a packed probability convert within
        # two wait states of the PV MFMA that reads it.
        kwargs["tie_streamed_probabilities"] = True
    if options.head_slow_order and plan.use_head_slow_order(hq, sq):
        kwargs["head_slow_order"] = True
    if kv_splits > 1:
        kwargs["kv_splits"] = kv_splits
    if single_pass:
        kwargs["single_pass"] = True
    return (
        ForwardConfig(
            variant="fused",
            kwargs=kwargs,
            value_slices=v_dim // value_slice,
            kv_splits=kv_splits,
            capture_table=capture_table,
            runtime_sizes=runtime_sizes,
            runtime=_runtime_of(kwargs, runtime_extents, kv_splits=kv_splits),
        ),
        "",
    )


def _runtime_dims(kwargs, names) -> tuple:
    """The plan sizes of ``names`` (builder argument to plan argument) that the
    build reads at runtime."""
    return tuple(plan_name for name, plan_name in names.items() if kwargs.get(name, 0) is None)


def _runtime_of(kwargs, score_mod_runtime_extents=False, **choices) -> dict:
    """The builder arguments with runtime extents and, if there are any, the
    ``choices`` made for them, which the runtime keeps for every size."""
    runtime = {name: kwargs[name] for name in _RUNTIME_KEYS if name in kwargs and _is_runtime(kwargs[name])}
    for name in ("q_stride", "k_stride", "v_stride", "o_stride"):
        if name in kwargs and any(isinstance(entry, tuple) for entry in kwargs[name]):
            runtime[name] = kwargs[name]
    if score_mod_runtime_extents:
        runtime["score_mod_runtime_extents"] = True
    if runtime:
        runtime.update(choices)
    return runtime


def dualwave_forward_config(
    query: TensorSpec,
    key: TensorSpec,
    value: TensorSpec,
    out: TensorSpec,
    lists,
    *,
    options: ForwardOptions,
    mask: MaskProgram | None = None,
    has_score_mod: bool = False,
    score_mod_buffers=(),
    runtime=None,
) -> tuple[ForwardConfig | None, str]:
    """The dual-wave forward's config: all of Sk for a dense BlockMask,
    top-left causal tiles for an opted-in causal BlockMask, else the listed
    blocks."""
    dtype = query.dtype
    if dtype not in DTYPES or any(spec.dtype != dtype for spec in (key, value)):
        return None, "dual-wave forward supports BF16 or FP16 Q/K/V of one dtype"
    if not options.block_mask_is_dense and has_score_mod:
        return (
            None,
            "dual-wave forward takes a score_mod only without a BlockMask: with both, its main loop spills",
        )
    reason = _common_reason(query, key, value, out)
    if reason:
        return None, reason
    from .fwd_dualwave_gfx950 import (
        DUALWAVE_HEAD_DIM,
        DUALWAVE_HEAD_DIMS,
        DUALWAVE_MIN_SEQ_LEN,
        DUALWAVE_WIDE_HEAD_DIMS,
        DUALWAVE_WIDE_WAVES,
        dualwave_max_kv_blocks,
    )

    kv_head_dims = options.kv_head_dims
    (b, hq, sq, qk_dim), (bkv, hkv, sk, key_dim), (bv, hv, sv, v_dim) = query.shape, key.shape, value.shape
    o_dim = v_dim
    if kv_head_dims is not None:
        if (key_dim, v_dim) != tuple(kv_head_dims):
            return None, "received K/V widths that differ from kv_head_dims"
        padded = kernel_head_dims(key_dim, v_dim)
        if padded is None:
            return None, "kv_head_dims must require head-dimension padding"
        o_dim = padded[1]
    if b <= 0:
        return None, "requires a positive batch size"
    reason = f"dual-wave forward supports (QK, V) head dims {DUALWAVE_HEAD_DIMS}"
    num_waves = 8
    if kv_head_dims is not None or (qk_dim, v_dim) not in DUALWAVE_HEAD_DIMS:
        if (key_dim, v_dim) in DUALWAVE_WIDE_HEAD_DIMS:
            reason += f", and {DUALWAVE_WIDE_HEAD_DIMS} with FLYDSL_DUALWAVE_WIDE"
        # Q and O rows are zero-padded past K/V read in place.
        row_dims = (key_dim, v_dim) if kv_head_dims is None else kernel_head_dims(key_dim, v_dim)
        if not options.dualwave_wide or (key_dim, v_dim) not in DUALWAVE_WIDE_HEAD_DIMS or (qk_dim, o_dim) != row_dims:
            return None, reason
        num_waves = DUALWAVE_WIDE_WAVES
    elif key_dim != qk_dim:
        return None, reason
    if (bkv, hkv, sk) != (bv, hv, sv) or bkv not in (1, b):
        return None, "requires a K/V batch of 1 or B and matching K/V heads/lengths"
    if hkv <= 0 or hq % hkv != 0:
        return None, "requires Hq divisible by Hkv"
    if sq < BLOCK_SIZE:
        return None, "leaves Sq < 128 to the decode forward"
    if sk < DUALWAVE_MIN_SEQ_LEN:
        return None, f"requires Sk >= {DUALWAVE_MIN_SEQ_LEN}"
    strides = {}
    for name, spec, extents, kv in (
        ("q_stride", query, (b, hq, sq, qk_dim), False),
        ("k_stride", key, (b, hkv, sk, key_dim), True),
        ("v_stride", value, (b, hkv, sk, v_dim), True),
        ("o_stride", out, (b, hq, sq, o_dim), False),
    ):
        encoded = _kv_batch_strides(spec, b, bkv) if kv else spec.encoded_stride
        # Rows start 16-byte aligned for the K/V DMA and the Q/O vector accesses.
        if None in encoded or any((entry if isinstance(entry, int) else entry[1]) % 8 for entry in encoded[:3]):
            return None, "requires B/H/S strides that are multiples of 8 elements"
        stride = (0, *spec.stride[1:]) if kv and bkv == 1 < b else spec.stride
        span = 1 + sum((size - 1) * step for size, step in zip(extents, stride))
        if bool(span * dtype.itemsize >= MAX_BUFFER_BYTES):
            return None, "requires every tensor to be smaller than 4 GiB"
        strides[name] = encoded
    # Other BlockMasks than create_block_mask's causal one are read as lists.
    causal = (
        not options.block_mask_is_dense
        and options.dualwave_causal
        and not options.block_states
        and causal_block_mask_window(query, key, mask, lists) == (True, None)
    )
    block_lists = not (options.block_mask_is_dense or causal)
    list_mask = mask if block_lists else None
    capture_table, runtime_extents, reason = _capture_config(query, list_mask, score_mod_buffers, has_score_mod)
    if capture_table is None:
        return None, f"unsupported score_mod: {reason}"
    if capture_table:
        return (
            None,
            f"dual-wave forward reads at most {bwd_utils.MAX_DIRECT_CAPTURES} captures: its main loop with a "
            "capture table is longer than the main forward's",
        )
    mods = block_lists or has_score_mod
    if mods:
        reason = _block_mask_reason(lists)
        if reason:
            return None, reason
    limits = target.resolve_target(options.target_limits)
    kv_plan = plan.dualwave_plan(
        sk, block_lists=block_lists, runtime_kv_seq_len=bool(runtime) and runtime.get("kv_seq_len", 0) is None
    )
    if block_lists:
        if not _rows_match(lists, b, (1, hkv, hq), _ceil_div(sq, BLOCK_SIZE)):
            return None, "requires ceil(Sq / 128) BlockMask rows per batch and head"
        if min(lists[1].shape[-1], lists[3].shape[-1]) <= 0:
            return None, "requires non-empty partial and full BlockMask storage"
        max_kv_blocks = dualwave_max_kv_blocks(key_dim, v_dim, limits)
        if kv_plan["kv_blocks"] > max_kv_blocks:
            return None, f"dual-wave block lists take at most {max_kv_blocks} 128-key blocks"
    mask_count = 0 if list_mask is None else list_mask.buffer_count
    if num_waves == DUALWAVE_WIDE_WAVES:
        instructions = () if list_mask is None else list_mask.instructions
        if any(op[0] == "cast" and op[2] == "i64" for op in instructions):
            return (
                None,
                "4-wave dual-wave forward takes no mask_mod that widens to int64: its 64-bit compares spill SGPRs",
            )
        if (key_dim, v_dim) == (256, 256) and mask_count + len(score_mod_buffers) > 3:
            return (
                None,
                "4-wave dual-wave forward reads at most 3 captures at head dims (256, 256): more spill VGPRs",
            )
    kwargs = {
        "batch_size": _template_int(b),
        "num_q_heads": hq,
        "num_kv_heads": hkv,
        "seq_len": _template_int(sq),
        "kv_seq_len": _template_int(sk),
        "scale": float(options.scale),
        "causal": causal,
        "dtype_str": "bf16" if dtype == torch.bfloat16 else "f16",
        **strides,
        "write_max_scores": bool(options.write_max_scores),
        "target_limits": tuple(limits),
    }
    if (qk_dim, v_dim) != (DUALWAVE_HEAD_DIM, DUALWAVE_HEAD_DIM):
        kwargs.update(head_dim=qk_dim, v_head_dim=o_dim)
    if num_waves == DUALWAVE_WIDE_WAVES:
        kwargs["num_waves"] = num_waves
        if kv_head_dims is not None:
            kwargs["kv_head_dims"] = (key_dim, v_dim)
    if options.head_slow_order and plan.use_head_slow_order(hq, sq):
        kwargs["head_slow_order"] = True
    if block_lists:
        kwargs.update(
            block_lists=True,
            block_mask_batch=_template_int(lists[0].shape[0]),
            block_mask_heads=lists[0].shape[1],
            num_q_blocks=_template_int(lists[0].shape[2]),
            max_partial_blocks=_template_int(lists[1].shape[-1]),
            max_full_blocks=_template_int(lists[3].shape[-1]),
            **_mask_kwargs(list_mask),
        )
    if runtime:
        kwargs = _runtime_overrides(kwargs, runtime)
    runtime_sizes = (
        _is_runtime([kwargs[name] for name in _RUNTIME_KEYS if name in kwargs])
        or _is_runtime(kwargs.get("mask_buffer_shapes", ()))
        or _is_runtime(kwargs.get("mask_buffer_strides", ()))
        or bool(runtime_extents or (runtime or {}).get("score_mod_runtime_extents"))
    )
    if runtime_sizes:
        kwargs["plan"] = kv_plan
    return (
        ForwardConfig(
            variant="dualwave",
            kwargs=kwargs,
            capture_table=False,
            block_lists=mods,
            runtime_sizes=runtime_sizes,
            runtime=_runtime_of(kwargs, runtime_extents),
        ),
        "",
    )


def forward_config(query, key, value, out, lists, *, options: ForwardOptions, **mods):
    """``options.variant``'s config (see ``fused_forward_config``); ``"auto"``
    is dual-wave on dense prefill where it is faster, else fused. Callers
    enable ``dualwave_wide`` for auto at ``DUALWAVE_WIDE_DEFAULT_HEAD_DIMS``."""
    if options.variant == "dualwave":
        return dualwave_forward_config(query, key, value, out, lists, options=options, **mods)
    if options.variant == "auto" and _auto_dualwave(query, key, value, options, mods):
        config, _ = dualwave_forward_config(query, key, value, out, lists, options=options, **mods)
        if config is not None:
            return config, ""
    return fused_forward_config(query, key, value, out, lists, options=options, **mods)


def _auto_dualwave(query, key, value, options, mods) -> bool:
    split_kv, _ = forward_kv_splits(
        options.split_kv, query, key, kernel_head_dims(query.shape[3], value.shape[3]), options.target_limits
    )
    return (
        options.block_mask_is_dense
        and split_kv == 1
        and not mods.get("has_score_mod", False)
        and prefers_dualwave_forward(query, options.target_limits)
    )


# --- backward ----------------------------------------------------------------

# Up to head dim 192, the fused backward is faster for decode-length queries
# and for one 128-row Q block with at most this many (batch, head) rows, or
# with one 128-row KV block and head dims the fused kernels take unpadded.
_FUSED_SHORT_QUERY_MAX_HEAD_DIM = 192
_FUSED_DECODE_QUERY_LEN = 16
_FUSED_SHORT_QUERY_HEADS = 512
SPLIT_BACKWARD_MAX_HEAD_DIM = 512
# Builder arguments of the fused backward that can hold runtime extents.
_BACKWARD_RUNTIME_KEYS = (
    "batch_size",
    "sequence_length",
    "kv_sequence_length",
    "block_mask_batch",
    "max_partial_blocks",
    "max_full_blocks",
)
_BACKWARD_STRIDES = ("q", "k", "v", "out", "do", "dq", "dk", "dv")


@dataclass(frozen=True)
class BackwardOptions:
    """How a fused backward runs, beyond its tensors.

    - ``dq_accum_fp32``: accumulate dQ in fp32 slots, else in the input dtype.
    - ``has_grad_logsumexp``: the caller passes ``delta`` holding the LSE
      gradient (see ``build_flex_attn_bwd_module``).
    - ``block_mask_is_dense``: the BlockMask lists every block as full.
    - ``single_pass``: run ``backward_single_pass`` head dims in one pass.
    - ``dq_slot_limit``: cap the private dQ slots (see ``choose_dq_partitions``).
    """

    scale: float
    dq_accum_fp32: bool = True
    has_grad_logsumexp: bool = False
    block_mask_is_dense: bool = False
    single_pass: bool = False
    dq_slot_limit: int | None = None
    target_limits: tuple | None = None


@dataclass(frozen=True)
class BackwardConfig:
    """A planned fused backward, built with ``kwargs``; ``runtime`` as for
    ``ForwardConfig``, with the plan of a build with runtime sizes."""

    kwargs: dict = field(hash=False)
    mask_traversal: str
    capture_table: bool = False
    runtime_sizes: bool = False
    runtime: dict = field(default_factory=dict, hash=False)

    @property
    def dq_partitions(self) -> int:
        return self.kwargs["plan"]["dq_partitions"]


def _hint(value):
    """An int size, or a SymInt's size hint."""
    if isinstance(value, int):
        return value
    hint = value.node.hint
    return int(hint) if hint is not None else int(value.node.shape_env.size_hint(value.node.expr))


def _known(condition) -> bool:
    """Whether a bool or SymBool holds for every size, without a guard."""
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    return statically_known_true(condition)


def padded_query_length(seq_len):
    """Sq rounded to whole BlockMask rows, which delta and the dQ workspace cover."""
    return _ceil_div(seq_len, BLOCK_SIZE) * BLOCK_SIZE


def dq_workspace_reason(batch, heads, seq_q, qk_dim, dq_accum_fp32) -> str:
    element_bytes = 4 if dq_accum_fp32 else 2
    if batch * heads * padded_query_length(seq_q) * qk_dim * element_bytes > bwd_utils.MAX_DQ_WORKSPACE_BYTES:
        return "requires a dQ workspace of at most 16 GiB"
    return ""


def _dq_partitions(
    *, batch, heads, kv_heads, seq_q, seq_kv, dims, block_list, element_bytes, captures, target, slot_limit, partitions
):
    """The dQ slot count: ``partitions``, or chosen at the size hints. With
    runtime sizes it is kept for every size whose workspace still fits; raises
    ValueError if the workspace does not fit."""
    qk_dim, v_dim = dims
    if partitions is None:
        partitions = bwd_utils.choose_dq_partitions(
            _hint(batch) * heads,
            padded_query_length(_hint(seq_q)),
            bwd_utils.backward_key_rows(block_list, qk_dim, v_dim, captures),
            element_bytes,
            qk_head_dim=qk_dim,
            key_sequence_length=_hint(seq_kv),
            compute_batch_heads=_hint(batch) * kv_heads,
            block_list=block_list,
            target=target,
            slot_limit=slot_limit,
        )
    slot_bytes = padded_query_length(seq_q) * qk_dim * element_bytes * partitions
    head_group = bwd_utils.dq_workspace_head_group(batch * heads if isinstance(batch, int) else heads)
    if (
        batch * heads * slot_bytes > bwd_utils.MAX_DQ_WORKSPACE_BYTES
        or head_group * slot_bytes > bwd_utils.MAX_BUFFER_VIEW_BYTES
    ):
        raise ValueError("FlyDSL backward dQ workspace exceeds its buffer limits")
    return partitions


def backward_config(
    query: TensorSpec,
    key: TensorSpec,
    value: TensorSpec,
    out: TensorSpec,
    grad_out: TensorSpec,
    grad_query: TensorSpec,
    grad_key: TensorSpec,
    grad_value: TensorSpec,
    lists,
    *,
    options: BackwardOptions,
    mask: MaskProgram | None = None,
    has_score_mod: bool = False,
    score_mod_buffers=(),
    runtime=None,
) -> tuple[BackwardConfig | None, str]:
    """The fused backward's config, or None and why it cannot run. Q, K, V, O
    and dO are at the kernels' head dims; dK and dV hold one partial per query
    batch for a K/V batch of 1."""
    runtime = runtime or {}
    dtype = query.dtype
    if dtype not in DTYPES:
        return None, f"supports BF16 and FP16 only, got {dtype}"
    if dtype != key.dtype or dtype != value.dtype:
        return None, "requires query, key, and value to have the same dtype"
    named = ((query, False), (key, True), (value, True), (out, False), (grad_out, False))
    if any(bhsd_stride(spec, broadcast_batch=broadcast) is None for spec, broadcast in named):
        return None, "requires 4D BHSD tensors with contiguous head dimensions"
    if not all(fits_u32_head_slice(spec) for spec, _ in named):
        return None, "requires every per-head tensor slice to be smaller than 4 GiB"
    capture_table, runtime_extents, reason = _capture_config(query, mask, score_mod_buffers, has_score_mod)
    if capture_table is None:
        return None, f"unsupported score_mod: {reason}"
    (b, h, sq, dqk), (bk, hk, sk, dk), (bv, hv, sv, dv) = query.shape, key.shape, value.shape
    if bv != bk or bk not in (1, b):
        return None, "requires a K/V batch of 1 or the Q batch"
    if dk != dqk:
        return None, "requires matching Q/K head dims"
    if (hv, sv) != (hk, sk):
        return None, "requires K and V to share heads and length"
    if hk <= 0 or h % hk:
        return None, "requires Q heads divisible by KV heads"
    reason = head_dim_reason(dqk, dv)
    if reason:
        return None, reason
    for name, spec in (("OUT", out), ("grad_out", grad_out)):
        if list(spec.shape) != [b, h, sq, dv]:
            return None, f"requires {name} shape [B, Hq, Sq, Dv]"
    for name, spec in (("OUT", out), ("grad_out", grad_out)):
        if spec.dtype != dtype:
            return None, f"requires {name} in the query dtype"
    if sq <= 0 or sk <= 0:
        return None, "requires positive Q and KV sequence lengths"
    reason = dq_workspace_reason(b, h, sq, dqk, options.dq_accum_fp32)
    if reason:
        return None, reason
    traversal = bwd_utils.classify_mask_traversal(
        () if mask is None else mask.instructions,
        () if mask is None else mask.buffer_shapes,
        block_mask_is_dense=options.block_mask_is_dense,
    )
    block_list = traversal == bwd_utils.MASK_TRAVERSAL_BLOCK_LIST
    limits = target.resolve_target(options.target_limits)
    element_bytes = 4 if options.dq_accum_fp32 else 2
    captures = (0 if mask is None else mask.buffer_count) + len(score_mod_buffers)
    try:
        dq_partitions = _dq_partitions(
            batch=b,
            heads=h,
            kv_heads=hk,
            seq_q=sq,
            seq_kv=sk,
            dims=(dqk, dv),
            block_list=block_list,
            element_bytes=element_bytes,
            captures=captures,
            target=limits,
            slot_limit=options.dq_slot_limit,
            partitions=runtime["plan"]["dq_partitions"] if "plan" in runtime else None,
        )
    except ValueError:
        return None, "requires each dQ workspace view to fit a 32-bit buffer range"
    if block_list and padded_query_length(sq) // BLOCK_SIZE > bwd_utils.MAX_REVERSE_LIST_QUERY_BLOCKS:
        return (
            None,
            f"BlockMask traversal supports at most {bwd_utils.MAX_REVERSE_LIST_QUERY_BLOCKS} query blocks",
        )
    reason = _block_mask_reason(lists)
    if reason:
        return None, reason
    count_shape, index_shape, full_count_shape, full_index_shape = (tuple(spec.shape) for spec in lists)
    if len(count_shape) != 3 or count_shape[2] != padded_query_length(sq) // BLOCK_SIZE:
        return None, "requires one BlockMask row per 128 Q rows"
    mask_batch, mask_heads, _ = count_shape
    if mask_batch not in (1, b):
        return None, "BlockMask batch dimension must be 1 or B"
    if mask_heads not in (1, hk, h):
        return None, "BlockMask head dimension must be 1, KV heads or Q heads"
    if (
        len(index_shape) != 4
        or index_shape[:3] != count_shape
        or full_count_shape != count_shape
        or len(full_index_shape) != 4
        or full_index_shape[:3] != count_shape
        or index_shape[-1] <= 0
        or full_index_shape[-1] <= 0
    ):
        return None, "received incompatible BlockMask metadata"
    specs = (query, key, value, out, grad_out, grad_query, grad_key, grad_value)
    kv = (False, True, True, False, False, False, False, False)
    strides = tuple(
        (0, *spec.stride[1:]) if broadcast and bk == 1 < b else spec.stride for spec, broadcast in zip(specs, kv)
    )
    kwargs = {
        "batch_size": _template_int(b),
        "num_heads": h,
        "sequence_length": _template_int(sq),
        "qk_head_dim": dqk,
        "value_head_dim": dv,
        "dtype_str": DTYPES[dtype],
        "sparse_q_block_size": BLOCK_SIZE,
        "sparse_kv_block_size": BLOCK_SIZE,
        "scale": float(options.scale),
        "max_partial_blocks": _template_int(index_shape[-1]),
        "max_full_blocks": _template_int(full_index_shape[-1]),
        "block_mask_batch": _template_int(mask_batch),
        "block_mask_heads": mask_heads,
        **_mask_kwargs(mask),
        "block_mask_is_dense": bool(options.block_mask_is_dense),
        **{
            f"{name}_stride": _kv_batch_strides(spec, b, bk) if broadcast else spec.encoded_stride
            for name, spec, broadcast in zip(_BACKWARD_STRIDES, specs, kv)
        },
        "lse_in_log2": True,
        "dq_accum_fp32": bool(options.dq_accum_fp32),
        "num_kv_heads": hk,
        "kv_sequence_length": _template_int(sk),
        "has_grad_logsumexp": bool(options.has_grad_logsumexp),
        "target_limits": tuple(limits),
    }
    if options.single_pass and bwd_utils.backward_single_pass(dqk, dv, limits):
        kwargs["single_pass"] = True
    kwargs["plan"] = plan.backward_plan(
        batch_size=b,
        num_heads=h,
        num_kv_heads=hk,
        sequence_length=sq,
        kv_sequence_length=sk,
        qk_head_dim=dqk,
        value_head_dim=dv,
        mask_traversal=traversal,
        workspace_element_bytes=element_bytes,
        strides=strides,
        dq_partitions=dq_partitions,
        captures=captures,
        target=limits,
    )
    if runtime:
        kwargs = _runtime_overrides(kwargs, runtime)
    names = (*_BACKWARD_RUNTIME_KEYS, *(f"{name}_stride" for name in _BACKWARD_STRIDES))
    runtime_extents = bool(runtime_extents or runtime.get("score_mod_runtime_extents"))
    runtime_sizes = (
        _is_runtime([kwargs[name] for name in names])
        or _is_runtime(kwargs["mask_buffer_shapes"])
        or _is_runtime(kwargs["mask_buffer_strides"])
        or runtime_extents
    )
    saved = {}
    if runtime_sizes:
        # A ("seq", c) stride reads the runtime Sq or Sk.
        saved = {
            name: kwargs[name]
            for name in names
            if _is_runtime(kwargs[name])
            or (isinstance(kwargs[name], tuple) and any(isinstance(entry, tuple) for entry in kwargs[name]))
        }
        saved["plan"] = kwargs["plan"]
        if runtime_extents:
            saved["score_mod_runtime_extents"] = True
    return (
        BackwardConfig(
            kwargs=kwargs,
            mask_traversal=traversal,
            capture_table=capture_table,
            runtime_sizes=runtime_sizes,
            runtime=saved,
        ),
        "",
    )


@dataclass(frozen=True)
class SplitBackwardConfig:
    """The split dQ and dK/dV kernels' build arguments; ``window_left`` keeps
    keys from ``q - window_left`` up to ``q``, None for all of them."""

    build_args: dict = field(hash=False)
    scale: float
    window_left: int | None = None

    @property
    def head_dim(self) -> int:
        return self.build_args["head_dim"]


def split_backward_config(
    query: TensorSpec,
    key: TensorSpec,
    value: TensorSpec,
    out: TensorSpec,
    grad_out: TensorSpec,
    lists=None,
    *,
    scale: float,
    mask: MaskProgram | None = None,
    block_mask_is_dense: bool = False,
    trust_block_mask: bool = False,
    target_limits=None,
) -> tuple[SplitBackwardConfig | None, str]:
    """The split dQ and dK/dV kernels' config: no score_mod, and no BlockMask
    or ``create_block_mask``'s top-left causal one over ``lists`` (with
    ``trust_block_mask``), whose ``mask`` is lowered without captures."""
    from .split_bwd_common import tile_width_for

    dtype = query.dtype
    if dtype not in DTYPES or any(spec.dtype != dtype for spec in (key, value, out, grad_out)):
        return None, "requires BF16 or FP16 Q/K/V/OUT/grad_out of one dtype"
    (b, h, sq, qk_dim), (bk, hk, sk, k_dim), (bv, hv, sv, v_dim) = query.shape, key.shape, value.shape
    if (bk, hk, sk) != (bv, hv, sv) or bk != b:
        return None, "requires K/V with the Q batch and matching heads and lengths"
    if k_dim != qk_dim or hk <= 0 or h % hk:
        return None, "requires matching Q/K head dims and Q heads divisible by KV heads"
    if max(qk_dim, v_dim) > SPLIT_BACKWARD_MAX_HEAD_DIM:
        return None, f"supports head dims up to {SPLIT_BACKWARD_MAX_HEAD_DIM}"
    if max(qk_dim, v_dim) <= _FUSED_SHORT_QUERY_MAX_HEAD_DIM and (
        _known(sq <= _FUSED_DECODE_QUERY_LEN)
        or (
            _known(sq <= BLOCK_SIZE)
            and (
                _known(b * h <= _FUSED_SHORT_QUERY_HEADS)
                or (_known(sk <= BLOCK_SIZE) and kernel_head_dims(qk_dim, v_dim) == (qk_dim, v_dim))
            )
        )
    ):
        return None, "leaves short queries to the fused backward"
    causal, window = not block_mask_is_dense, None
    if causal and not trust_block_mask:
        return None, "requires explicit FLYDSL_SPLIT_BACKWARD=True for trusted causal block lists"
    if causal:
        causal, window = causal_block_mask_window(query, key, mask, lists)
        if not causal:
            return None, ("takes a BlockMask only as create_block_mask's top-left causal or causal sliding-window one")
    limits = target.resolve_target(target_limits)
    # Both head dims are zero-padded to one tile width: the kernels' masked
    # D-tail paths are much slower than reading the zero columns.
    build_args = {
        "head_dim": tile_width_for(max(qk_dim, v_dim)),
        "lds_bytes": limits.lds_bytes,
        "num_heads": h,
        "num_kv_heads": hk,
        "causal": causal,
        "window": causal,
        "dtype_str": "bf16" if dtype == torch.bfloat16 else "f16",
    }
    return SplitBackwardConfig(build_args, float(scale), None if window is None else window - 1), ""


# --- runtime -----------------------------------------------------------------


def default_launch(jit_func, tensors, stream, *, runtime_layout=False):
    """Compile ``jit_func`` for ``tensors`` on first use, then dispatch."""
    import flydsl.compiler as flyc

    def convert(tensor):
        arg = flyc.from_torch_tensor(tensor)
        return arg.mark_layout_dynamic() if runtime_layout and 1 in tensor.stride() else arg

    cache = jit_func.__dict__.setdefault("_interface_compiled", {})
    key = (
        tensors[0].device.index,
        tuple((tensor.dtype, tuple(tensor.shape), tuple(tensor.stride())) for tensor in tensors)
        if not runtime_layout
        else tuple((tensor.dtype, tensor.dim()) for tensor in tensors),
    )
    compiled = cache.get(key)
    if compiled is None:
        # Compiling also runs this launch.
        cache[key] = flyc.compile(jit_func, *map(convert, tensors), stream)
        return
    compiled(*tensors, stream)


_builds: dict = {}
_builds_lock = threading.Lock()


def _hashable(value):
    if isinstance(value, dict):
        return tuple(sorted((name, _hashable(item)) for name, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(item) for item in value)
    return value


def _build(builder_name, kwargs):
    """The module ``builder_name`` builds for ``kwargs``, once per process."""
    key = (os.getpid(), builder_name, _hashable(kwargs))
    module = _builds.get(key)
    if module is None:
        with _builds_lock:
            module = _builds.get(key)
            if module is None:
                package = importlib.import_module(__package__)
                module = getattr(package, builder_name)(**kwargs)
                _builds[key] = module
    return module


def _fill_capture_table(table, captures, stream, launch, runtime_layout):
    """Write capture base addresses to ``table``."""
    from .utils import CAPTURE_TABLE_SLOTS, build_capture_table_launch

    for first in range(0, len(captures), CAPTURE_TABLE_SLOTS):
        chunk = tuple(captures[first : first + CAPTURE_TABLE_SLOTS])
        jit = _cached_table_launch(first, len(captures), build_capture_table_launch)
        launch(
            jit, (table, *chunk, *(table,) * (CAPTURE_TABLE_SLOTS - len(chunk))), stream, runtime_layout=runtime_layout
        )


def _mask_layouts(mask):
    """(shapes, strides) of a mask program's captures."""
    return ((), ()) if mask is None else (mask.buffer_shapes, mask.buffer_strides)


@functools.cache
def _cached_table_launch(first, count, builder):
    return builder(first, count)


class Forward:
    """``flex_forward`` for one set of options and mods, caching the config
    per tensor layout."""

    def __init__(self, options: ForwardOptions, *, mask=None, score_mod: ScoreMod | None = None, runtime=None):
        self.options = options
        self.mask = mask
        self.score_mod = score_mod
        self.runtime = dict(runtime or {})
        self._configs: dict = {}

    def config(self, query, key, value, out, lists, score_mod_buffers):
        layout_key = tuple(
            (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
            for tensor in (query, key, value, out, *lists, *score_mod_buffers)
        )
        config = self._configs.get(layout_key)
        if config is None:
            config, reason = forward_config(
                *(TensorSpec.of(tensor) for tensor in (query, key, value, out)),
                tuple(TensorSpec.of(tensor) for tensor in lists),
                options=self.options,
                mask=self.mask,
                has_score_mod=self.score_mod is not None,
                score_mod_buffers=tuple(TensorSpec.of(tensor) for tensor in score_mod_buffers),
                runtime=self.runtime,
            )
            if config is None:
                raise ValueError(f"FlyDSL flex forward cannot run these tensors: {reason}")
            self._configs[layout_key] = config
        return config

    def __call__(
        self,
        query,
        key,
        value,
        logsumexp,
        max_scores,
        lists,
        *,
        out,
        mask_buffers=(),
        score_mod_buffers=(),
        stream=None,
        launch=default_launch,
    ):
        """Write the forward of ``query``, ``key`` and ``value`` over BlockMask
        ``lists`` to ``out`` and the log2 ``logsumexp`` (and ``max_scores``)."""
        if stream is None:
            stream = torch.cuda.current_stream()
        config = self.config(query, key, value, out, lists, score_mod_buffers)
        if config.variant == "dualwave":
            self._dualwave(
                config,
                query,
                key,
                value,
                logsumexp,
                max_scores,
                lists,
                out,
                mask_buffers,
                score_mod_buffers,
                stream,
                launch,
            )
            return out
        kwargs = dict(config.kwargs)
        if self.score_mod is not None:
            kwargs.update(self._score_mod_kwargs(score_mod_buffers))
        jit = _build("build_flex_attn_fwd_module", kwargs)
        captures = (*mask_buffers, *score_mod_buffers)
        if config.capture_table:
            table = torch.empty(len(captures), dtype=torch.int64, device=query.device)
            _fill_capture_table(table, captures, stream, launch, config.runtime_sizes)
            # Mask captures with runtime extents also pass their layouts.
            runtime_captures = tuple(
                buffer
                for buffer, shape, strides in zip(mask_buffers, *_mask_layouts(self.mask))
                if _is_runtime(shape) or _is_runtime(strides)
            )
            captures = (table, *runtime_captures)
        target_out, target_lse, target_max = out, logsumexp, max_scores
        if config.kv_splits > 1:
            batch, heads, seq_q, _ = query.shape
            target_out = torch.empty(
                batch * config.kv_splits, heads, seq_q, out.shape[3], dtype=torch.float32, device=query.device
            )
            target_lse, target_max = (
                torch.empty(batch * config.kv_splits, heads, seq_q, dtype=torch.float32, device=query.device)
                for _ in range(2)
            )
        width = kwargs["v_head_dim"]
        for start in range(0, config.value_slices * width, width):
            sliced = config.value_slices > 1
            launch(
                jit,
                (
                    query,
                    key,
                    value[..., start : start + width] if sliced else value,
                    target_lse,
                    target_max,
                    *lists,
                    *captures,
                    target_out[..., start : start + width] if sliced else target_out,
                ),
                stream,
                runtime_layout=config.runtime_sizes,
            )
        if config.kv_splits > 1:
            self._combine(config, target_out, target_lse, target_max, logsumexp, max_scores, out, stream, launch)
        return out

    def _score_mod_kwargs(self, score_mod_buffers):
        return {
            "score_mod": self.score_mod.fn,
            "score_mod_aux": self.score_mod.aux,
            "score_mod_buffer_count": len(score_mod_buffers),
            "score_mod_buffer_dtypes": tuple(str(tensor.dtype).removeprefix("torch.") for tensor in score_mod_buffers),
            "mod_key": self.score_mod.key,
        }

    def _dualwave(
        self,
        config,
        query,
        key,
        value,
        logsumexp,
        max_scores,
        lists,
        out,
        mask_buffers,
        score_mod_buffers,
        stream,
        launch,
    ):
        kwargs = dict(config.kwargs)
        if self.score_mod is not None and config.block_lists:
            kwargs.update(self._score_mod_kwargs(score_mod_buffers))
        jit = _build("build_flex_attn_fwd_dualwave_module", kwargs)
        mods = (
            (*lists, *(mask_buffers if kwargs.get("block_lists") else ()), *score_mod_buffers)
            if config.block_lists
            else ()
        )
        launch(
            jit,
            (query, key, value, logsumexp, max_scores, *mods, out),
            stream,
            runtime_layout=config.runtime_sizes,
        )

    def _combine(self, config, partials, split_lse, split_max, logsumexp, max_scores, out, stream, launch):
        batch, heads, seq_q, head_dim = out.shape

        def split_stride(tensor):
            stride = tuple(tensor.stride())
            return (batch * stride[0], *stride)

        jit = _build(
            "build_flex_attn_split_kv_combine_module",
            {
                "kv_splits": config.kv_splits,
                "batch_size": batch,
                "num_heads": heads,
                "seq_q": seq_q,
                "head_dim": head_dim,
                "partial_stride": split_stride(partials),
                "stats_stride": split_stride(split_lse),
                "o_stride": tuple(out.stride()),
                "lse_stride": tuple(logsumexp.stride()),
                "write_max_scores": bool(self.options.write_max_scores),
                "dtype": DTYPES[out.dtype],
            },
        )
        launch(jit, (partials, split_lse, split_max, logsumexp, max_scores, out), stream)


def flex_forward(
    query,
    key,
    value,
    logsumexp,
    max_scores,
    lists,
    *,
    out,
    options: ForwardOptions,
    mask=None,
    score_mod=None,
    runtime=None,
    **kwargs,
):
    """One-off ``Forward(options, ...)(query, ...)``; reuse a ``Forward`` to
    keep its config cache."""
    forward = Forward(options, mask=mask, score_mod=score_mod, runtime=runtime)
    return forward(query, key, value, logsumexp, max_scores, lists, out=out, **kwargs)


class Backward:
    """The fused backward for one set of options and mods, caching the config
    per tensor layout. ``score_mod`` comes with its ``joint_mod(score, b, h,
    q_idx, kv_idx, grad_score, aux)``."""

    def __init__(
        self,
        options: BackwardOptions,
        *,
        mask=None,
        score_mod: ScoreMod | None = None,
        joint_mod: Callable | None = None,
        runtime=None,
    ):
        self.options = options
        self.mask = mask
        self.score_mod = score_mod
        self.joint_mod = joint_mod
        self.runtime = dict(runtime or {})
        self._configs: dict = {}

    def config(self, tensors, lists, score_mod_buffers):
        """``tensors``: Q, K, V, O, dO, dQ, dK and dV."""
        layout_key = tuple(
            (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
            for tensor in (*tensors, *lists, *score_mod_buffers)
        )
        config = self._configs.get(layout_key)
        if config is None:
            config, reason = backward_config(
                *(TensorSpec.of(tensor) for tensor in tensors),
                tuple(TensorSpec.of(tensor) for tensor in lists),
                options=self.options,
                mask=self.mask,
                has_score_mod=self.score_mod is not None,
                score_mod_buffers=tuple(TensorSpec.of(tensor) for tensor in score_mod_buffers),
                runtime=self.runtime,
            )
            if config is None:
                raise ValueError(f"FlyDSL flex backward cannot run these tensors: {reason}")
            self._configs[layout_key] = config
        return config

    def __call__(
        self,
        query,
        key,
        value,
        out,
        grad_out,
        logsumexp,
        grad_key,
        grad_value,
        lists,
        *,
        grad_query,
        delta=None,
        mask_buffers=(),
        score_mod_buffers=(),
        stream=None,
        launch=default_launch,
    ):
        """Write dQ to ``grad_query`` and dK and dV to ``grad_key`` and
        ``grad_value`` from the log2 ``logsumexp``. With
        ``has_grad_logsumexp``, ``delta`` is the fp32 [B * Hq * padded Sq] LSE
        gradient, zero past Sq, which the kernels overwrite."""
        if stream is None:
            stream = torch.cuda.current_stream()
        tensors = (query, key, value, out, grad_out, grad_query, grad_key, grad_value)
        config = self.config(tensors, lists, score_mod_buffers)
        kwargs = dict(config.kwargs)
        if self.score_mod is not None:
            kwargs.update(
                score_mod=self.score_mod.fn,
                joint_mod=self.joint_mod,
                score_mod_aux=self.score_mod.aux,
                score_mod_buffer_count=len(score_mod_buffers),
                score_mod_buffer_dtypes=tuple(str(tensor.dtype).removeprefix("torch.") for tensor in score_mod_buffers),
                mod_key=self.score_mod.key,
            )
        jit = _build("build_flex_attn_bwd_module", kwargs)
        batch, heads, seq_q, qk_dim = query.shape
        rows, padded = batch * heads, padded_query_length(seq_q)
        device = query.device
        if (delta is None) == self.options.has_grad_logsumexp:
            raise ValueError("FlyDSL flex backward takes delta exactly with has_grad_logsumexp")
        if delta is None:
            delta = torch.empty(rows * padded, dtype=torch.float32, device=device)
        workspace = torch.empty(
            rows * config.dq_partitions * padded * qk_dim,
            dtype=torch.float32 if self.options.dq_accum_fp32 else query.dtype,
            device=device,
        )
        # Block lists are walked from each KV block through transposed copies.
        kv_chunks, q_chunks = 1, 1
        if config.mask_traversal == bwd_utils.MASK_TRAVERSAL_BLOCK_LIST:
            kv_chunks, q_chunks = _ceil_div(key.shape[2], BLOCK_SIZE), _ceil_div(seq_q, BLOCK_SIZE)
        transposed = tuple(
            torch.empty(numel, dtype=torch.int32, device=device)
            for numel in (rows * kv_chunks, rows * kv_chunks * q_chunks) * 2
        )
        captures = (*mask_buffers, *score_mod_buffers)
        if config.capture_table:
            table = torch.empty(len(captures), dtype=torch.int64, device=device)
            _fill_capture_table(table, captures, stream, launch, config.runtime_sizes)
            # Mask captures with runtime extents also pass their layouts.
            captures = (
                table,
                *(
                    buffer
                    for buffer, shape, strides in zip(mask_buffers, *_mask_layouts(self.mask))
                    if _is_runtime(shape) or _is_runtime(strides)
                ),
            )
        # Unused capture slots alias the block counts.
        captures = (*captures, *(lists[0],) * (bwd_utils.MAX_DIRECT_CAPTURES - len(captures)))
        launch(
            jit,
            (
                query,
                key,
                value,
                out,
                logsumexp,
                grad_out,
                grad_query,
                grad_key,
                grad_value,
                *lists,
                delta,
                *transposed,
                *captures,
                workspace,
            ),
            stream,
            runtime_layout=config.runtime_sizes,
        )
        return grad_query
