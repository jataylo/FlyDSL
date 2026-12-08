# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""``flex_attention.interface``: the forward's and fused backward's gating,
their per-layout plan and build caches, value slicing, split KV and runtime
extents, against eager fp64 attention."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("FlexAttention kernels need a GPU", allow_module_level=True)

from flydsl.kernels.flex_attention import interface  # noqa: E402
from flydsl.kernels.flex_attention.mask_compiler import MaskProgram  # noqa: E402
from tests.kernels.test_flex_attention_kernels import (  # noqa: E402
    LOG2E,
    Case,
    _assert_close,
    _backward_inputs,
    _mask,
    _metadata,
    _reference,
    bf16,
    fp16,
    pytestmark,  # noqa: F401
)


def _run(case, options, *, runtime=None, forward=None, seed=0):
    query, key, value = case.inputs(seed)
    _, (program, output) = _mask(case.mask, case.seq_q, case.seq_kv)
    mask = MaskProgram(program, output, (), ())
    if forward is None:
        forward = interface.Forward(options, mask=mask, runtime=runtime)
    lse, max_scores = (torch.empty(query.shape[:3], device="cuda") for _ in range(2))
    out = torch.empty(*query.shape[:3], case.v_dim, device="cuda", dtype=case.dtype)
    forward(query, key, value, lse, max_scores, _metadata(case.block_mask()), out=out)
    torch.cuda.synchronize()
    allowed, scale = case.allowed(), options.scale
    golden_out, golden_lse, _ = _reference(query, key, value, allowed, scale)
    low_out, low_lse, _ = _reference(query, key, value, allowed, scale, dtype=torch.float32)
    _assert_close(out, low_out.to(case.dtype), golden_out)
    _assert_close(lse / LOG2E, low_lse, golden_lse, atol=0.01)
    return forward


def _options(case, **options):
    return interface.ForwardOptions(scale=case.qk_dim**-0.5, **options)


def _config(case, options, mask="causal"):
    query, key, value = case.inputs()
    _, (program, output) = _mask(mask, case.seq_q, case.seq_kv)
    lists = _metadata(case.block_mask())
    out = torch.empty(*query.shape[:3], case.v_dim, device="cuda", dtype=case.dtype)
    specs = [interface.TensorSpec.of(tensor) for tensor in (query, key, value, out)]
    return interface.forward_config(
        *specs,
        tuple(interface.TensorSpec.of(tensor) for tensor in lists),
        options=options,
        mask=MaskProgram(program, output, (), ()),
    )


@pytest.mark.parametrize(
    "case, options, variant, value_slices, kv_splits",
    [
        pytest.param(Case((1, 4, 2, 384, 384)), {}, "fused", 1, 1, id="causal"),
        pytest.param(Case((2, 2, 2, 1000, 1000), mask="dense"), {}, "fused", 1, 1, id="ragged_dense"),
        pytest.param(Case((1, 4, 2, 512, 512), (512, 512), "document"), {}, "fused", 4, 1, id="value_slices"),
        pytest.param(
            Case((1, 16, 4, 4, 2048), (128, 128), "bottom_right", fp16),
            {"split_kv": True},
            "fused",
            1,
            None,
            id="split_kv_decode",
        ),
        pytest.param(
            Case((4, 16, 16, 1024, 1024), mask="dense"),
            {"variant": "auto", "block_mask_is_dense": True},
            "dualwave",
            1,
            1,
            id="auto_dualwave",
        ),
        pytest.param(
            Case((1, 4, 4, 1024, 1024), mask="document"),
            {"variant": "dualwave"},
            "dualwave",
            1,
            1,
            id="dualwave_lists",
        ),
    ],
)
def test_forward(case, options, variant, value_slices, kv_splits):
    options = _options(case, **options)
    config, reason = _config(case, options, case.mask)
    assert config is not None, reason
    assert config.variant == variant and config.value_slices == value_slices
    if kv_splits is None:
        assert config.kv_splits > 1
    else:
        assert config.kv_splits == kv_splits
    _run(case, options)


def test_unsupported_reason():
    case = Case((1, 4, 2, 384, 384), (128, 128), dtype=bf16)
    query, key, value = case.inputs()
    lists = tuple(interface.TensorSpec.of(tensor) for tensor in _metadata(case.block_mask()))
    specs = [interface.TensorSpec.of(tensor) for tensor in (query, key, value, query)]
    key_spec = interface.TensorSpec(specs[1].shape, specs[1].stride, torch.float16)
    config, reason = interface.forward_config(specs[0], key_spec, *specs[2:], lists, options=_options(case))
    assert config is None and reason == "requires query, key, and value to have the same dtype"


def test_runtime_sizes_share_a_build():
    """With runtime B, Sq and Sk every sequence length reuses one build."""
    options = _options(Case((1, 4, 2, 384, 384)))
    runtime = {
        name: None
        for name in (
            "batch_size",
            "seq_q",
            "seq_kv",
            "block_mask_batch",
            "num_q_blocks",
            "max_partial_blocks",
            "max_full_blocks",
        )
    }
    runtime.update(
        q_stride=(("seq", 512), ("seq", 128), 128, 1),
        k_stride=(("seq", 256), ("seq", 128), 128, 1),
        v_stride=(("seq", 256), ("seq", 128), 128, 1),
        o_stride=(("seq", 512), ("seq", 128), 128, 1),
    )
    forward = None
    builds = len(interface._builds)
    for seq in (1000, 1100, 1500):
        forward = _run(Case((1, 4, 2, seq, seq)), options, runtime=runtime, forward=forward)
    assert len(forward._configs) == 3
    assert len(interface._builds) == builds + 1


def _run_backward(case, grad_lse, *, runtime=None, backward=None):
    (query, key, value, out, lse, grad_out, dlse), low, golden = _backward_inputs(case, grad_lse)
    dense = case.mask == "dense"
    if backward is None:
        mask = None
        if not dense:
            _, (program, output) = _mask(case.mask, case.seq_q, case.seq_kv)
            mask = MaskProgram(program, output, (), ())
        options = interface.BackwardOptions(
            scale=case.qk_dim**-0.5,
            dq_accum_fp32=case.options.get("dq_accum_fp32", True),
            has_grad_logsumexp=grad_lse,
            block_mask_is_dense=dense,
        )
        backward = interface.Backward(options, mask=mask, runtime=runtime)
    delta = None
    if grad_lse:
        rows = case.batch * case.q_heads
        delta = torch.zeros(rows, interface.padded_query_length(case.seq_q), device="cuda")
        delta[:, : case.seq_q] = dlse.reshape(rows, -1) / LOG2E
        delta = delta.view(-1)
    grads = [torch.empty_like(tensor) for tensor in (query, key, value)]
    backward(
        query,
        key,
        value,
        out,
        grad_out,
        (lse * LOG2E).contiguous(),
        *grads[1:],
        _metadata(case.block_mask()),
        grad_query=grads[0],
        delta=delta,
    )
    torch.cuda.synchronize()
    for actual, expected, exact in zip(grads, low, golden):
        _assert_close(actual, expected.to(case.dtype), exact)
    return backward


@pytest.mark.parametrize("grad_lse", [False, True], ids=["dout", "dlse"])
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Case((1, 2, 2, 256, 256), (192, 128), dq_accum_fp32=False), id="causal_dq16"),
        pytest.param(Case((1, 4, 2, 384, 640), mask="dense"), id="cross_gqa_dense"),
        pytest.param(Case((1, 4, 1, 640, 384)), id="cross_mqa_causal"),
        pytest.param(Case((1, 4, 2, 1000, 1300), mask="window"), id="ragged_window"),
    ],
)
def test_backward(case, grad_lse):
    _run_backward(case, grad_lse)


def test_backward_runtime_sizes_share_a_build():
    """With runtime B, Sq and Sk and the symbolic call's plan, every sequence
    length reuses one build."""
    first = Case((1, 4, 2, 1000, 1000))
    query, key, value = first.inputs()
    lists = tuple(interface.TensorSpec.of(tensor) for tensor in _metadata(first.block_mask()))
    q_spec, kv_spec = (interface.TensorSpec.of(tensor) for tensor in (query, key))
    _, (program, output) = _mask("causal", first.seq_q, first.seq_kv)
    mask = MaskProgram(program, output, (), ())
    options = interface.BackwardOptions(scale=first.qk_dim**-0.5)
    config, reason = interface.backward_config(
        q_spec, kv_spec, kv_spec, q_spec, q_spec, q_spec, kv_spec, kv_spec, lists, options=options, mask=mask
    )
    assert config is not None, reason
    q_stride, kv_stride = (("seq", 512), ("seq", 128), 128, 1), (("seq", 256), ("seq", 128), 128, 1)
    runtime = {
        name: None
        for name in (
            "batch_size",
            "sequence_length",
            "kv_sequence_length",
            "block_mask_batch",
            "max_partial_blocks",
            "max_full_blocks",
        )
    }
    runtime.update(
        {f"{name}_stride": q_stride for name in ("q", "out", "do", "dq")},
        **{f"{name}_stride": kv_stride for name in ("k", "v", "dk", "dv")},
        # As backward_plan plans a runtime Sk: KV owners can outnumber the dQ slots.
        plan={**config.kwargs["plan"], "dq_accumulates": True},
    )
    backward = None
    builds = len(interface._builds)
    for seq in (1000, 1100, 1500):
        backward = _run_backward(Case((1, 4, 2, seq, seq)), False, runtime=runtime, backward=backward)
    assert len(backward._configs) == 3
    assert {entry.dq_partitions for entry in backward._configs.values()} == {config.dq_partitions}
    assert len(interface._builds) == builds + 1
