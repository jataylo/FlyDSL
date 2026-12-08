# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Host-side contracts of the FlexAttention kernels: planning, target limits and
builder validation. None of these compile or launch a kernel."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from flydsl.kernels.flex_attention import (
    build_flex_attn_bwd_module,
    build_flex_attn_fwd_dualwave_module,
    build_flex_attn_fwd_module,
    utils,
)
from flydsl.kernels.flex_attention import split_bwd_dq as dq
from flydsl.kernels.flex_attention.bwd_utils import (
    MAX_BUFFER_VIEW_BYTES,
    MAX_DQ_WORKSPACE_BYTES,
    backward_single_pass,
    choose_dq_partitions,
    classify_mask_traversal,
    dq_workspace_head_group,
)
from flydsl.kernels.flex_attention.plan import forward_kv_splits, forward_plan, forward_value_slice
from flydsl.kernels.flex_attention.target import FLEX_ARCH, GFX950_LIMITS, target_limits

pytestmark = [pytest.mark.l0_backend_agnostic]

_CAUSAL_PROGRAM = (("ge", 2, 3),)


@pytest.mark.parametrize(
    "strides,expected",
    [
        ((("seq", 8), 128, 8, 1), (128, 128, 8, 1)),
        ((None, 128, 8, 1), (4096, 128, 8, 1)),
        ((("seq", 8), None, 8, 1), (128, 128, 8, 1)),
    ],
)
def test_mixed_runtime_strides(strides, expected):
    with mock.patch.object(utils, "layout_extents", return_value=((), (4096, 128, 8, 1))):
        assert utils.runtime_strides(strides, object(), 16) == expected


def test_split_backward_row_descriptors():
    ctx = SimpleNamespace(
        lse_tokens_i32=16384,
        num_head_q=65536,
        batch_idx=3,
        q_head_idx=65535,
        q_row_off=0,
        LSE=object(),
        Delta=object(),
    )
    with mock.patch.object(dq.fx, "Index", int), mock.patch.object(dq.ops, "make_buffer_rsrc") as resource:
        dq.BwdDqKernelContext.init_row_inputs(ctx)
    span = 16384 * 4
    base = (3 * 65536 + 65535) * span
    assert [entry.args for entry in resource.call_args_list] == [(ctx.LSE, base, span), (ctx.Delta, base, span)]
    assert (ctx.row_base, ctx.row_oob_off) == (0, 16384)


@pytest.mark.parametrize(
    "sizes,heads,requested,expected",
    [
        # (B, Sq, Sk), (Hq, Hkv): B * Hkv one-wave CTAs fill 256 CUs.
        pytest.param((1, 1, 131072), (8, 8), True, 32, id="b1_hkv8_128k"),
        pytest.param((4, 1, 131072), (32, 8), True, 8, id="b4_gqa_128k"),
        # Eight 128-key blocks per split at least.
        pytest.param((1, 1, 4096), (8, 8), True, 4, id="min_blocks"),
        pytest.param((1, 1, 1000), (8, 8), True, 1, id="short_kv"),
        pytest.param((0, 1, 4096), (8, 8), True, 1, id="empty_batch"),
        pytest.param((64, 1, 131072), (8, 8), True, 1, id="full_grid"),
        pytest.param((1, 16, 65536), (64, 4), True, 64, id="eight_wave_rows"),
        pytest.param((1, 1, 1 << 20), (1, 1), True, 256, id="most_splits"),
        pytest.param((1, 128, 131072), (8, 8), True, 1, id="prefill"),
        pytest.param((1, 1, 131072), (8, 8), False, 1, id="off"),
        pytest.param((1, 1, 131072), (8, 8), 6, 6, id="requested"),
        pytest.param((1, 1, 300), (8, 8), 6, 3, id="requested_past_blocks"),
    ],
)
def test_forward_kv_splits(sizes, heads, requested, expected):
    batch, seq_q, seq_kv = sizes
    splits = forward_kv_splits(
        batch_size=batch,
        num_q_heads=heads[0],
        num_kv_heads=heads[1],
        seq_q=seq_q,
        seq_kv=seq_kv,
        qk_head_dim=128,
        v_head_dim=128,
        requested=requested,
        target=GFX950_LIMITS,
    )
    assert splits == expected


def test_target_limits():
    if torch.version.hip is None or not torch.cuda.is_available():
        assert target_limits() == GFX950_LIMITS
        return
    props = torch.cuda.get_device_properties(0)
    expected = GFX950_LIMITS
    if props.gcnArchName.split(":", 1)[0] == FLEX_ARCH:
        expected = (props.shared_memory_per_block, props.multi_processor_count)
    assert target_limits(torch.device("cuda", 0)) == expected


def test_plans_follow_target_limits():
    half_cus = GFX950_LIMITS._replace(num_cus=128)
    small_lds = GFX950_LIMITS._replace(lds_bytes=128 << 10)
    decode = {
        "batch_size": 1,
        "num_q_heads": 8,
        "num_kv_heads": 8,
        "seq_q": 1,
        "seq_kv": 131072,
        "qk_head_dim": 128,
        "v_head_dim": 128,
    }
    # Split-KV fills each CU with one CTA, so it stops once B * Hkv does.
    assert forward_kv_splits(**decode, target=GFX950_LIMITS) == 32
    assert forward_kv_splits(**decode, target=half_cus) == 16
    sixteen_batches = {**decode, "batch_size": 16}
    assert forward_plan(**sixteen_batches, target=GFX950_LIMITS)["two_wave_decode"]
    assert not forward_plan(**sixteen_batches, target=half_cus)["two_wave_decode"]
    # Narrower V slices and no full-width backward rows where LDS is smaller.
    assert forward_value_slice(384, 512, GFX950_LIMITS) == 256
    assert forward_value_slice(384, 512, small_lds) == 128
    assert backward_single_pass(256, 512, GFX950_LIMITS)
    assert not backward_single_pass(256, 512, small_lds)


@pytest.mark.parametrize(
    "seq_q,num_q_blocks,message",
    [
        (256, 2, "KV blocks of decode CTAs only"),
        (1, 1, "log2 statistics for its combine"),
    ],
)
def test_split_kv_builder_rejects(seq_q, num_q_blocks, message):
    with pytest.raises(ValueError, match=message):
        build_flex_attn_fwd_module(
            batch_size=1,
            num_q_heads=8,
            num_kv_heads=8,
            seq_q=seq_q,
            seq_kv=4096,
            qk_head_dim=128,
            v_head_dim=128,
            block_mask_batch=1,
            block_mask_heads=1,
            num_q_blocks=num_q_blocks,
            max_partial_blocks=32,
            max_full_blocks=32,
            sparse_q_block_size=128,
            sparse_kv_block_size=128,
            scale=1.0,
            kv_splits=2,
        )


@pytest.mark.parametrize(
    "program,buffers,dense,expected",
    [
        pytest.param((), (), True, "unmasked", id="unmasked"),
        pytest.param((), (), False, "block_list", id="user_block_mask"),
        pytest.param(_CAUSAL_PROGRAM, (), False, "block_list", id="user_causal"),
        pytest.param(_CAUSAL_PROGRAM, (), True, "block_list", id="causal"),
        pytest.param((), ((1, 1, 2, 2),), True, "block_list", id="block_states"),
    ],
)
def test_backward_mask_traversal(program, buffers, dense, expected):
    assert classify_mask_traversal(program, buffers, block_mask_is_dense=dense) == expected


@pytest.mark.parametrize("dq_accum_fp32", (True, False))
@pytest.mark.parametrize(
    "batch_heads,kv_batch_heads,seq_q,seq_kv,head_dim,key_rows,listed",
    [
        (1024, 1024, 8192, 8192, 192, 192, False),
        (32, 32, 16384, 16384, 192, 192, False),
        (32, 4, 32768, 32768, 192, 192, False),
        (32, 32, 65536, 65536, 128, 128, True),
        (16, 2, 4096, 131072, 192, 192, False),
        (2, 2, 174720, 256, 192, 128, True),
        (32, 8, 32768, 32768, 256, 64, False),
        (2, 2, 131072, 4096, 256, 64, True),
    ],
)
def test_backward_workspace_bound(
    dq_accum_fp32, batch_heads, kv_batch_heads, seq_q, seq_kv, head_dim, key_rows, listed
):
    element_bytes = 4 if dq_accum_fp32 else 2

    def partitions_for(slot_limit=None):
        return choose_dq_partitions(
            batch_heads,
            seq_q,
            key_rows,
            element_bytes,
            qk_head_dim=head_dim,
            key_sequence_length=seq_kv,
            compute_batch_heads=kv_batch_heads,
            block_list=listed,
            target=GFX950_LIMITS,
            slot_limit=slot_limit,
        )

    partitions = partitions_for()
    assert partitions >= 1
    if listed:
        # The dQ layout pass tracks written block-list slots in 32 bits.
        assert partitions <= 32
    assert partitions <= -(-seq_kv // key_rows)
    slot_bytes = seq_q * head_dim * element_bytes
    assert batch_heads * partitions * slot_bytes <= MAX_DQ_WORKSPACE_BYTES
    assert partitions * slot_bytes * dq_workspace_head_group(batch_heads) <= MAX_BUFFER_VIEW_BYTES
    for limit in (1, 3, partitions, 2 * partitions):
        assert partitions_for(limit) == min(partitions, limit)


def test_backward_workspace_rejects_oversized_slot():
    # One slot of a 32-head workspace group no longer fits a buffer view.
    with pytest.raises(ValueError, match="32-bit buffer range"):
        choose_dq_partitions(32, 174848, 192, 4, qk_head_dim=192)


def _build_backward(**kwargs):
    options = {
        "num_heads": 8,
        "sequence_length": 256,
        "num_kv_heads": 2,
        "kv_sequence_length": 384,
        "block_mask_heads": 1,
        "mask_program": _CAUSAL_PROGRAM,
        "mask_program_output": 4,
        **kwargs,
    }
    return build_flex_attn_bwd_module(
        1,
        options.pop("num_heads"),
        options.pop("sequence_length"),
        128,
        128,
        "bf16",
        128,
        128,
        lse_in_log2=True,
        **options,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"block_mask_heads": 1},
        {"block_mask_heads": 2},
        {"block_mask_heads": 8},
        {"sequence_length": 1000, "kv_sequence_length": 200},
        {"sequence_length": 1, "kv_sequence_length": 77},
        {"mask_program": (), "block_mask_is_dense": True},
    ],
)
def test_backward_builder_accepts(kwargs):
    assert callable(_build_backward(**kwargs))


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"num_kv_heads": 3}, "num_heads divisible by num_kv_heads"),
        ({"kv_sequence_length": 0}, "positive kv_sequence_length"),
        ({"sequence_length": 0}, "positive sequence_length"),
        ({"block_mask_heads": 4}, "1, num_kv_heads, or num_heads"),
    ],
)
def test_backward_builder_rejects(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _build_backward(**kwargs)


@pytest.mark.parametrize(
    "overrides,expected",
    [
        pytest.param({"head_dim": 64}, r"\(QK, V\) head dims", id="head_dim"),
        pytest.param({"head_dim": 128, "v_head_dim": 64}, r"\(QK, V\) head dims", id="v_head_dim"),
        pytest.param(
            {"v_stride": (1024 * 8 * 132, 132, 8 * 132, 1)},
            "value strides .* multiples of 8",
            id="unaligned_row_stride",
        ),
        pytest.param({"seq_len": 256}, "Sk >= 384", id="short"),
        pytest.param({"kv_seq_len": 256}, "Sk >= 384", id="short_kv"),
        pytest.param({"seq_len": 0}, "Sq > 0", id="empty_q"),
        pytest.param({"dtype_str": "fp32"}, "bf16/f16", id="dtype"),
        pytest.param({"num_kv_heads": 3}, "Hq % Hkv", id="gqa_ratio"),
        pytest.param(
            {"q_stride": (1024 * 8 * 256, 256, 8 * 256, 2)},
            r"query strides \(B, H, S, 1\)",
            id="strided_head_dim",
        ),
        pytest.param(
            {"causal": False, "mask_program": _CAUSAL_PROGRAM},
            "mask programs on block lists",
            id="mask_without_block_lists",
        ),
        pytest.param({"block_lists": True}, "causal or block lists", id="causal_block_lists"),
        pytest.param(
            {"causal": False, "block_lists": True, "kv_seq_len": 128 * 8193},
            "at most 8192 KV blocks",
            id="too_many_kv_blocks",
        ),
        pytest.param(
            {
                "causal": False,
                "block_lists": True,
                "batch_size": None,
                "seq_len": None,
                "plan": {"mask_last_tile": False, "mask_second_last_tile": False},
            },
            "kv_blocks plan bound",
            id="runtime_sk_without_bound",
        ),
        pytest.param(
            {"causal": False, "block_lists": True, "block_mask_heads": 3},
            "heads 1, Hkv or Hq",
            id="block_mask_heads",
        ),
        pytest.param({"head_dim": 128, "num_waves": 4}, "4-wave dual-wave", id="four_waves_d128"),
        pytest.param({"head_dim": 128, "num_waves": 6}, "8 or 4 waves", id="six_waves"),
        pytest.param({"head_dim": 192}, r"\(QK, V\) head dims", id="eight_waves_d192"),
        pytest.param({"head_dim": 128, "kv_head_dims": (96, 96)}, "4 waves only", id="kv_head_dims_8_waves"),
        pytest.param(
            {"head_dim": 192, "num_waves": 4, "kv_head_dims": (224, 224)},
            "up to the head dims",
            id="kv_head_dims_wider",
        ),
        pytest.param(
            {"head_dim": 256, "num_waves": 4, "causal": False, "block_lists": True, "kv_seq_len": 128 * 6909},
            "at most 6908 KV blocks",
            id="too_many_kv_blocks_d256",
        ),
    ],
)
def test_dualwave_builder_validates_contract(overrides, expected):
    kwargs = {
        "batch_size": 1,
        "num_q_heads": 8,
        "num_kv_heads": 8,
        "seq_len": 1024,
        "scale": 128**-0.5,
        "causal": True,
        **overrides,
    }
    with pytest.raises(ValueError, match=expected):
        build_flex_attn_fwd_dualwave_module(**kwargs)
