#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""``prepare_block_mask`` against reference BlockMask merges, eagerly on the CPU."""

import itertools

import pytest
import torch

from flydsl.kernels.flex_attention import block_mask as bm


def _sizes(batch, heads, seq):
    """A [B, H, S, D] tensor that gives only sizes."""
    return torch.empty(batch, heads, seq, 0)


def _random_block_lists(generator, batch, heads, q_blocks, kv_blocks, garbage=-7):
    """Disjoint, unordered full/partial lists with garbage past each count."""
    shape = (batch, heads, q_blocks)
    counts = torch.zeros(shape, dtype=torch.int32)
    full_counts = torch.zeros_like(counts)
    indices = torch.full((*shape, kv_blocks), garbage, dtype=torch.int32)
    full_indices = torch.full_like(indices, garbage)
    for b, h, q in itertools.product(*map(range, shape)):
        order = torch.randperm(kv_blocks, generator=generator)
        listed = int(torch.randint(0, kv_blocks + 1, (), generator=generator))
        num_full = int(torch.randint(0, listed + 1, (), generator=generator))
        full_counts[b, h, q] = num_full
        counts[b, h, q] = listed - num_full
        full_indices[b, h, q, :num_full] = order[:num_full]
        indices[b, h, q, : listed - num_full] = order[num_full:listed]
    return counts, indices, full_counts, full_indices


def _add_duplicate_listings(generator, lists):
    """Fill free partial slots with copies of listed full and partial blocks.
    A block listed as both full and partial counts as full."""
    counts, indices, full_counts, full_indices = (t.clone() for t in lists)
    for b, h, q in itertools.product(*map(range, counts.shape)):
        count = int(counts[b, h, q])
        listed = torch.cat((full_indices[b, h, q, : full_counts[b, h, q]], indices[b, h, q, :count]))
        free = indices.size(-1) - count
        if not listed.numel() or not free:
            continue
        copies = int(torch.randint(1, free + 1, (), generator=generator))
        picks = torch.randint(0, listed.numel(), (copies,), generator=generator)
        indices[b, h, q, count : count + copies] = listed[picks]
        counts[b, h, q] = count + copies
    return counts, indices, full_counts, full_indices


def _causal_block_lists(batch, heads, seq_q, seq_kv, block_sizes):
    """The lists of a bottom-right causal BlockMask, as create_block_mask builds them."""
    user_q, user_kv = -(-seq_q // block_sizes[0]), -(-seq_kv // block_sizes[1])
    q = torch.arange(user_q * block_sizes[0])[:, None]
    kv = torch.arange(user_kv * block_sizes[1])[None]
    keep = (q + seq_kv - seq_q >= kv) & (q < seq_q) & (kv < seq_kv)
    keep = keep.view(user_q, block_sizes[0], user_kv, block_sizes[1])
    full, partial = keep.all(3).all(1), keep.any(3).any(1) & ~keep.all(3).all(1)
    lists = []
    for flags in (partial, full):
        flags = flags.expand(batch, heads, user_q, user_kv)
        lists += [
            flags.sum(-1, dtype=torch.int32),
            torch.argsort((~flags).to(torch.int8), dim=-1, stable=True).to(torch.int32),
        ]
    return tuple(lists)


def _dense_block_states(counts, indices, full_counts, full_indices, kv_blocks):
    """BLOCK_STATE_* per listed (b, h, q block, kv block); blocks at or past
    ``kv_blocks`` are dropped."""
    states = torch.zeros(*counts.shape, kv_blocks + 1, dtype=torch.int8)
    for (count, index), value in (((counts, indices), 1), ((full_counts, full_indices), 2)):
        slots = torch.arange(index.size(-1))
        listed = (slots < count[..., None]) & (index >= 0) & (index < kv_blocks)
        states.scatter_(-1, torch.where(listed, index, kv_blocks).long(), value)
        states[..., kv_blocks] = 0
    return states[..., :kv_blocks]


def _reference_merged(lists, block_sizes, seq_q, seq_kv):
    """(partial lists, full lists, states) of a BlockMask merged to 128x128;
    the states repeat over blocks of ``state_block_size``."""
    user = _dense_block_states(*lists, -(-seq_kv // block_sizes[1]))
    batch, heads = user.shape[:2]
    q_blocks, kv_blocks = -(-seq_q // 128), -(-seq_kv // 128)
    steps = [bm.state_block_size(size) for size in block_sizes]
    state_shape = (batch, heads, -(-q_blocks * 128 // steps[0]), -(-kv_blocks * 128 // steps[1]))
    expanded = user
    for dim, size, step in ((2, block_sizes[0], steps[0]), (3, block_sizes[1], steps[1])):
        expanded = expanded.repeat_interleave(size // step, dim)
    expanded = expanded[:, :, : state_shape[2], : state_shape[3]]
    states = torch.zeros(state_shape, dtype=torch.int8)
    states[:, :, : expanded.size(2), : expanded.size(3)] = expanded
    partial_lists, full_lists = {}, {}
    for b, h, q, kv in itertools.product(range(batch), range(heads), range(q_blocks), range(kv_blocks)):
        rows, columns = (
            range(block * 128 // size, -(-(block + 1) * 128 // size))
            for block, size in ((q, block_sizes[0]), (kv, block_sizes[1]))
        )
        covered = user[b, h, rows.start : rows.stop, columns.start : columns.stop]
        partial_lists.setdefault((b, h, q), [])
        full_lists.setdefault((b, h, q), [])
        if (covered == 2).all():
            full_lists[b, h, q].append(kv)
        elif (covered != 0).any():
            partial_lists[b, h, q].append(kv)
    return partial_lists, full_lists, states


def _reference_decode_union(counts, indices, full_counts, full_indices, num_kv_heads):
    batch, num_q_heads, _ = counts.shape
    group = num_q_heads // num_kv_heads
    partial_lists, full_lists = {}, {}
    for b, kv_head in itertools.product(range(batch), range(num_kv_heads)):
        heads = range(kv_head * group, (kv_head + 1) * group)
        partial = [set(indices[b, h, 0, : counts[b, h, 0]].tolist()) for h in heads]
        full = [set(full_indices[b, h, 0, : full_counts[b, h, 0]].tolist()) for h in heads]
        always_full = set.intersection(*full)
        full_lists[b, kv_head, 0] = sorted(always_full)
        partial_lists[b, kv_head, 0] = sorted(set.union(*full, *partial) - always_full)
    return partial_lists, full_lists


def _assert_lists(prepared, expected, num_kv_blocks):
    for (counts, indices), lists in zip((prepared.lists[:2], prepared.lists[2:]), expected, strict=True):
        assert indices.shape[-1] == num_kv_blocks
        # Tail slots past the count must still be valid block indices.
        assert ((indices >= 0) & (indices < num_kv_blocks)).all()
        for (b, h, q), blocks in lists.items():
            count = int(counts[b, h, q])
            assert indices[b, h, q, :count].tolist() == blocks, (b, h, q)


@pytest.mark.parametrize(
    "block_sizes,seq_q,seq_kv",
    [
        ((64, 64), 1000, 1000),
        ((16, 16), 256, 384),
        ((32, 64), 300, 700),
        ((128, 64), 512, 1000),
        ((64, 128), 1000, 512),
        ((256, 32), 600, 500),
        ((16, 256), 300, 900),
        ((16, 64), 100, 1000),
        ((96, 96), 1000, 1000),
        ((48, 24), 300, 700),
        ((8, 8), 256, 300),
        ((192, 192), 1000, 900),
        ((160, 96), 600, 1100),
        ((24, 256), 300, 900),
        ((256, 96), 600, 500),
        ((7, 300), 200, 1000),
        ((1000, 200), 1000, 700),
        ((24, 48), 5, 1000),
        ((112, 80), 700, 500),
    ],
)
def test_merge(block_sizes, seq_q, seq_kv):
    user_q_blocks, user_kv_blocks = -(-seq_q // block_sizes[0]), -(-seq_kv // block_sizes[1])
    generator = torch.Generator().manual_seed(seq_q + seq_kv + block_sizes[0])
    # Lists that disagree with any mask_mod, with one listed block past Sk, the
    # same lists with duplicate listings, and a causal BlockMask's lists.
    random_lists = _random_block_lists(generator, 2, 3, user_q_blocks, user_kv_blocks + 1)
    cases = (
        random_lists,
        _add_duplicate_listings(generator, random_lists),
        _causal_block_lists(2, 3, seq_q, seq_kv, block_sizes),
    )
    for lists in cases:
        partial_lists, full_lists, states = _reference_merged(lists, block_sizes, seq_q, seq_kv)
        prepared = bm.prepare_block_mask(_sizes(2, 3, seq_q), _sizes(2, 3, seq_kv), *lists, block_sizes=block_sizes)
        assert prepared.block_sizes == (128, 128)
        _assert_lists(prepared, (partial_lists, full_lists), -(-seq_kv // 128))
        if any(size % 128 for size in block_sizes):
            assert prepared.state_block_sizes == tuple(map(bm.state_block_size, block_sizes))
            torch.testing.assert_close(prepared.states, states, rtol=0, atol=0)
        else:
            assert prepared.states is None


@pytest.mark.parametrize(
    "q_factor,kv_factor,seq_q,seq_kv",
    [
        (2, 1, 1000, 1000),
        (1, 2, 1024, 1024),
        (2, 2, 1000, 1300),
        (1, 2, 256, 300),
        (1, 4, 513, 1100),
        (4, 1, 3, 640),
    ],
)
def test_split(q_factor, kv_factor, seq_q, seq_kv):
    """Blocks of multiples of 128 become their 128x128 tiles, those at or past
    ceil(Sk / 128) dropped."""
    user_q_blocks = -(-seq_q // (128 * q_factor))
    user_kv_blocks = -(-seq_kv // (128 * kv_factor))
    q_blocks, kv_blocks = -(-seq_q // 128), -(-seq_kv // 128)
    generator = torch.Generator().manual_seed(seq_q + seq_kv)
    lists = _random_block_lists(generator, 2, 3, user_q_blocks, user_kv_blocks)
    expected = []
    for counts, indices in (lists[:2], lists[2:]):
        expected.append(
            {
                (b, h, q): sorted(
                    block * kv_factor + tile
                    for block in indices[b, h, q // q_factor, : counts[b, h, q // q_factor]].tolist()
                    for tile in range(kv_factor)
                    if block * kv_factor + tile < kv_blocks
                )
                for b, h, q in itertools.product(range(2), range(3), range(q_blocks))
            }
        )
    prepared = bm.prepare_block_mask(
        _sizes(2, 3, seq_q), _sizes(2, 3, seq_kv), *lists, block_sizes=(128 * q_factor, 128 * kv_factor)
    )
    assert prepared.block_sizes == (128, 128) and prepared.states is None
    assert prepared.kv_num_blocks.shape == (2, 3, q_blocks)
    _assert_lists(prepared, expected, kv_blocks)


def _random_decode_lists(generator, batch, heads, num_kv_blocks, capacity, garbage=99):
    counts = torch.zeros(batch, heads, 1, dtype=torch.int32)
    full_counts = torch.zeros_like(counts)
    indices = torch.full((batch, heads, 1, capacity), garbage, dtype=torch.int32)
    full_indices = torch.full_like(indices, garbage)
    for b, h in itertools.product(range(batch), range(heads)):
        order = torch.randperm(num_kv_blocks, generator=generator)
        listed = int(torch.randint(0, capacity + 1, (), generator=generator))
        num_full = int(torch.randint(0, listed + 1, (), generator=generator))
        full, partial = order[:num_full].sort().values, order[num_full:listed].sort().values
        full_counts[b, h, 0], counts[b, h, 0] = full.numel(), partial.numel()
        full_indices[b, h, 0, : full.numel()] = full
        # Unsorted partial lists are legal BlockMask metadata.
        indices[b, h, 0, : partial.numel()] = partial.flip(0)
    return counts, indices, full_counts, full_indices


def _check_decode_union(lists, num_kv_heads, num_kv_blocks, seq_q=1):
    batch, num_q_heads = lists[0].shape[:2]
    prepared = bm.prepare_block_mask(
        _sizes(batch, num_q_heads, seq_q),
        _sizes(batch, num_kv_heads, num_kv_blocks * 128),
        *lists,
        block_sizes=(128, 128),
    )
    assert prepared.kv_num_blocks.shape == (batch, num_kv_heads, 1)
    _assert_lists(prepared, _reference_decode_union(*lists, num_kv_heads), num_kv_blocks)
    # Each query head keeps only the blocks its own lists hold.
    states = _dense_block_states(*lists, num_kv_blocks)
    torch.testing.assert_close(prepared.states, states, rtol=0, atol=0)


def test_decode_union_handwritten():
    # Hq=4, Hkv=2, 6 KV blocks. KV head 0: block 0 full for both heads, 3/4
    # full for one and partial for the other, 2 partial for one. KV head 1: one
    # head lists nothing (stale slots), so nothing is full.
    garbage = 99
    counts = torch.tensor([[[1], [2], [0], [1]]], dtype=torch.int32)
    indices = torch.tensor(
        [[[[2, garbage, garbage]], [[4, 3, garbage]], [[0, 0, 0]], [[5, 5, 5]]]],
        dtype=torch.int32,
    )
    full_counts = torch.tensor([[[3], [1], [0], [2]]], dtype=torch.int32)
    full_indices = torch.tensor(
        [[[[0, 3, 4]], [[0, garbage, garbage]], [[1, 1, 1]], [[1, 0, garbage]]]],
        dtype=torch.int32,
    )
    lists = (counts, indices, full_counts, full_indices)
    partial_lists, full_lists = _reference_decode_union(*lists, 2)
    assert full_lists[0, 0, 0] == [0] and partial_lists[0, 0, 0] == [2, 3, 4]
    assert full_lists[0, 1, 0] == [] and partial_lists[0, 1, 0] == [0, 1, 5]
    _check_decode_union(lists, 2, 6)


@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,num_kv_blocks,capacity", [(1, 8, 2, 7, 7), (2, 8, 1, 16, 5), (3, 6, 3, 3, 2)]
)
def test_decode_union_random(batch, q_heads, kv_heads, num_kv_blocks, capacity):
    generator = torch.Generator().manual_seed(q_heads * 1000 + num_kv_blocks)
    _check_decode_union(
        _random_decode_lists(generator, batch, q_heads, num_kv_blocks, capacity), kv_heads, num_kv_blocks
    )


def test_decode_union_many_blocks():
    # More listed blocks per row than 15 bits count.
    num_kv_blocks = (1 << 15) + 200
    generator = torch.Generator().manual_seed(11)
    order = torch.randperm(num_kv_blocks, generator=generator).to(torch.int32)
    half = (num_kv_blocks - 100) // 2
    halves = [order[100 : 100 + half], order[100 + half :]]
    counts = torch.tensor([[[len(blocks)] for blocks in halves]], dtype=torch.int32)
    indices = torch.stack([torch.nn.functional.pad(b, (0, num_kv_blocks - len(b))) for b in halves])
    full_indices = torch.nn.functional.pad(order[:100], (0, num_kv_blocks - 100))
    lists = (
        counts,
        indices.view(1, 2, 1, num_kv_blocks),
        torch.full((1, 2, 1), 100, dtype=torch.int32),
        full_indices.view(1, 1, 1, -1).expand(1, 2, 1, -1).contiguous(),
    )
    _check_decode_union(lists, 1, num_kv_blocks)


def test_gqa_decode_mask_of_kv_heads_repeats_over_query_heads():
    """Query head h reads row h % Hkv, as Triton reads a BlockMask of Hkv rows."""
    generator = torch.Generator().manual_seed(3)
    lists = _random_decode_lists(generator, 2, 2, 9, 6)
    tiled = tuple(t.repeat(1, 4, *[1] * (t.dim() - 2)) for t in lists)
    _check_decode_union_from(lists, tiled, num_q_heads=8, num_kv_heads=2, num_kv_blocks=9)


def _check_decode_union_from(lists, per_head_lists, *, num_q_heads, num_kv_heads, num_kv_blocks):
    prepared = bm.prepare_block_mask(
        _sizes(lists[0].shape[0], num_q_heads, 1),
        _sizes(lists[0].shape[0], num_kv_heads, num_kv_blocks * 128),
        *lists,
        block_sizes=(128, 128),
    )
    _assert_lists(prepared, _reference_decode_union(*per_head_lists, num_kv_heads), num_kv_blocks)


@pytest.mark.parametrize(
    "q_heads,kv_heads,mask_heads,seq_q,block_size,unchanged",
    [
        (8, 2, 8, 1, 128, False),
        (8, 2, 8, 3, 128, False),
        (8, 2, 1, 1, 128, True),
        (8, 2, 8, 128, 128, True),
        (2, 2, 2, 1, 128, True),
    ],
)
def test_decode_union_applies(q_heads, kv_heads, mask_heads, seq_q, block_size, unchanged):
    num_kv_blocks = 8
    lists = _random_decode_lists(torch.Generator().manual_seed(5), 1, mask_heads, num_kv_blocks, 4)
    if seq_q > block_size:
        lists = tuple(t.expand(1, mask_heads, -(-seq_q // block_size), *t.shape[3:]).contiguous() for t in lists)
    prepared = bm.prepare_block_mask(
        _sizes(1, q_heads, seq_q), _sizes(1, kv_heads, num_kv_blocks * 128), *lists, block_sizes=(block_size, 128)
    )
    assert all(a is b for a, b in zip(prepared.lists, lists)) == unchanged
    assert (prepared.states is None) == unchanged


def test_missing_full_lists_list_nothing():
    lists = _random_block_lists(torch.Generator().manual_seed(1), 1, 2, 4, 4)
    prepared = bm.prepare_block_mask(_sizes(1, 2, 512), _sizes(1, 2, 512), *lists[:2], block_sizes=(128, 128))
    assert prepared.lists[0] is lists[0] and prepared.lists[1] is lists[1]
    assert not prepared.full_kv_num_blocks.any()


def test_unreadable_lists_are_unchanged():
    lists = _random_block_lists(torch.Generator().manual_seed(2), 1, 2, 3, 4)
    # Sq = 1000 needs ceil(1000 / 64) = 16 rows of 64-row blocks, not 3.
    prepared = bm.prepare_block_mask(_sizes(1, 2, 1000), _sizes(1, 2, 256), *lists, block_sizes=(64, 64))
    assert all(a is b for a, b in zip(prepared.lists, lists)) and prepared.block_sizes == (64, 64)
