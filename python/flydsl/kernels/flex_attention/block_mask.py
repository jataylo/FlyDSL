# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""BlockMask metadata as the kernels read it, in plain torch ops.

The kernels walk 128x128 block lists: per (batch, head, Q block) a count and the
KV block indices, ascending, partial and full lists apart. ``prepare_block_mask``
rewrites a FlexAttention BlockMask of other block sizes, or a GQA decode mask
the kernels cannot read per query head, into such lists. Sizes may be SymInts,
so a compiler can trace it into its graph.
"""

import math
from dataclasses import dataclass

import torch

BLOCK_SIZE = 128
BLOCK_STATE_EMPTY, BLOCK_STATE_PARTIAL, BLOCK_STATE_FULL = 0, 1, 2


@dataclass(frozen=True)
class PreparedBlockMask:
    """The lists the kernels read, and when they no longer say which scores a
    block keeps, the int8 ``BLOCK_STATE_*`` the mask program reads per block of
    ``state_block_sizes`` (see ``mask_compiler.add_block_states``)."""

    kv_num_blocks: torch.Tensor
    kv_indices: torch.Tensor
    full_kv_num_blocks: torch.Tensor
    full_kv_indices: torch.Tensor
    block_sizes: tuple[int, int]
    states: torch.Tensor | None = None
    state_block_sizes: tuple[int, int] = (BLOCK_SIZE, BLOCK_SIZE)

    @property
    def lists(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.kv_num_blocks, self.kv_indices, self.full_kv_num_blocks, self.full_kv_indices


def _ceil_div(value, divisor):
    return -(-value // divisor)


def overlapped_blocks(size: int) -> int:
    """The most blocks of ``size`` that one 128-wide block overlaps."""
    if size % BLOCK_SIZE == 0 or BLOCK_SIZE % size == 0:
        return max(1, BLOCK_SIZE // size)
    # 128-wide blocks start at multiples of gcd(size, 128) within a block.
    return (size - math.gcd(size, BLOCK_SIZE) + BLOCK_SIZE - 1) // size + 1


def state_block_size(size: int) -> int:
    """The block size of the states of BlockMask blocks of ``size``: for a size
    that does not tile 128, its largest power-of-two factor if >= 16, so kernels
    find states with a shift."""
    step = size & -size
    if size % BLOCK_SIZE and BLOCK_SIZE % size and step >= 16:
        return step
    return size


def block_states(
    kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices, *, shape, num_user_kv_blocks, repeats=(1, 1)
):
    """The int8 ``shape`` BLOCK_STATE_* of BlockMask lists, ``repeats`` states
    per BlockMask block in each of the Q and KV dims; states past ``shape`` and
    blocks at or past ``num_user_kv_blocks`` are dropped."""
    device = kv_num_blocks.device
    batch, heads, user_q_blocks = kv_num_blocks.shape
    q_repeat, kv_repeat = repeats
    numel = math.prod(shape)
    # One slot past the states takes the stores of unlisted slots.
    flat = torch.zeros(numel + 1, dtype=torch.int8, device=device)
    q_state = (torch.arange(user_q_blocks, device=device)[:, None] * q_repeat + torch.arange(q_repeat, device=device))[
        :, :, None, None
    ]
    row = (torch.arange(batch, device=device)[:, None] * heads + torch.arange(heads, device=device)).view(
        batch, heads, 1, 1, 1, 1
    )
    # The full list is scattered last, so it wins for a block in both lists.
    for state, (counts, indices) in (
        (BLOCK_STATE_PARTIAL, (kv_num_blocks, kv_indices)),
        (BLOCK_STATE_FULL, (full_kv_num_blocks, full_kv_indices)),
    ):
        slots = torch.arange(indices.shape[-1], device=device)
        listed = (slots < counts[..., None]) & (indices >= 0) & (indices < num_user_kv_blocks)
        kv_state = (indices.long()[..., None] * kv_repeat + torch.arange(kv_repeat, device=device))[:, :, :, None]
        keep = listed[:, :, :, None, :, None] & (q_state < shape[2]) & (kv_state < shape[3])
        offset = (row * shape[2] + q_state) * shape[3] + kv_state
        offset = torch.where(keep, offset, numel)
        flat = flat.scatter(0, offset.flatten(), torch.full_like(offset.flatten(), state, dtype=torch.int8))
    return flat[:numel].view(shape)


def _covered(num_blocks, size, user_blocks, device):
    """Per 128-wide block, the blocks of ``size`` it may overlap and whether it
    does, each [num_blocks, overlapped_blocks(size)]."""
    block = torch.arange(num_blocks, device=device)[:, None]
    offset = torch.arange(overlapped_blocks(size), device=device)
    if size % BLOCK_SIZE == 0:
        covered = block // (size // BLOCK_SIZE) + offset
        return covered, covered < user_blocks
    if BLOCK_SIZE % size == 0:
        covered = block * (BLOCK_SIZE // size) + offset
        return covered, covered < user_blocks
    covered = block * BLOCK_SIZE // size + offset
    return covered, (covered < user_blocks) & (covered <= (block * BLOCK_SIZE + BLOCK_SIZE - 1) // size)


def merged_flags(states, *, block_sizes, user_blocks, num_blocks):
    """Bool (full, partial) per 128x128 block of ``num_blocks`` (Q, KV) from
    the ``states`` of BlockMask blocks of ``block_sizes`` over ``user_blocks``.

    A block is full if every BlockMask block it overlaps is, partial if it
    overlaps a listed one. Blocks past the BlockMask count as full."""
    device = states.device
    (q_blocks, q_real), (kv_blocks, kv_real) = (
        _covered(count, size, user, device) for count, size, user in zip(num_blocks, block_sizes, user_blocks)
    )
    q_repeat, kv_repeat = (size // state_block_size(size) for size in block_sizes)
    q_state = (q_blocks * q_repeat).clamp(max=states.shape[2] - 1)
    kv_state = (kv_blocks * kv_repeat).clamp(max=states.shape[3] - 1)
    # [B, H, Q blocks, Q overlaps, KV blocks, KV overlaps]
    state = states[:, :, q_state[:, :, None, None], kv_state[None, None]]
    real = q_real[:, :, None, None] & kv_real[None, None]
    full = ~(real & (state != BLOCK_STATE_FULL)).any(5).any(3)
    listed = (real & (state != BLOCK_STATE_EMPTY)).any(5).any(3)
    return full, listed & ~full


def compact_block_lists(full, partial):
    """BlockMask (partial counts, partial indices, full counts, full indices)
    of bool [B, H, Q blocks, KV blocks] flags. Listed blocks come first, then
    the other blocks, so every slot past the count still holds a valid index."""
    lists = []
    for flags in (partial, full):
        counts = flags.sum(-1, dtype=torch.int32)
        indices = torch.argsort((~flags).to(torch.int8), dim=-1, stable=True).to(torch.int32)
        lists += [counts, indices]
    return tuple(lists)


def decode_union_flags(states, num_kv_heads):
    """Merge per-Q-head decode states [B, Hq, Q blocks, KV blocks] over each GQA
    group of heads h // (Hq / Hkv): a block stays full only if every head of the
    group lists it as full."""
    batch, heads, q_blocks, kv_blocks = states.shape
    grouped = states.view(batch, num_kv_heads, heads // num_kv_heads, q_blocks, kv_blocks)
    full = (grouped == BLOCK_STATE_FULL).all(2)
    return full, (grouped != BLOCK_STATE_EMPTY).any(2) & ~full


def _is_block_mask(lists, seq_q, block_size) -> bool:
    counts, indices, full_counts, full_indices = lists
    if any(tensor.dtype != torch.int32 for tensor in lists):
        return False
    shape = tuple(counts.shape)
    return (
        len(shape) == 3
        and shape[2] == _ceil_div(seq_q, block_size)
        and tuple(full_counts.shape) == shape
        and all(tensor.dim() == 4 and tuple(tensor.shape[:3]) == shape for tensor in (indices, full_indices))
    )


def prepare_block_mask(
    query,
    key,
    kv_num_blocks,
    kv_indices,
    full_kv_num_blocks=None,
    full_kv_indices=None,
    *,
    block_sizes,
    merge_decode_heads=True,
) -> PreparedBlockMask:
    """The lists the kernels read for a BlockMask of ``block_sizes`` (Q, KV) on
    [B, H, S, D] ``query`` and ``key``, which give only sizes.

    - A GQA decode mask of Hkv rows repeats over the Hq query heads (head h
      reads row h % Hkv, as Triton reads it); a decode mask of Hq rows is merged
      per KV head, the states keeping each head's own blocks. Both only with
      ``merge_decode_heads``, as the forward kernels read them.
    - Other block sizes become 128x128 lists; sizes that do not tile 128 also
      keep the states of their own blocks.
    Lists it cannot read are returned unchanged, with their block sizes.
    """
    if full_kv_num_blocks is None:
        full_kv_num_blocks = torch.zeros_like(kv_num_blocks)
        full_kv_indices = kv_indices.new_zeros(*kv_num_blocks.shape, 1)
    lists = (kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices)
    _, num_q_heads, seq_q, _ = query.shape
    _, num_kv_heads, seq_kv, _ = key.shape
    is_decode = merge_decode_heads and 0 < seq_q < BLOCK_SIZE
    is_gqa = 1 < num_kv_heads < num_q_heads and num_q_heads % num_kv_heads == 0
    if is_decode and is_gqa and all(tensor.shape[1] == num_kv_heads for tensor in lists):
        lists = tuple(
            tensor.repeat(1, num_q_heads // num_kv_heads, *[1] * (tensor.dim() - 2)).contiguous() for tensor in lists
        )
    block_sizes = tuple(int(size) for size in block_sizes)
    # One Q block for decode, which a symbolic ceil(Sq / 128) does not show.
    num_q_blocks = 1 if 0 < seq_q < BLOCK_SIZE else _ceil_div(seq_q, BLOCK_SIZE)
    num_blocks = (num_q_blocks, _ceil_div(seq_kv, BLOCK_SIZE))
    states, state_sizes = None, (BLOCK_SIZE, BLOCK_SIZE)
    if block_sizes != (BLOCK_SIZE, BLOCK_SIZE):
        if min(block_sizes) <= 0 or not _is_block_mask(lists, seq_q, block_sizes[0]):
            return PreparedBlockMask(*lists, block_sizes)
        batch, heads, user_q_blocks = lists[0].shape
        user_blocks = (user_q_blocks, _ceil_div(seq_kv, block_sizes[1]))
        steps = tuple(map(state_block_size, block_sizes))
        grid_states = block_states(
            *lists,
            shape=[batch, heads, *(_ceil_div(count * BLOCK_SIZE, step) for count, step in zip(num_blocks, steps))],
            num_user_kv_blocks=user_blocks[1],
            repeats=tuple(size // step for size, step in zip(block_sizes, steps)),
        )
        lists = compact_block_lists(
            *merged_flags(grid_states, block_sizes=block_sizes, user_blocks=user_blocks, num_blocks=num_blocks)
        )
        if any(size % BLOCK_SIZE for size in block_sizes):
            states, state_sizes = grid_states, steps
        block_sizes = (BLOCK_SIZE, BLOCK_SIZE)
    if (
        is_decode
        and num_kv_heads > 0
        and num_q_heads != num_kv_heads
        and num_q_heads % num_kv_heads == 0
        and seq_kv > 0
        and _is_block_mask(lists, seq_q, BLOCK_SIZE)
        and lists[0].shape[1] == num_q_heads
    ):
        batch, heads, _ = lists[0].shape
        head_states = block_states(*lists, shape=[batch, heads, 1, num_blocks[1]], num_user_kv_blocks=num_blocks[1])
        if states is None:
            # The union lists a block for every head of its group, so each head
            # keeps only the blocks its own lists hold.
            states = head_states
        lists = compact_block_lists(*decode_union_flags(head_states, num_kv_heads))
    return PreparedBlockMask(*lists, block_sizes, states, state_sizes)
