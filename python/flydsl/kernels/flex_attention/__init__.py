# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""gfx950 FlexAttention kernels, as PyTorch Inductor's ``BACKEND="FLYDSL"`` lowers to.

``interface`` runs the kernels on torch tensors, as ``flash_attn.cute.interface``
runs FA4's: ``forward_config``/``backward_config`` gate and plan an attention
from (possibly symbolic) shapes, and ``Forward``/``Backward`` plan it again per
layout, allocate their scratch and launch. ``mask_compiler`` lowers a mask_mod
graph to the kernels' mask programs and ``block_mask`` prepares BlockMask lists
in plain torch, which a compiler can trace. ``plan``, ``target`` and
``bwd_utils`` are plain Python and import no MLIR, so a lowering can plan
launches with them before it compiles anything. The builders are imported on
first use.
"""

import importlib
from typing import Any

# Bumped on any change to a builder's arguments, a plan's keys or the score_mod
# runtime that an existing caller would notice.
API_VERSION = 1

_EXPORT_MODULES = {
    "build_flex_attn_bwd_module": "bwd_gfx950",
    "build_flex_attn_fwd_dualwave_module": "fwd_dualwave_gfx950",
    "build_flex_attn_fwd_module": "fwd_gfx950",
    "build_flex_attn_split_kv_combine_module": "split_kv_combine",
    "build_split_bwd_dkdv": "split_bwd_dkdv",
    "build_split_bwd_dq": "split_bwd_dq",
}
__all__ = ["API_VERSION", *_EXPORT_MODULES]


def __getattr__(name: str) -> Any:
    submodule = _EXPORT_MODULES.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{submodule}"), name)
    globals()[name] = value
    return value
