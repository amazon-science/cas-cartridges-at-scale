# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Locate and load cartridge files (`<name>_stepN.pt`).

A cartridge file is a `torch.save` pickle of the cartridge dict (keys, values, betas, ...).
Loading uses `torch.load(weights_only=False)`, so only load cartridges you trust.

Helpers take the suffix from `CART_SUFFIX`; use `cart_files` instead of hard-coding
`_step0.pt`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: The suffix every cartridge file carries.
CART_SUFFIX = ".pt"
CART_SUFFIXES = (CART_SUFFIX,)


def cart_files(directory: str | Path, stem_glob: str = "*", *, recursive: bool = False) -> list[Path]:
    """Every cart matching `<stem_glob><suffix>` in `directory`, sorted."""
    d = Path(directory)
    found: list[Path] = []
    for suffix in CART_SUFFIXES:
        found.extend((d.rglob if recursive else d.glob)(f"{stem_glob}{suffix}"))
    return sorted(found)


def load_cart(path: str | Path, map_location: Any = "cpu", *, mmap: bool = False) -> dict:
    """Load a cart dict saved with `torch.save`."""
    import torch  # deferred so that importing this module (e.g. for `cart_files`) does not need torch

    return torch.load(str(path), map_location=map_location, weights_only=False, mmap=mmap)
