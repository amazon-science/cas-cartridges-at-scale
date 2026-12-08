# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic cartridge cache: several trained cartridges packed into one KV prefix."""

import torch
import torch.nn as nn
from typing import Optional

from cartridges.cache import AttnConfig

# Padding value for masking_tensor (must not match any valid seq_id)
_MASKING_PAD_VALUE = -10_000_001


class DynamicCartridgeCache(nn.Module):
    """Cache that supports multiple cartridges packed into one KV prefix.

    Cartridges are stored in an nn.ModuleDict. Every cartridge's keys and values are placed at
    position 0 of the prefix (no RoPE rotation), in the order they are loaded.
    """

    def __init__(self, config: AttnConfig, device: Optional[str] = None):
        super().__init__()
        self.config = config
        self.device = device or "cuda"

        # Runtime cache (same as TrainableCache)
        self._keys = [None] * config.n_layers
        self._values = [None] * config.n_layers
        self._num_tokens = 0
        self._num_trainable_tokens = 0

        # Loaded cartridges (nn.ModuleDict for proper parameter registration)
        self.loaded_cartridges = nn.ModuleDict()

        self.cid_to_seqid = {}
        self.seqid_to_cid = {}
        self._stashed_cartridges = {}

        # Fixed token budget for the KV cache.  When set, the cache is
        # always padded to exactly this many tokens so that FlexAttention
        # sees a constant tensor shape and never recompiles.
        self._token_budget: int | None = None
        # Padding KV tensors (one per layer), allocated once.
        self._padding_keys: list[torch.Tensor | None] = [None] * config.n_layers
        self._padding_values: list[torch.Tensor | None] = [None] * config.n_layers
        self._num_padding_tokens: int = 0

        # Sequence IDs
        self._init_seq_ids = torch.tensor([], dtype=torch.long, device=self.device)
        self.register_buffer("_seq_ids", self._init_seq_ids)

    def shuffle_and_filter(self, relevant_cids: set[str] | None = None, max_active: int | None = None):
        """Optionally filter to at most max_active cartridges.

        System cartridge always stays. When filtering, relevant_cids + system
        are kept first; remaining budget is filled with extras.
        """
        self.restore_all_cartridges()
        if not self.loaded_cartridges:
            return

        # Filter to max_active: keep relevant first, fill with extras
        if max_active is not None and len(self.loaded_cartridges) > max_active:
            keep = set()
            system_id = "system" if "system" in self.loaded_cartridges else None
            if system_id:
                keep.add(system_id)
            for cid in self.loaded_cartridges:
                if relevant_cids and cid in relevant_cids:
                    keep.add(cid)
            # Fill remaining budget with non-relevant, non-system cartridges
            for cid in self.loaded_cartridges:
                if len(keep) >= max_active:
                    break
                if cid not in keep:
                    keep.add(cid)
            self.set_active_cartridges(keep)
        else:
            self._rebuild_seq_ids()

    def set_active_cartridges(self, active_cids: set[str]):
        """Temporarily hide cartridges not in active_cids.

        Hidden cartridges are stashed and restored on clear() or restore_all_cartridges().
        """
        for cid in list(self.loaded_cartridges.keys()):
            if cid not in active_cids:
                self._stashed_cartridges[cid] = self.loaded_cartridges.pop(cid)
        self._rebuild_seq_ids()

    def set_token_budget(self, token_budget: int) -> None:
        """Set a fixed token budget for the KV cache.

        When set, ``apply_token_budget`` trims ``loaded_cartridges`` to
        fit within the budget, and ``_rebuild_seq_ids`` pads the tail to
        exactly ``token_budget`` tokens.
        """
        self._token_budget = token_budget

    def apply_token_budget(self) -> None:
        """Remove cartridges that exceed the token budget from loaded_cartridges.

        Cartridges are kept in insertion order; the first ones that fit
        are retained, the rest are dropped.  Call this after populating
        ``loaded_cartridges`` and before ``_rebuild_seq_ids``.
        """
        if self._token_budget is None:
            return
        total = 0
        to_remove: list[str] = []
        for cid in list(self.loaded_cartridges.keys()):
            cart_tokens = self.loaded_cartridges[cid].num_cartridge_tokens()
            if total + cart_tokens > self._token_budget:
                to_remove.append(cid)
            else:
                total += cart_tokens
        for cid in to_remove:
            del self.loaded_cartridges[cid]

    def _ensure_system_first(self):
        """Guarantee the frozen ``system`` prefix is the first loaded cartridge.

        Several mutations (initial insertion in ``train.py``, ``swap_in``,
        ``restore_all_cartridges``) can append ``system`` out of order, so ordering is
        normalized here.
        """
        if "system" not in self.loaded_cartridges:
            return
        keys = list(self.loaded_cartridges.keys())
        if keys[0] == "system":
            return
        reordered = nn.ModuleDict()
        reordered["system"] = self.loaded_cartridges["system"]
        for cid in keys:
            if cid != "system":
                reordered[cid] = self.loaded_cartridges[cid]
        self.loaded_cartridges = reordered

    def _rebuild_seq_ids(self):
        """Rebuild sequence IDs based on cartridge order.

        Each cartridge gets a unique negative seq_id: -1, -2, -3, ...
        When a token budget is set, tail padding is appended with
        ``_MASKING_PAD_VALUE`` to reach exactly ``_token_budget`` tokens.
        """
        # Invariant: the frozen "system" prefix is always first (position 0).
        self._ensure_system_first()
        self.cid_to_seqid = {}
        seq_ids_list = []
        total_tokens = 0
        self._per_cart_pad = {}
        self._num_padding_tokens = 0

        for cartridge_id in self.loaded_cartridges.keys():
            num_tokens = self.loaded_cartridges[cartridge_id].num_cartridge_tokens()
            cartridge_seq_id = -(len(self.cid_to_seqid) + 1)
            self.cid_to_seqid[cartridge_id] = cartridge_seq_id
            seq_ids_list.append(
                torch.full((num_tokens,), cartridge_seq_id, dtype=torch.long, device=self.device)
            )
            total_tokens += num_tokens
            self._per_cart_pad[cartridge_id] = 0

        # Tail padding to reach exactly token_budget.
        if self._token_budget is not None and total_tokens < self._token_budget:
            tail_pad = self._token_budget - total_tokens
            seq_ids_list.append(
                torch.full((tail_pad,), _MASKING_PAD_VALUE, dtype=torch.long, device=self.device)
            )
            self._num_padding_tokens = tail_pad
            self._ensure_padding_tensors(tail_pad)

        self.seqid_to_cid = {v: k for k, v in self.cid_to_seqid.items()}
        if seq_ids_list:
            self._init_seq_ids = torch.cat(seq_ids_list)
        else:
            self._init_seq_ids = torch.tensor([], dtype=torch.long, device=self.device)

        self._seq_ids = self._init_seq_ids.clone()

    def _ensure_padding_tensors(self, pad_len: int) -> None:
        """Allocate or resize zero-filled padding KV tensors (always bf16)."""
        # Check if existing padding tensors are the right size.
        if (self._padding_keys[0] is not None
                and self._padding_keys[0].shape[2] == pad_len):
            return
        # Get shape info from the first loaded cartridge.
        ref_cart = next(iter(self.loaded_cartridges.values()))
        for layer_idx in range(self.config.n_layers):
            ref_k = ref_cart.trainable_keys[layer_idx]
            if ref_k is None:
                continue
            shape = (ref_k.shape[0], ref_k.shape[1], pad_len, ref_k.shape[3])
            self._padding_keys[layer_idx] = torch.zeros(
                shape, dtype=torch.bfloat16, device=ref_k.device,
            )
            self._padding_values[layer_idx] = torch.zeros(
                shape, dtype=torch.bfloat16, device=ref_k.device,
            )

    def _get_cartridge_keys_values(self, cartridge_id: str, layer_idx: int) -> tuple[list, list]:
        """Extract keys and values from a cartridge for a given layer.

        Casts to bf16 for the forward pass (parameters may be stored in fp32
        for numerical stability during optimization).

        Returns:
            Tuple of (keys_list, values_list) to prepend
        """
        cache = self.loaded_cartridges[cartridge_id]
        keys, values = [], []

        if cache._num_trainable_tokens > 0 and cache.trainable_keys[layer_idx] is not None:
            k, v = cache.trainable_keys[layer_idx], cache.trainable_values[layer_idx]
            if k is not None and v is not None:
                keys.append(k.to(torch.bfloat16))
                values.append(v.to(torch.bfloat16))

        if cache._num_frozen_tokens > 0 and cache.frozen_keys and cache.frozen_keys[layer_idx] is not None:
            keys.append(cache.frozen_keys[layer_idx].to(torch.bfloat16))
            values.append(cache.frozen_values[layer_idx].to(torch.bfloat16))

        return keys, values

    def _update_seq_ids(self, new_seq_ids, layer_idx: int, skip_append: bool):
        """Update sequence IDs tracking at layer 0."""
        if layer_idx == 0 and not skip_append:
            if self._seq_ids.numel() == 0:
                self._seq_ids = new_seq_ids
            else:
                self._seq_ids = torch.cat([self._seq_ids, new_seq_ids], dim=0)

    def update(self, new_keys, new_values, new_seq_ids, layer_idx, skip_append=False):
        """Update cache with new keys/values, including cartridges in order."""
        self._update_seq_ids(new_seq_ids, layer_idx, skip_append)

        if layer_idx == 0 and not skip_append:
            self._num_tokens += new_keys.shape[2]

        # Build concatenation starting with new keys/values
        keys = [new_keys]
        values = [new_values]

        # Add runtime keys if they exist
        if self._keys[layer_idx] is not None:
            keys = [self._keys[layer_idx]] + keys
            values = [self._values[layer_idx]] + values

        # Store runtime keys
        if not skip_append:
            self._keys[layer_idx] = torch.cat(keys, dim=2)
            self._values[layer_idx] = torch.cat(values, dim=2)

        # Prepend cartridges in REVERSE order (position 0, no rotation)
        cart_kv_count = 0
        for cartridge_id in reversed(list(self.loaded_cartridges.keys())):
            cart_keys, cart_values = self._get_cartridge_keys_values(cartridge_id, layer_idx)
            keys = cart_keys + keys
            values = cart_values + values
            cart_kv_count += len(cart_keys)

        # Insert padding BEFORE query tokens (between carts and queries)
        # to match the seq_ids layout: [cart_ids][padding_ids][query_ids]
        if self._num_padding_tokens > 0 and self._padding_keys[layer_idx] is not None:
            # cart_kv_count is the actual number of KV tensor entries from carts
            # (may be 2x len(loaded_cartridges) when frozen tokens exist)
            keys.insert(cart_kv_count, self._padding_keys[layer_idx])
            values.insert(cart_kv_count, self._padding_values[layer_idx])

        return torch.cat(keys, dim=2), torch.cat(values, dim=2)

    def _calculate_total_cartridge_tokens(self) -> int:
        """Calculate total tokens from all cartridges (excluding padding)."""
        return sum(cache.num_cartridge_tokens() for cache in self.loaded_cartridges.values())

    def num_tokens(self) -> int:
        """Total tokens including all cartridges, per-cart padding, tail padding, and runtime tokens."""
        total = self._calculate_total_cartridge_tokens()
        total += sum(self._per_cart_pad.values()) if hasattr(self, '_per_cart_pad') else 0
        total += self._num_padding_tokens
        total += self._num_tokens
        return total

    def num_cartridge_tokens(self) -> int:
        """Total cartridge tokens (excluding padding)."""
        return self._calculate_total_cartridge_tokens()

    def num_real_cartridge_tokens(self) -> int:
        """Total real (unpadded) cartridge tokens from active cartridges."""
        return sum(cache.num_real_cartridge_tokens() for cache in self.loaded_cartridges.values())

    def seq_ids(self) -> torch.Tensor:
        """Return sequence IDs."""
        return self._seq_ids

    def restore_all_cartridges(self):
        """Restore cartridges hidden by set_active_cartridges."""
        if self._stashed_cartridges:
            for cid, cart in self._stashed_cartridges.items():
                self.loaded_cartridges[cid] = cart
            self._stashed_cartridges = {}
            self._rebuild_seq_ids()

    def clear(self):
        """Clear runtime cache and restore any stashed cartridges."""
        self._keys = [None] * self.config.n_layers
        self._values = [None] * self.config.n_layers
        self._num_tokens = 0
        self.restore_all_cartridges()

    def parameters(self, recurse: bool = True):
        """Return iterator over trainable parameters from all loaded cartridges."""
        for cache in self.loaded_cartridges.values():
            yield from cache.parameters(recurse=recurse)

    def to(self, device):
        """Move cache to device."""
        self.device = device
        self._seq_ids = self._seq_ids.to(device)
        self._init_seq_ids = self._init_seq_ids.to(device)
        for cache in self.loaded_cartridges.values():
            cache.to(device)
        return self
