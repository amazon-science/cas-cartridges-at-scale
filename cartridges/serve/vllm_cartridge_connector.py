# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""CartridgeKVConnector: serve trained cartridges as the KV prefix of vLLM requests.

A request names its cartridge file(s) in the TOP-LEVEL `kv_transfer_params` of the request JSON
(not inside `extra_body`):

    {"model": ..., "messages": [...],
     "kv_transfer_params": {"cartridges": [{"id": "/abs/path/doc_0_step200.pt", "source": "local"}]}}

How it works:
- The scheduler prepends `n_cart` placeholder tokens to the prompt and reports them as externally
  computed, so vLLM allocates KV blocks for them and only runs the model on the real prompt. The
  cartridge thus sits at positions [0, n_cart) and the prompt after it (vLLM's native positions),
  which is what training and the in-process evaluator use.
- The worker copies the cartridge's KV into those blocks before the forward pass. Cartridge tensors
  are kept in a bounded GPU LRU cache, so a cartridge is read from disk once per data-parallel rank.

Constraints:
- `VLLM_USE_V2_MODEL_RUNNER=0`: validated with vLLM's V1 model runner.
- Tensor-parallel size 1; scale out with `--data-parallel-size N` (one engine per GPU, each with its
  own connector instances). Pin a cartridge's requests to one rank with the `X-data-parallel-rank`
  header (scripts/run_evaluation.py does), so each rank reads it from disk once.
- Prefix caching OFF: every cartridge's dummy prefix has the same token ids, so a prefix-cache hit
  would serve another cartridge's KV. The connector refuses to start with prefix caching on.
- `--block-size 16` and the NHD KV-cache layout ([num_blocks, 2, block_size, kv_heads, head_dim]).
- Dense attention models only (Qwen3, Llama): one KV-cache group, every layer full attention.

Cartridge widths are rounded DOWN to a multiple of the block size (training warns when a cartridge
is not a multiple of 16 tokens). Extra config (`kv_connector_extra_config`): `cartridge_cache_gb`
(GPU LRU cache of cartridge tensors, default 8). `CARTRIDGE_DEBUG=1` logs every step to stderr
(the server log).
"""
from __future__ import annotations

import collections
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,  # noqa: F401  (part of the connector interface)
)

from cartridges.utils.cart_io import load_cart as _load_cart

if TYPE_CHECKING:
    from vllm.config import VllmConfig  # noqa: F401
    from vllm.forward_context import ForwardContext  # noqa: F401
    from vllm.v1.core.kv_cache_utils import KVCacheBlocks  # noqa: F401
    from vllm.v1.core.sched.output import SchedulerOutput  # noqa: F401
    from vllm.v1.kv_cache_interface import KVCacheConfig  # noqa: F401
    from vllm.v1.request import Request  # noqa: F401

logger = logging.getLogger(__name__)
_dbg_enabled = os.environ.get("CARTRIDGE_DEBUG", "0") == "1"


def _dbg(msg):
    if _dbg_enabled:
        print(f"[cartridge-connector pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def _warn(msg):
    # vLLM configures only its own logger; print so the warning reaches the server log.
    print(f"[cartridge-connector pid={os.getpid()}] WARNING: {msg}", file=sys.stderr, flush=True)


def align_to_block_size(n, bs):
    return (n // bs) * bs


@dataclass
class CartridgeLoadSpec:
    req_id: str
    cartridge_paths: list[str]
    num_tokens: int
    num_blocks: int
    block_ids: list[int] = field(default_factory=list)


@dataclass
class CartridgeMetadata(KVConnectorMetadata):
    loads: list[CartridgeLoadSpec] = field(default_factory=list)


_LAYER_INDEX_RE = re.compile(r"layers\.(\d+)\.")


def _cartridge_kv(pt: dict):
    """Per-layer (keys, values) of a cartridge dict: frozen tokens first, then trainable ones."""
    tk, tv = pt["trainable_keys"], pt["trainable_values"]
    fk = pt.get("frozen_keys") or pt.get("fixed_keys")
    fv = pt.get("frozen_values") or pt.get("fixed_values")
    has_frozen = fk and len(fk) > 0 and fk[0] is not None
    keys, values = [], []
    for i in range(len(tk)):
        if has_frozen:
            keys.append(torch.cat([fk[i], tk[i]], dim=2))
            values.append(torch.cat([fv[i], tv[i]], dim=2))
        else:
            keys.append(tk[i])
            values.append(tv[i])
    return keys, values


class BoundedGPUCache:
    """Memory-bounded LRU GPU cache for cartridge tensors."""

    def __init__(self, max_bytes: int = 8 * 1024**3):
        self._cache: collections.OrderedDict[str, tuple[list[torch.Tensor], list[torch.Tensor], int]] = (
            collections.OrderedDict()
        )
        self._sizes: dict[str, int] = {}
        self._current_bytes: int = 0
        self._max_bytes: int = max_bytes

    def get(self, path: str):
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        return None

    def put(self, path: str, keys_gpu: list[torch.Tensor], values_gpu: list[torch.Tensor], num_tokens: int):
        entry_bytes = sum(k.nbytes + v.nbytes for k, v in zip(keys_gpu, values_gpu))
        while self._current_bytes + entry_bytes > self._max_bytes and self._cache:
            evicted_path, _ = self._cache.popitem(last=False)
            evicted_size = self._sizes.pop(evicted_path, 0)
            self._current_bytes -= evicted_size
            _dbg(f"GPU cache evicted: {os.path.basename(evicted_path)} ({evicted_size/1e6:.0f}MB)")
        self._cache[path] = (keys_gpu, values_gpu, num_tokens)
        self._sizes[path] = entry_bytes
        self._current_bytes += entry_bytes

    @property
    def used_bytes(self):
        return self._current_bytes

    def __len__(self):
        return len(self._cache)


class CartridgeKVConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        if getattr(vllm_config.cache_config, "enable_prefix_caching", False):
            raise ValueError(
                "CartridgeKVConnector requires prefix caching OFF (--no-enable-prefix-caching): every "
                "cartridge's placeholder prefix has the same token ids, so a prefix-cache hit would "
                "serve another cartridge's KV."
            )
        groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
        if len(groups) > 1:
            raise ValueError(
                f"CartridgeKVConnector supports dense attention models only (one KV-cache group); "
                f"this model has {len(groups)} groups."
            )
        self._block_size = vllm_config.cache_config.block_size
        self._kv_caches_registered = {}
        self._request_specs: dict[str, CartridgeLoadSpec] = {}

        # GPU LRU cache of cartridge tensors (read from disk once per server)
        budget_gb = self._kv_transfer_config.get_from_extra_config("cartridge_cache_gb", 8.0)
        self._gpu_cache = BoundedGPUCache(max_bytes=int(budget_gb * 1024**3))

        # Scheduler-side CPU cache for token counting
        self._cpu_cache: dict[str, int] = {}
        self._device = None
        # Always logged: shows in the server log which connector file is serving.
        print(f"[cartridge-connector pid={os.getpid()}] {role} loaded from {__file__}", file=sys.stderr, flush=True)
        _dbg(f"__init__: role={role}, block_size={self._block_size}, cache_budget={budget_gb}GB")

    def _get_cartridge_paths(self, request):
        params = request.kv_transfer_params
        if not params:
            return []
        cartridges = params.get("cartridges", [])
        return [c["id"] if isinstance(c, dict) else c for c in cartridges]

    def _get_num_tokens_for_path(self, path):
        if path in self._cpu_cache:
            return self._cpu_cache[path]
        if not os.path.exists(path):
            _warn(f"cartridge not found, request served WITHOUT it: {path}")
            return 0
        for attempt in range(3):
            try:
                pt = _load_cart(path)
                break
            except Exception as e:  # noqa: BLE001 - a bad file must not kill the scheduler
                if attempt < 2 and isinstance(e, RuntimeError):
                    time.sleep(1)
                    continue
                _warn(f"could not load {path} ({type(e).__name__}: {e}); request served WITHOUT it")
                return 0
        try:
            tk = pt["trainable_keys"]
            fk = pt.get("frozen_keys") or pt.get("fixed_keys")
            has_frozen = fk and len(fk) > 0 and fk[0] is not None
            raw = tk[0].shape[2] + (fk[0].shape[2] if has_frozen else 0)
        except Exception as e:  # noqa: BLE001 - not a cartridge file / unexpected contents
            _warn(f"{path} is not a readable cartridge ({type(e).__name__}: {e}); "
                  f"request served WITHOUT it")
            return 0
        aligned = align_to_block_size(raw, self._block_size)
        if aligned != raw:
            _warn(f"{os.path.basename(path)} has {raw} tokens; serving the first {aligned} "
                  f"(a multiple of the block size {self._block_size})")
        self._cpu_cache[path] = aligned
        return aligned

    # ─── Scheduler-side ───────────────────────────────────────────

    def on_new_request(self, request):
        paths = self._get_cartridge_paths(request)
        if not paths:
            return
        num_tokens = sum(self._get_num_tokens_for_path(p) for p in paths)
        if num_tokens == 0:
            return
        num_blocks = num_tokens // self._block_size

        # Always prepend dummy tokens (correctness requirement)
        dummy = [0] * num_tokens
        if request.prompt_token_ids is not None:
            request.prompt_token_ids = dummy + request.prompt_token_ids
        request._all_token_ids = dummy + request._all_token_ids
        request.num_prompt_tokens += num_tokens

        self._request_specs[request.request_id] = CartridgeLoadSpec(
            req_id=request.request_id, cartridge_paths=paths,
            num_tokens=num_tokens, num_blocks=num_blocks,
        )
        _dbg(f"on_new_request: {request.request_id} ({num_tokens} cartridge tokens)")

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if num_computed_tokens > 0:
            return 0, False
        spec = self._request_specs.get(request.request_id)
        if not spec:
            return 0, False
        # Report the cartridge tokens as externally computed so vLLM allocates blocks for them.
        return spec.num_tokens, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens == 0:
            return
        spec = self._request_specs.get(request.request_id)
        if not spec:
            return
        allocated_ids = list(blocks.get_block_ids()[0][:spec.num_blocks])
        spec.block_ids = allocated_ids

    def build_connector_meta(self, scheduler_output):
        meta = CartridgeMetadata()
        for new_req in scheduler_output.scheduled_new_reqs:
            spec = self._request_specs.get(new_req.req_id)
            if spec and spec.block_ids:
                meta.loads.append(spec)
                # DON'T pop from _request_specs yet — need it for request_finished
        return meta

    def request_finished(self, request, block_ids):
        self._request_specs.pop(request.request_id, None)
        return False, None

    # ─── Worker-side ──────────────────────────────────────────────

    def register_kv_caches(self, kv_caches):
        # Order the layers by their index in the module name so cartridge layer i lands in model
        # layer i whatever order the runner registered them in (a stable no-op when already ordered).
        def _layer_index(item):
            m = _LAYER_INDEX_RE.search(item[0])
            return int(m.group(1)) if m else -1

        items = sorted(kv_caches.items(), key=_layer_index)
        self._kv_caches_registered = dict(items)
        if kv_caches:
            first = items[0][1]
            self._device = first.device
            if not (isinstance(first, torch.Tensor) and first.dim() == 5 and first.shape[1] == 2
                    and first.shape[2] == self._block_size):
                raise ValueError(
                    f"Unexpected KV-cache tensor shape {tuple(getattr(first, 'shape', ()))}: the "
                    f"connector expects the NHD layout [num_blocks, 2, block_size={self._block_size}, "
                    f"kv_heads, head_dim] (set VLLM_KV_CACHE_LAYOUT=NHD)."
                )
            _dbg(f"register_kv_caches: {len(kv_caches)} layers, shape={tuple(first.shape)}, "
                 f"device={self._device}")

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._connector_metadata
        if not metadata or not isinstance(metadata, CartridgeMetadata) or not metadata.loads:
            return

        loads = metadata.loads

        # Phase 1: Find cartridges not in GPU cache. `resident` holds a strong reference to every
        # tensor this step needs: the LRU cache is memory-bounded, so a step that loads more
        # cartridges than it holds would otherwise evict one before Phase 4 copies it in, and the
        # request would silently decode over whatever KV its blocks happened to contain.
        resident: dict[str, tuple[list[torch.Tensor], list[torch.Tensor], int]] = {}
        paths_to_load = []
        for spec in loads:
            for path in spec.cartridge_paths:
                if path in resident or path in paths_to_load:
                    continue
                cached = self._gpu_cache.get(path)
                if cached is None:
                    paths_to_load.append(path)
                else:
                    resident[path] = cached

        # Phase 2: Parallel disk reads
        if paths_to_load:
            _dbg(f"Loading {len(paths_to_load)} cartridges from disk...")

            def _read(path):
                if not os.path.exists(path):
                    _warn(f"cartridge not found, request served WITHOUT it: {path}")
                    return None
                for attempt in range(3):
                    try:
                        pt = _load_cart(path)
                        break
                    except Exception as e:  # noqa: BLE001 - a bad file must not kill the engine
                        if attempt < 2 and isinstance(e, RuntimeError):
                            time.sleep(2)
                            continue
                        _warn(f"could not load {path} ({type(e).__name__}: {e}); request served WITHOUT it")
                        return None
                try:
                    keys, values = _cartridge_kv(pt)
                except Exception as e:  # noqa: BLE001 - not a cartridge file / unexpected contents
                    _warn(f"{path} is not a readable cartridge ({type(e).__name__}: {e}); "
                          f"request served WITHOUT it")
                    return None
                return path, keys, values, align_to_block_size(keys[0].shape[2], self._block_size)

            with ThreadPoolExecutor(max_workers=min(16, len(paths_to_load))) as pool:
                results = [r for r in pool.map(_read, paths_to_load) if r is not None]

            # Phase 3: Move to GPU + bounded cache
            for path, keys, values, num_tokens in results:
                keys_gpu = [k.to(device=self._device, non_blocking=True) for k in keys]
                values_gpu = [v.to(device=self._device, non_blocking=True) for v in values]
                torch.cuda.synchronize(self._device)
                entry = (keys_gpu, values_gpu, num_tokens)
                resident[path] = entry
                self._gpu_cache.put(path, *entry)

            _dbg(f"GPU cache: {len(self._gpu_cache)} entries, "
                 f"{self._gpu_cache.used_bytes/1e9:.2f}GB/{self._gpu_cache._max_bytes/1e9:.1f}GB")

        # Phase 4: copy each request's cartridge KV into its blocks
        for spec in loads:
            self._inject_request(spec, resident)

    def _inject_request(self, spec, resident):
        """Copy this request's cartridge KV into its blocks. `resident` maps path -> the tensors
        held for this step (see start_load_kv)."""
        kv_caches = self._kv_caches_registered
        device = self._device
        dtype = next(iter(kv_caches.values())).dtype
        num_tokens = spec.num_tokens

        all_keys_gpu, all_values_gpu, widths = [], [], []
        for path in spec.cartridge_paths:
            cached = resident.get(path)
            if cached is None:
                _warn(f"{os.path.basename(path)} could not be loaded; request {spec.req_id} is "
                      f"served WITHOUT its cartridge")
                return
            keys, values, width = cached
            all_keys_gpu.append(keys)
            all_values_gpu.append(values)
            widths.append(width)

        n_cart_layers = len(all_keys_gpu[0])
        if n_cart_layers != len(kv_caches):
            # Raising here would kill the engine for every in-flight request on this server.
            _warn(f"{os.path.basename(spec.cartridge_paths[0])} has {n_cart_layers} layers but the "
                  f"model has {len(kv_caches)} (trained for a different model); request "
                  f"{spec.req_id} is served WITHOUT its cartridge")
            return

        block_ids_t = torch.tensor(spec.block_ids, dtype=torch.long, device=device)
        offsets = torch.arange(self._block_size, dtype=torch.long, device=device)
        slot_mapping = (
            offsets.reshape(1, self._block_size) + block_ids_t.reshape(-1, 1) * self._block_size
        ).flatten()[:num_tokens]

        for layer_idx, kv_cache in enumerate(kv_caches.values()):
            if len(all_keys_gpu) == 1:
                k = all_keys_gpu[0][layer_idx][:, :, :num_tokens, :].squeeze(0).permute(1, 0, 2)
                v = all_values_gpu[0][layer_idx][:, :, :num_tokens, :].squeeze(0).permute(1, 0, 2)
            else:
                # Each cartridge is cut to ITS OWN block-aligned width before they are joined:
                # num_tokens is the sum of those widths, so slicing the joined tensor instead would
                # drop the tail of the last cartridge(s) and shift their positions.
                layer_keys = torch.cat(
                    [ks[layer_idx][:, :, :w, :] for ks, w in zip(all_keys_gpu, widths)], dim=2)
                layer_values = torch.cat(
                    [vs[layer_idx][:, :, :w, :] for vs, w in zip(all_values_gpu, widths)], dim=2)
                k = layer_keys[:, :, :num_tokens, :].squeeze(0).permute(1, 0, 2)
                v = layer_values[:, :, :num_tokens, :].squeeze(0).permute(1, 0, 2)
            if k.dtype != dtype:
                k = k.to(dtype)
                v = v.to(dtype)
            bs = kv_cache.shape[2]
            bi = slot_mapping // bs
            off = slot_mapping % bs
            kv_cache[bi, 0, off, :, :] = k
            kv_cache[bi, 1, off, :, :] = v
        _dbg(f"Injected {num_tokens} tokens into {len(spec.block_ids)} blocks for {spec.req_id}")

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass
