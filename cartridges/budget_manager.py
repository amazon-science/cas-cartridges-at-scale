# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""GPU memory budget manager for cartridge training.

Manages which cartridges reside on GPU vs CPU under a fixed budget of N cartridges.
Cartridges beyond the budget are stored in pinned CPU memory and swapped in/out
as needed based on batch relevance.
"""

from __future__ import annotations

import contextlib
import gc
import math
import random
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

import torch
import torch.nn.utils

import ctypes

from cartridges.cache import TrainableCache
from cartridges.dynamic_cache import DynamicCartridgeCache
from cartridges.utils import get_logger

logger = get_logger(__name__)


def _reclaim_memory() -> None:
    """Reclaim freed Python objects and return pages to the OS.

    Calls ``gc.collect()`` to free unreachable Python objects, then
    ``malloc_trim`` via ctypes to return freed glibc arena pages to the
    OS — preventing apparent CPU memory leaks from repeated bulk tensor
    allocations.
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # malloc_trim unavailable (non-glibc or non-Linux)


@dataclass
class CpuCartridgeState:
    """Holds a cartridge's state in pinned CPU memory.

    Attributes:
        cartridge: The TrainableCache module with parameters on CPU (pinned memory).
        has_grad: Whether this cartridge has accumulated gradients.
    """

    cartridge: TrainableCache
    has_grad: bool = False


class BudgetManager:
    """Manages which cartridges reside on GPU vs CPU under a fixed budget.

    At most ``budget`` cartridges live on GPU at any time.  The rest are kept
    in pinned CPU memory and swapped in/out as needed.  When ``budget`` equals
    the total number of cartridges, everything stays on GPU with zero swaps —
    functionally identical to the pre-budget behaviour.

    Attributes:
        budget: Maximum number of cartridges on GPU (N).
        device: The GPU device for this rank.
    """

    def __init__(
        self,
        budget: int,
        cache: DynamicCartridgeCache,
        device: torch.device | int | str,
        optimizer: torch.optim.Optimizer | None = None,
        empty_cache_interval: int = 20,
        budget_cart_tokens: int | None = None,
        fp32_optimizer: bool = False,
        offload_optimizer_state: bool = False,
        offload_dir: str = "/tmp",
        run_id: str | None = None,
        per_cartridge_warmup_steps: int = 0,
        prioritize_least_trained: bool = False,
    ) -> None:
        """Initialise the budget manager.

        Moves cartridges beyond the budget to CPU with pinned memory.

        Args:
            budget: Maximum number of cartridges allowed on GPU simultaneously.
                Must be >= 1.
            cache: The DynamicCartridgeCache that owns the cartridges.
            device: GPU device (e.g. ``torch.device("cuda:0")`` or ``0``).
            optimizer: The optimizer that holds Adam state for cartridge params.
                Must be set (via ``set_optimizer``) before any swap operations
                that follow an optimizer step, otherwise Adam state will be
                stranded on the wrong device.
            empty_cache_interval: Call ``torch.cuda.empty_cache()`` every N
                pool rotations to prevent the CUDA allocator's high-water mark
                from growing.  0 disables.  Default 20.
            budget_cart_tokens: Fixed token budget for the KV cache.  When set,
                the cache is always padded to exactly this many tokens so that
                FlexAttention sees a constant tensor shape and never recompiles.
                Cartridges that would exceed this budget are dropped (from the
                end of the pool).  ``None`` (default) disables token budgeting.
            per_cartridge_warmup_steps: Number of optimizer steps over which a
                freshly-trained cartridge ramps its effective LR from 0 to the
                global LR.  0 (default) disables per-cartridge warmup.
            prioritize_least_trained: When True, ``rotate_pool`` preferentially
                swaps in cartridges that have received the fewest optimizer
                steps, ensuring uniform coverage across all cartridges.

        Raises:
            ValueError: If ``budget`` < 1.
        """
        if budget < 1:
            raise ValueError(f"cartridge_budget must be >= 1, got {budget}")

        self.budget = budget
        self.cache = cache
        self._optimizer: torch.optim.Optimizer | None = optimizer
        self._budget_cart_tokens: int | None = budget_cart_tokens
        self._fp32_optimizer: bool = fp32_optimizer
        self._per_cartridge_warmup_steps: int = per_cartridge_warmup_steps
        self._prioritize_least_trained: bool = prioritize_least_trained

        # Directory for offloading Adam optimizer state to disk.
        # When enabled, CPU-resident cartridges' Adam state is saved to disk
        # on swap-out and loaded on swap-in, keeping CPU memory bounded to
        # just the cartridge parameters.
        import hashlib
        import os
        self._adam_state_dir: str | None = None
        if offload_optimizer_state:
            rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
            # `run_id` keeps concurrent runs apart: the cartridge ids alone are identical across,
            # say, an LR sweep over one corpus, so those runs would share this directory -- each
            # one's rmtree below would wipe the others' state and they would overwrite the same
            # per-cartridge files.
            cache_id = hashlib.md5(
                "|".join([run_id or ""] + sorted(cache.loaded_cartridges.keys())).encode()
            ).hexdigest()[:8]
            # One private directory per rank. Ranks hold identical Adam state, but sharing one
            # directory needs cross-process synchronisation: a reader can see a half-written file,
            # or find it already deleted by the writer and silently restart that cartridge's Adam
            # state from zero, which makes the ranks' copies of a cartridge drift apart.
            self._adam_state_dir = f"{offload_dir}/adam_state_cache/{cache_id}/rank{rank}"
            shutil.rmtree(self._adam_state_dir, ignore_errors=True)  # stale files from an earlier attempt
            os.makedirs(self._adam_state_dir, exist_ok=True)

        # Set the token budget on the cache so it pads to a fixed size.
        if budget_cart_tokens is not None:
            cache.set_token_budget(budget_cart_tokens)

        if isinstance(device, int):
            self.device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        # Dedicated CUDA stream for CPU↔GPU transfers so they can overlap
        # with compute on the default stream.
        self._transfer_stream: torch.cuda.Stream | None = None
        if self.device.type == "cuda":
            self._transfer_stream = torch.cuda.Stream(device=self.device)

        # How often (in pool rotations) to call empty_cache().
        # 0 = never.  Higher values reduce the frequency of the expensive
        # allocator flush.  Tunable via the constructor.
        self._empty_cache_interval: int = empty_cache_interval
        self._rotation_count: int = 0

        # Detect system cartridge (always counted within the budget).
        self.system_cid: str | None = (
            "system" if "system" in cache.loaded_cartridges else None
        )

        # Internal stores — keyed by cartridge id.
        self._gpu_pool: dict[str, TrainableCache] = {}
        self._cpu_store: dict[str, CpuCartridgeState] = {}

        # Persistent gradient sync buffer — allocated once via
        # init_sync_buffer(), reused every step to avoid CUDA
        # memory fragmentation from varying-size allocations.
        self._sync_buf: torch.Tensor | None = None

        # Populate gpu_pool from whatever is currently loaded.
        all_cids = list(cache.loaded_cartridges.keys())

        # Ensure system cartridge is first so it always lands in the GPU pool.
        if self.system_cid and self.system_cid in all_cids:
            all_cids.remove(self.system_cid)
            all_cids.insert(0, self.system_cid)

        gpu_cids = all_cids[: self.budget]
        cpu_cids = all_cids[self.budget :]

        for cid in gpu_cids:
            cartridge = cache.loaded_cartridges[cid]
            self._move_to_gpu(cartridge)
            self._gpu_pool[cid] = cartridge

        # Move overflow cartridges to CPU with pinned memory.
        for cid in cpu_cids:
            cartridge = cache.loaded_cartridges[cid]
            self._move_to_cpu(cartridge)
            self._cpu_store[cid] = CpuCartridgeState(cartridge=cartridge)

        # Synchronize after all non-blocking transfers.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        # Sync cache.loaded_cartridges to match the GPU pool.
        self._sync_cache_loaded()

        # With `budget` covering every cartridge the CPU store is empty, so rotation (GPU <-> CPU) never
        # runs and the cartridges that `budget_cart_tokens` hides would never be trained. Move them to the
        # CPU store, so rotation brings them in like any other overflow cartridge.
        hidden = [cid for cid in self._gpu_pool if cid not in self.cache.loaded_cartridges]
        if hidden and not self._cpu_store:
            logger.warning(f"Moving {len(hidden)} cartridges that do not fit budget_cart_tokens to the CPU store")
            for cid in hidden:
                self._move_to_cpu(self._gpu_pool[cid])
                self._cpu_store[cid] = CpuCartridgeState(cartridge=self._gpu_pool.pop(cid))

        # Per-cartridge optimizer step counter for warmup and prioritized rotation.
        self._cartridge_step_counts: dict[str, int] = {
            cid: 0 for cid in list(self._gpu_pool.keys()) + list(self._cpu_store.keys())
        }

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def gpu_pool(self) -> dict[str, TrainableCache]:
        """Cartridges currently on GPU."""
        return self._gpu_pool

    @property
    def cpu_store(self) -> dict[str, CpuCartridgeState]:
        """Cartridges currently on CPU."""
        return self._cpu_store

    @property
    def num_gpu_cartridges(self) -> int:
        """Number of cartridges currently on GPU."""
        return len(self._gpu_pool)

    @property
    def num_cpu_cartridges(self) -> int:
        """Number of cartridges currently on CPU."""
        return len(self._cpu_store)

    @property
    def num_disk_cartridges(self) -> int:
        """Number of cartridges with Adam state offloaded to disk."""
        if self._adam_state_dir is None:
            return 0
        import os
        return len([f for f in os.listdir(self._adam_state_dir) if f.endswith('.pt')])

    # ------------------------------------------------------------------
    # Optimizer binding
    # ------------------------------------------------------------------

    def set_optimizer(self, optimizer: torch.optim.Optimizer) -> None:
        """Bind the optimizer so swap operations can move Adam state.

        Must be called after the optimizer is created and before any
        ``rotate_pool`` calls that follow an optimizer step.
        """
        self._optimizer = optimizer

    # ------------------------------------------------------------------
    # Adam state disk offloading
    # ------------------------------------------------------------------

    def _offload_adam_state(self, cartridge: TrainableCache, cid: str) -> None:
        """Save Adam state for a cartridge to disk and remove from optimizer.
        
        Only the writer rank (local_rank 0) saves to disk. All ranks
        remove state from their optimizer to free memory.
        """
        if self._adam_state_dir is None or self._optimizer is None:
            return
        state_to_save = {}
        for i, p in enumerate(cartridge.parameters()):
            if p in self._optimizer.state:
                state_to_save[i] = {
                    k: v.cpu() if isinstance(v, torch.Tensor) else v
                    for k, v in self._optimizer.state[p].items()
                }
                # Remove from optimizer to free memory
                del self._optimizer.state[p]
        if state_to_save:
            path = f"{self._adam_state_dir}/{cid}.pt"
            tmp_path = f"{path}.tmp"
            torch.save(state_to_save, tmp_path)
            os.replace(tmp_path, path)  # atomic: a reader never sees a partial file

    def _load_adam_state(self, cartridge: TrainableCache, cid: str) -> None:
        """Load Adam state for a cartridge from disk into the optimizer."""
        if self._adam_state_dir is None or self._optimizer is None:
            return
        path = f"{self._adam_state_dir}/{cid}.pt"
        import os
        if not os.path.exists(path):
            return  # No saved state (cartridge hasn't been stepped yet)
        state_data = torch.load(path, map_location="cpu", weights_only=True)
        for i, p in enumerate(cartridge.parameters()):
            if i in state_data:
                # Move state tensors to the param's device, and match its dtype: a state saved while
                # the cartridge was CPU-resident (bf16 params, e.g. right after a resume) must become
                # fp32 again once the params are fp32, or the fused Adam step rejects the mix.
                self._optimizer.state[p] = {
                    k: (v.to(device=p.data.device, dtype=p.data.dtype)
                        if isinstance(v, torch.Tensor) and v.is_floating_point() and k != "step"
                        else v.to(p.data.device) if isinstance(v, torch.Tensor) else v)
                    for k, v in state_data[i].items()
                }
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

    # ------------------------------------------------------------------
    # Gradient sync buffer
    # ------------------------------------------------------------------

    @property
    def sync_buf(self) -> torch.Tensor:
        """Return the pre-allocated gradient sync buffer.

        Raises:
            RuntimeError: If ``init_sync_buffer`` has not been called.
        """
        if self._sync_buf is None:
            raise RuntimeError(
                "Gradient sync buffer not initialized. "
                "Call budget_manager.init_sync_buffer() before training."
            )
        return self._sync_buf

    def init_sync_buffer(
        self,
        dtype: torch.dtype = torch.bfloat16,
        percentile: float = 0.9,
    ) -> None:
        """Pre-allocate the persistent GPU buffer for gradient synchronization.

        Must be called once before training starts.  The buffer is sized
        based on the cartridge size distribution and ``percentile``:

        - **percentile=1.0**: worst case — sum of the ``budget`` largest
          cartridges' trainable param counts.  Guarantees single-pass sync.
        - **percentile<1.0**: uses ``numpy.percentile`` on per-cartridge
          param counts, then multiplies by ``budget``.  Saves memory when
          sizes have high variance (e.g. 75% are 100 tokens, 25% are 10K).
          Steps that exceed the buffer fall back to chunked all_reduce.
        """
        all_cartridges: dict[str, TrainableCache] = {}
        for cid, cart in self._gpu_pool.items():
            all_cartridges[cid] = cart
        for cid, state in self._cpu_store.items():
            all_cartridges[cid] = state.cartridge

        per_cart_numel = [
            sum(p.numel() for p in cart.parameters() if p.requires_grad)
            for cart in all_cartridges.values()
        ]

        if percentile >= 1.0:
            per_cart_numel.sort(reverse=True)
            buf_numel = sum(per_cart_numel[:self.budget]) + 1
        else:
            pct_numel = int(np.percentile(per_cart_numel, percentile * 100))
            buf_numel = pct_numel * self.budget + 1

        buf_numel = max(buf_numel, 2)
        self._sync_buf = torch.zeros(buf_numel, dtype=dtype, device=self.device)

        per_cart_numel.sort(reverse=True)
        worst_case = sum(per_cart_numel[:self.budget]) + 1
        savings_pct = (1 - buf_numel / worst_case) * 100 if worst_case > 0 else 0
        logger.info(
            f"[Gradient sync] Allocated persistent buffer: {buf_numel * 2 / 1024**3:.2f} GiB "
            f"({buf_numel:,} elements, budget={self.budget}, "
            f"total_carts={len(all_cartridges)}, "
            f"percentile={percentile:.0%}, "
            f"worst_case={worst_case * 2 / 1024**3:.2f} GiB, "
            f"savings={savings_pct:.0f}%)"
        )

    # ------------------------------------------------------------------
    # Pool rotation
    # ------------------------------------------------------------------

    def _gpu_pool_tokens(self) -> int:
        """Total tokens across all cartridges in the GPU pool."""
        return sum(c.num_cartridge_tokens() for c in self._gpu_pool.values())

    def rotate_pool(
        self,
        rng: random.Random | None = None,
        swap_fraction: float = 1.0,
    ) -> tuple[list[str], list[str]]:
        """Replace a fraction of the GPU pool with fresh cartridges.

        When ``swap_fraction=1.0`` (default), the entire pool is replaced.
        When ``swap_fraction=0.25``, only 25% of the budget is swapped out
        and replaced with new cartridges sampled uniformly from the CPU store.

        When ``budget_cart_tokens`` is set, replacements are sampled greedily
        from the CPU store until the token budget is full (up to ``budget``
        cartridges).  This means the GPU pool size may vary per rotation.

        Args:
            rng: Optional ``random.Random`` for reproducible sampling.
            swap_fraction: Fraction of the budget to swap (0.0–1.0).

        Returns:
            ``(swapped_in_cids, swapped_out_cids)`` for logging.
        """
        if rng is None:
            rng = random.Random()

        num_to_swap = max(1, int(self.budget * swap_fraction))

        # Pick which GPU cartridges to evict (random subset).
        current_gpu_cids = list(self._gpu_pool.keys())
        # Never evict the system cartridge.
        evictable = [cid for cid in current_gpu_cids if cid != self.system_cid]
        num_to_swap = min(num_to_swap, len(evictable))

        if num_to_swap == 0 or not self._cpu_store:
            return [], []

        to_evict = rng.sample(evictable, num_to_swap)

        # Break autograd references to GPU cartridge params before swapping.
        # The forward pass's torch.cat in cache.update() creates autograd
        # nodes that hold references to the cartridge param tensors.  After
        # backward() these should be freed, but PyTorch's autograd engine
        # may keep them alive until the next forward pass.  Cloning the
        # params about to be evicted ensures the old tensors can be freed
        # when _bulk_move_to_cpu replaces param.data.
        for cid in to_evict:
            cart = self._gpu_pool[cid]
            for p in cart.parameters():
                p.data = p.data.clone()
                p.grad = None

        # Bookkeeping: evict first so we know the remaining token count.
        for cid in to_evict:
            self.swap_out(cid)

        # Pick replacements: greedily fill until token budget or cart budget.
        # Exclude just-evicted carts so they aren't immediately re-loaded.
        evicted_set = set(to_evict)
        available_cpu = [cid for cid in self._cpu_store.keys() if cid not in evicted_set]

        if self._prioritize_least_trained:
            # Sort by step count (ascending) so least-trained cartridges are loaded first.
            # Break ties randomly to avoid deterministic patterns.
            available_cpu.sort(key=lambda cid: (self._cartridge_step_counts.get(cid, 0), rng.random()))
        else:
            rng.shuffle(available_cpu)

        to_load: list[str] = []
        if self._budget_cart_tokens is not None:
            current_tokens = self._gpu_pool_tokens()
            for cid in available_cpu:
                if len(self._gpu_pool) + len(to_load) >= self.budget:
                    break
                cart_tokens = self._cpu_store[cid].cartridge.num_cartridge_tokens()
                if current_tokens + cart_tokens <= self._budget_cart_tokens:
                    to_load.append(cid)
                    current_tokens += cart_tokens
        else:
            num_to_load = min(num_to_swap, len(available_cpu))
            to_load = available_cpu[:num_to_load]

        for cid in to_load:
            self.swap_in(cid)

        swapped_out = to_evict
        swapped_in = to_load

        if not swapped_in and not swapped_out:
            return swapped_in, swapped_out

        # Bulk data transfers.
        stream = self._transfer_stream
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(self.device))

        ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        with ctx:
            if swapped_out:
                evicted_cartridges = [self._cpu_store[cid].cartridge for cid in swapped_out]
                # Convert fp32→bf16 before moving to CPU to save memory
                if self._fp32_optimizer:
                    for cart in evicted_cartridges:
                        for p in cart.parameters():
                            p.data = p.data.to(torch.bfloat16)
                self._bulk_move_to_cpu(evicted_cartridges)
                # When offloading is enabled, save Adam state to disk and
                # remove from optimizer (no need for _bulk_move_optimizer_state
                # which would keep a CPU copy in RAM).
                if self._adam_state_dir is not None:
                    for cid in swapped_out:
                        self._offload_adam_state(self._cpu_store[cid].cartridge, cid)
                elif self._optimizer is not None:
                    self._bulk_move_optimizer_state(evicted_cartridges, "cpu")

            # Periodically release freed GPU memory to prevent the allocator's
            # high-water mark from creeping up.
            # NOTE: empty_cache must run AFTER all async transfers complete
            # to avoid freeing GPU memory that a non_blocking DMA is still reading.
            if swapped_out and self.device.type == "cuda" and self._empty_cache_interval > 0:
                self._rotation_count += 1

            if swapped_in:
                loaded_cartridges = [self._gpu_pool[cid] for cid in swapped_in]
                self._bulk_move_to_gpu(loaded_cartridges)
                # Convert bf16→fp32 after moving to GPU for optimizer stability
                if self._fp32_optimizer:
                    for cart in loaded_cartridges:
                        for p in cart.parameters():
                            p.data = p.data.float()
                # When offloading is enabled, load Adam state from disk
                # directly to GPU (no _bulk_move_optimizer_state needed).
                if self._adam_state_dir is not None:
                    for cid in swapped_in:
                        self._load_adam_state(self._gpu_pool[cid], cid)
                elif self._optimizer is not None:
                    self._bulk_move_optimizer_state(loaded_cartridges, self.device)

        if stream is not None:
            event = stream.record_event()
            torch.cuda.current_stream(self.device).wait_event(event)
        elif self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        # Reclaim memory after synchronization so all async transfers are done.
        if swapped_in or swapped_out:
            _reclaim_memory()
        if self.device.type == "cuda" and self._empty_cache_interval > 0:
            if self._rotation_count % self._empty_cache_interval == 0 and self._rotation_count > 0:
                # Full device sync before empty_cache to ensure all async
                # operations (including non_blocking clones from bulk transfers
                # and any pending autograd graph teardown) have completed.
                # Without this, empty_cache can reclaim memory still referenced
                # by in-flight operations, causing illegal memory access errors.
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()

        self._sync_cache_loaded()
        return swapped_in, swapped_out

    # ------------------------------------------------------------------
    # Swap operations
    # ------------------------------------------------------------------

    def swap_out(self, cid: str) -> None:
        """Move a cartridge from GPU pool to CPU store (bookkeeping only).

        The actual data transfer is deferred to ``rotate_pool`` which
        performs bulk transfers for all evicted cartridges at once.
        """
        if cid not in self._gpu_pool:
            raise KeyError(f"Cartridge '{cid}' is not in the GPU pool")

        cartridge = self._gpu_pool.pop(cid)
        # Bookkeeping only — actual transfer happens in rotate_pool's bulk path.
        has_grad = any(p.grad is not None for p in cartridge.parameters())
        self._cpu_store[cid] = CpuCartridgeState(
            cartridge=cartridge, has_grad=has_grad
        )

        # Remove from the cache's module dict.
        if cid in self.cache.loaded_cartridges:
            del self.cache.loaded_cartridges[cid]

    def swap_in(self, cid: str) -> None:
        """Move a cartridge from CPU store to GPU pool (bookkeeping only).

        The actual data transfer is deferred to ``rotate_pool`` which
        performs bulk transfers for all incoming cartridges at once.
        """
        if cid not in self._cpu_store:
            raise KeyError(f"Cartridge '{cid}' is not in the CPU store")

        state = self._cpu_store.pop(cid)
        cartridge = state.cartridge
        # Bookkeeping only — actual transfer happens in rotate_pool's bulk path.
        self._gpu_pool[cid] = cartridge
        self.cache.loaded_cartridges[cid] = cartridge

    # ------------------------------------------------------------------
    # Parameter access
    # ------------------------------------------------------------------

    def get_all_parameters(self) -> list[torch.nn.Parameter]:
        """Return all cartridge parameters (GPU + CPU) for optimizer registration."""
        params: list[torch.nn.Parameter] = []
        for cartridge in self._gpu_pool.values():
            params.extend(cartridge.parameters())
        for state in self._cpu_store.values():
            params.extend(state.cartridge.parameters())
        return params

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _move_to_cpu(cartridge: TrainableCache) -> bool:
        """Move all parameters (and their grads) to CPU memory.

        Uses synchronous transfers — async GPU→CPU DMA requires pinned
        destination memory, which we don't allocate here.

        Returns True if any parameter had a gradient.
        """
        has_grad = False
        for param in cartridge.parameters():
            cpu_data = param.data.to("cpu")
            param.data = cpu_data
            if param.grad is not None:
                cpu_grad = param.grad.to("cpu")
                param.grad = cpu_grad
                has_grad = True
        return has_grad

    def _move_to_gpu(self, cartridge: TrainableCache) -> None:
        """Move all parameters (and their grads) to the GPU device."""
        for param in cartridge.parameters():
            param.data = param.data.to(self.device, non_blocking=True)
            if param.grad is not None:
                param.grad = param.grad.to(self.device, non_blocking=True)

    def _bulk_move_to_gpu(self, cartridges: list[TrainableCache]) -> None:
        """Move params (and grads) for multiple cartridges to GPU in bulk.

        Concatenates all parameter data into a single flat pinned buffer,
        transfers it in one ``torch.Tensor.to()`` call, then scatters the
        result back into individual parameter tensors.  This replaces
        hundreds of small transfers with one large one, maximising PCIe
        bandwidth and minimising Python/CUDA-launch overhead.
        """
        if not cartridges:
            return

        # Collect all tensors to transfer and their metadata.
        data_tensors: list[torch.Tensor] = []
        grad_tensors: list[torch.Tensor] = []
        data_params: list[torch.nn.Parameter] = []
        grad_params: list[torch.nn.Parameter] = []

        for cartridge in cartridges:
            for param in cartridge.parameters():
                data_tensors.append(param.data.view(-1))
                data_params.append(param)
                if param.grad is not None:
                    grad_tensors.append(param.grad.view(-1))
                    grad_params.append(param)

        # Bulk transfer data.
        if data_tensors:
            flat_data = torch.cat(data_tensors)
            del data_tensors
            flat_data_gpu = flat_data.to(self.device, non_blocking=True)
            del flat_data
            offset = 0
            for param in data_params:
                numel = param.data.numel()
                param.data = flat_data_gpu[offset:offset + numel].view_as(param.data).clone()
                offset += numel
            del flat_data_gpu

        # Bulk transfer grads.
        if grad_tensors:
            flat_grad = torch.cat(grad_tensors)
            del grad_tensors
            flat_grad_gpu = flat_grad.to(self.device, non_blocking=True)
            del flat_grad
            offset = 0
            for param in grad_params:
                numel = param.grad.numel()
                param.grad = flat_grad_gpu[offset:offset + numel].view_as(param.grad).clone()
                offset += numel
            del flat_grad_gpu

    def _bulk_move_to_cpu(self, cartridges: list[TrainableCache]) -> None:
        """Move params (and grads) for multiple cartridges to CPU in bulk.

        Concatenates GPU tensors, transfers to CPU in one call, then
        clones each param slice so the flat buffer can be freed.

        Note: we use synchronous ``.to("cpu")`` (no ``non_blocking``).
        Async GPU→CPU DMA requires pinned destination memory; since we
        allocate regular pageable tensors here, CUDA would synchronize
        internally anyway.  Being explicit avoids misleading readers.
        """
        if not cartridges:
            return

        data_tensors: list[torch.Tensor] = []
        grad_tensors: list[torch.Tensor] = []
        data_params: list[torch.nn.Parameter] = []
        grad_params: list[torch.nn.Parameter] = []

        for cartridge in cartridges:
            for param in cartridge.parameters():
                data_tensors.append(param.data.view(-1))
                data_params.append(param)
                if param.grad is not None:
                    grad_tensors.append(param.grad.view(-1))
                    grad_params.append(param)

        if data_tensors:
            flat_data = torch.cat(data_tensors)
            del data_tensors  # release views into old GPU tensors
            flat_data_cpu = flat_data.to("cpu")
            del flat_data
            offset = 0
            for param in data_params:
                numel = param.data.numel()
                param.data = flat_data_cpu[offset:offset + numel].view_as(param.data).clone()
                offset += numel
            del flat_data_cpu

        if grad_tensors:
            flat_grad = torch.cat(grad_tensors)
            del grad_tensors
            flat_grad_cpu = flat_grad.to("cpu")
            del flat_grad
            offset = 0
            for param in grad_params:
                numel = param.grad.numel()
                param.grad = flat_grad_cpu[offset:offset + numel].view_as(param.grad).clone()
                offset += numel
            del flat_grad_cpu

    def _sync_cache_loaded(self) -> None:
        """Rebuild ``cache.loaded_cartridges`` to match the GPU pool.

        The system cartridge (if present) is always inserted first so that
        it occupies the first position in the cache's ``nn.ModuleDict``.

        When ``budget_cart_tokens`` is set, cartridges are added greedily
        until the token budget is reached.  Remaining cartridges stay in
        the GPU pool (for optimizer updates) but are not visible to the
        cache and won't appear in the KV prompt.
        """
        # Clear and repopulate — nn.ModuleDict doesn't support bulk replace.
        keys_to_remove = list(self.cache.loaded_cartridges.keys())
        for k in keys_to_remove:
            del self.cache.loaded_cartridges[k]

        # System cartridge first, then the rest.
        if self.system_cid and self.system_cid in self._gpu_pool:
            self.cache.loaded_cartridges[self.system_cid] = self._gpu_pool[self.system_cid]
        for cid, cartridge in self._gpu_pool.items():
            if cid == self.system_cid:
                continue
            self.cache.loaded_cartridges[cid] = cartridge

        # Remove cartridges that exceed the token budget.
        self.cache.apply_token_budget()
        self.cache._rebuild_seq_ids()

    def _reapply_allocation(self) -> None:
        """Re-apply the budget allocation policy from scratch.

        Collects all cartridges (GPU + CPU), places the first N on GPU and
        the rest on CPU with pinned memory.  The system cartridge (if present)
        is always placed on GPU first.

        This is used after loading checkpoint weights to ensure the GPU/CPU
        split matches the current budget, regardless of the residency at save
        time.
        """
        # Gather every cartridge into a single dict.
        all_cartridges: dict[str, TrainableCache] = {}
        for cid, cartridge in self._gpu_pool.items():
            all_cartridges[cid] = cartridge
        for cid, state in self._cpu_store.items():
            all_cartridges[cid] = state.cartridge

        # Reset internal stores.
        self._gpu_pool.clear()
        self._cpu_store.clear()

        # Order: system first, then the rest.
        all_cids = list(all_cartridges.keys())
        if self.system_cid and self.system_cid in all_cids:
            all_cids.remove(self.system_cid)
            all_cids.insert(0, self.system_cid)

        gpu_cids = all_cids[: self.budget]
        cpu_cids = all_cids[self.budget :]

        for cid in gpu_cids:
            cartridge = all_cartridges[cid]
            # Ensure the cartridge is on GPU.
            for param in cartridge.parameters():
                if not param.data.is_cuda:
                    param.data = param.data.to(self.device, non_blocking=True)
                    if param.grad is not None:
                        param.grad = param.grad.to(self.device, non_blocking=True)
            # Cast to fp32 for optimizer stability when fp32_optimizer is enabled.
            if self._fp32_optimizer:
                for param in cartridge.parameters():
                    param.data = param.data.float()
            self._gpu_pool[cid] = cartridge

        for cid in cpu_cids:
            cartridge = all_cartridges[cid]
            # Normalize to bf16 before moving to CPU — matches rotate_pool's
            # swap-out convention (fp32→bf16→CPU).  Without this, carts that
            # were in the GPU pool (fp32) would stay fp32 on CPU, causing
            # dtype mismatches in _bulk_move_to_gpu's torch.cat on the next
            # rotation.
            if self._fp32_optimizer:
                for param in cartridge.parameters():
                    param.data = param.data.to(torch.bfloat16)
            self._move_to_cpu(cartridge)
            self._cpu_store[cid] = CpuCartridgeState(cartridge=cartridge)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        self._sync_cache_loaded()
        logger.info(
            f"Re-applied budget allocation: gpu={self.num_gpu_cartridges}, "
            f"cpu={self.num_cpu_cartridges}"
        )

    # ------------------------------------------------------------------
    # Optimizer step
    # ------------------------------------------------------------------

    def optimizer_step_all(
        self,
        optimizer: torch.optim.Optimizer,
        max_grad_norm: float | None,
        per_cartridge_clip: bool = False,
    ) -> tuple[float | None, dict[str, float]]:
        """Apply optimizer step to all cartridges that received gradients.

        Temporarily swaps the optimizer's param list to contain only
        GPU-resident params, enabling ``foreach=True`` fused Adam kernels.
        CPU params (no grads with budget-aware batching) are excluded from
        the step entirely.

        When ``per_cartridge_warmup_steps > 0``, cartridges with fewer than
        that many optimizer steps receive a reduced LR (bucketed into discrete
        levels for fused kernel efficiency).

        Args:
            optimizer: The optimizer that has all cartridge parameters
                registered (both GPU and CPU params).
            max_grad_norm: If not ``None``, clip the global gradient norm
                to this value.
            per_cartridge_clip: If True, clip each cartridge's gradient
                independently to ``max_grad_norm`` instead of clipping
                the global norm across all cartridges.

        Returns:
            Tuple of (grad_norm, lr_stats) where lr_stats is a dict with
            keys 'lr_avg', 'lr_min', 'lr_max' reflecting the effective
            per-cartridge LR distribution.
        """
        # --- Handle CPU cartridges with grads (fallback, should be empty with grouping) ---
        cpu_cids_with_grads: list[str] = []
        for cid, state in self._cpu_store.items():
            if any(p.grad is not None for p in state.cartridge.parameters()):
                cpu_cids_with_grads.append(cid)

        for cid in cpu_cids_with_grads:
            cartridge = self._cpu_store[cid].cartridge
            self._move_to_gpu(cartridge)
            self._move_optimizer_state(optimizer, cartridge, self.device)
            # Cast to fp32 to match GPU-pool cartridges when fp32_optimizer is enabled.
            if self._fp32_optimizer:
                for p in cartridge.parameters():
                    p.data = p.data.float()

        # --- Reconcile optimizer state for GPU cartridges ---
        for cartridge in self._gpu_pool.values():
            self._move_optimizer_state(optimizer, cartridge, self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        # --- Gradient clipping ---
        grad_norm = None
        if max_grad_norm is not None:
            if per_cartridge_clip:
                # Clip each cartridge independently. The reported grad_norm
                # is the max across all cartridges (for NaN detection).
                max_cart_norm = 0.0
                all_cartridges = list(self._gpu_pool.values())
                for cid in cpu_cids_with_grads:
                    all_cartridges.append(self._cpu_store[cid].cartridge)
                for cartridge in all_cartridges:
                    cart_params = [p for p in cartridge.parameters() if p.grad is not None]
                    if cart_params:
                        cart_norm = torch.nn.utils.clip_grad_norm_(cart_params, max_grad_norm).item()
                        max_cart_norm = max(max_cart_norm, cart_norm)
                grad_norm = max_cart_norm
            else:
                # Global clip across all cartridges jointly.
                params_with_grad = [
                    p for p in self.get_all_parameters() if p.grad is not None
                ]
                if params_with_grad:
                    grad_norm = torch.nn.utils.clip_grad_norm_(params_with_grad, max_grad_norm).item()

        # --- Skip optimizer step if gradients contain NaN/Inf ---
        # This prevents a single corrupted gradient (e.g., from bfloat16
        # overflow during backward with small accumulate_grad_steps) from
        # permanently destroying cartridge parameters.
        if grad_norm is not None and (math.isnan(grad_norm) or math.isinf(grad_norm)):
            # Zero out all gradients and skip the step entirely.
            for p in self.get_all_parameters():
                if p.grad is not None:
                    p.grad = None
            # Move CPU cartridges back without stepping.
            for cid in cpu_cids_with_grads:
                cartridge = self._cpu_store[cid].cartridge
                self._move_optimizer_state(optimizer, cartridge, "cpu")
                self._move_to_cpu(cartridge)
                self._cpu_store[cid].has_grad = False
            if cpu_cids_with_grads and self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            logger.warning(
                f"Skipping optimizer step: grad_norm={grad_norm} (NaN/Inf detected). "
                f"Gradients zeroed, parameters unchanged."
            )
            return grad_norm, {"lr_avg": 0.0, "lr_min": 0.0, "lr_max": 0.0}

        # --- Per-cartridge LR warmup with bucketed param groups ---
        global_lr = optimizer.param_groups[0]['lr']
        other_hparams = {
            k: v for k, v in optimizer.param_groups[0].items()
            if k not in ('params', 'lr')
        }
        original_groups = optimizer.param_groups

        # Collect all GPU params grouped by their effective LR.
        # Bucket warmup into N_BUCKETS discrete levels for fused kernel efficiency.
        # Single pass: determine scale, collect params with grads, track step counts.
        _N_WARMUP_BUCKETS = 4
        warmup_steps = self._per_cartridge_warmup_steps

        # Map: lr_scale -> list of params (only those with grads)
        lr_buckets: dict[float, list] = defaultdict(list)
        cart_lr_values: list[float] = []  # for reporting
        cids_with_grads: list[str] = []  # for step count increment

        all_stepped_cids: list[str] = list(self._gpu_pool.keys())
        for cid in cpu_cids_with_grads:
            all_stepped_cids.append(cid)

        for cid in all_stepped_cids:
            if cid in self._gpu_pool:
                cartridge = self._gpu_pool[cid]
            else:
                cartridge = self._cpu_store[cid].cartridge

            # Single scan: collect params with grads for this cartridge
            params_with_grad = [p for p in cartridge.parameters() if p.grad is not None]
            if not params_with_grad:
                continue

            cids_with_grads.append(cid)
            cart_steps = self._cartridge_step_counts.get(cid, 0)

            if warmup_steps > 0 and cart_steps < warmup_steps:
                bucket_idx = min(_N_WARMUP_BUCKETS, cart_steps * _N_WARMUP_BUCKETS // warmup_steps)
                scale = bucket_idx / _N_WARMUP_BUCKETS
            else:
                scale = 1.0

            effective_lr = global_lr * scale
            cart_lr_values.append(effective_lr)
            lr_buckets[scale].extend(params_with_grad)

        # Build temporary param groups (params already filtered — no second scan)
        temp_groups = []
        for scale, params in lr_buckets.items():
            if params:
                temp_groups.append({
                    'params': params,
                    'lr': global_lr * scale,
                    **other_hparams,
                })

        if temp_groups:
            # Cast grads to param dtype (fp32) for fused Adam, then step.
            # This brief allocation is freed immediately after the step.
            if self._fp32_optimizer:
                for group in temp_groups:
                    for p in group['params']:
                        if p.grad is not None and p.grad.dtype != p.data.dtype:
                            p.grad = p.grad.to(p.data.dtype)
            optimizer.param_groups = temp_groups
            optimizer.step()

        # Restore full param list.
        optimizer.param_groups = original_groups

        # --- Increment per-cartridge step counts (only for cids that had grads) ---
        for cid in cids_with_grads:
            self._cartridge_step_counts[cid] = self._cartridge_step_counts.get(cid, 0) + 1

        # --- Move CPU cartridges back ---
        for cid in cpu_cids_with_grads:
            cartridge = self._cpu_store[cid].cartridge
            self._move_optimizer_state(optimizer, cartridge, "cpu")
            self._move_to_cpu(cartridge)
            self._cpu_store[cid].has_grad = False

        if cpu_cids_with_grads and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        # --- Zero gradients (set_to_none for all cartridges) ---
        for cartridge in self._gpu_pool.values():
            for p in cartridge.parameters():
                p.grad = None
        for state in self._cpu_store.values():
            for p in state.cartridge.parameters():
                p.grad = None

        # --- LR stats for logging ---
        lr_stats = {
            "lr_avg": sum(cart_lr_values) / len(cart_lr_values) if cart_lr_values else global_lr,
            "lr_min": min(cart_lr_values) if cart_lr_values else global_lr,
            "lr_max": max(cart_lr_values) if cart_lr_values else global_lr,
        }

        return grad_norm, lr_stats

    @staticmethod
    def _move_optimizer_state(
        optimizer: torch.optim.Optimizer,
        cartridge: TrainableCache,
        device: torch.device | str,
    ) -> None:
        """Move Adam optimizer state tensors for a cartridge's params to the given device.

        Skips parameters whose state is already on the target device to avoid
        unnecessary transfers and memory pressure. Handles 'step' tensors
        specially since PyTorch's fused/foreach Adam requires them on the same
        device as the parameters.
        """
        target_type = "cuda" if str(device).startswith("cuda") else "cpu"
        for param in cartridge.parameters():
            if param not in optimizer.state:
                continue
            state = optimizer.state[param]
            for key, val in state.items():
                if isinstance(val, torch.Tensor):
                    # Skip if already on the right device type.
                    if (target_type == "cuda" and val.is_cuda) or (
                        target_type == "cpu" and not val.is_cuda
                    ):
                        continue
                    state[key] = val.to(device, non_blocking=True)

    def _bulk_move_optimizer_state(
        self,
        cartridges: list[TrainableCache],
        device: torch.device | str,
    ) -> None:
        """Move Adam state for multiple cartridges in bulk.

        Groups state tensors by dtype, concatenates each group into a flat
        buffer, transfers in one ``.to()`` call per dtype, then scatters back.
        """
        optimizer = self._optimizer
        if optimizer is None:
            return

        target_type = "cuda" if str(device).startswith("cuda") else "cpu"

        # Group by dtype.
        by_dtype: dict[torch.dtype, tuple[list[torch.Tensor], list[tuple[dict, str]]]] = {}

        for cartridge in cartridges:
            for param in cartridge.parameters():
                if param not in optimizer.state:
                    continue
                state = optimizer.state[param]
                for key, val in state.items():
                    if not isinstance(val, torch.Tensor):
                        continue
                    if (target_type == "cuda" and val.is_cuda) or (
                        target_type == "cpu" and not val.is_cuda
                    ):
                        continue
                    dt = val.dtype
                    if dt not in by_dtype:
                        by_dtype[dt] = ([], [])
                    by_dtype[dt][0].append(val.view(-1))
                    by_dtype[dt][1].append((state, key))

        # Transfer each dtype group in bulk.
        for dt, (tensors, locs) in by_dtype.items():
            if not tensors:
                continue
            numels = [t.numel() for t in tensors]
            flat = torch.cat(tensors)
            del tensors  # release views into old tensors
            flat_moved = flat.to(device, non_blocking=True)
            del flat
            offset = 0
            for (state_dict, key), n in zip(locs, numels):
                state_dict[key] = flat_moved[offset:offset + n].view_as(state_dict[key]).clone()
                offset += n
            del flat_moved
