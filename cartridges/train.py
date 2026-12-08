# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
from abc import ABCMeta, abstractmethod
import contextlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import datetime
import itertools
import json
import math
from math import cos, pi
import os
import shutil
from pathlib import Path
import time
import random
import threading
from typing import Literal, Optional

from pydrantic import ObjectConfig, RunConfig

import torch
import torch.amp
import torch.distributed as dist
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from cartridges.budget_manager import BudgetManager
from cartridges.cache import AttnConfig, KVCacheFactory, TrainableCache, create_trainable_cache
from cartridges.dynamic_cache import DynamicCartridgeCache
from cartridges.initialization.text import initialize_single_cartridge_cache
from cartridges.datasets import (
    DatasetBatch,
    TrainDataset,
)
from cartridges.utils.training_utils import CacheAndModel
from cartridges.utils.evaluation_utils import LossEvalConfig, evaluate_log_likelihood
from cartridges.utils.checkpoint_archive import (
    save_checkpoint_archive,
    extract_archive,
    find_archive,
)
from cartridges.types import SEQUENCE_STRATEGY_DISABLED, COMPRESSION_TRUNCATE
from cartridges.models.config import ModelConfig, TokenizerConfig
from cartridges.models.attention import _CARTRIDGE_MASKING_PAD_VALUE
from cartridges.utils import get_logger, seed_everything
from cartridges.utils.metric_logging import MetricLogger


logger = get_logger(__name__)

def build_attn_config(model) -> "AttnConfig":
    """Build the AttnConfig for a loaded model."""
    head_dim = (
        model.config.head_dim
        if hasattr(model.config, "head_dim")
        else model.config.hidden_size // model.config.num_attention_heads
    )
    return AttnConfig(
        n_layers=model.config.num_hidden_layers,
        n_heads=model.config.num_key_value_heads,
        head_dim=head_dim,
    )


def _fsync_file(path: str):
    """Flush a file's contents to disk so a concurrent reader sees complete data."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass
class SyncStats:
    """Per-step gradient sync statistics for metric logging."""
    used_numel: int = 0
    num_chunks: int = 0


class TrainConfig(RunConfig):
    name: str = "default"  # A name for the run
    output_dir: str = "."

    # When True, automatically resume from the latest checkpoint in run_dir.
    resume: bool = False

    model_cfg: ModelConfig
    tokenizer_cfg: TokenizerConfig

    tensorboard: bool = False
    dataset: TrainDataset.Config

    evaluate_before_training: bool = True

    # datasets for evaluating perplexity on other generations
    # NOTE: steps here is the number of **optimizer steps**, which we keep track of
    # with the `optimizer_step` variable. This is different than the number of batches
    # processed, which is given by `iter_idx`.
    loss_eval_every_n_steps: Optional[int] = None
    loss_evals: list[LossEvalConfig] = field(default_factory=list)

    # the `global_batch_size` is the total batch size across all devices and gradient
    # accumulation steps. We will infer the number of gradient accumulation steps from the
    # `global_batch_size`, and the number of devices.
    global_batch_size: int = 1

    epochs: int = 5
    device: str = "cuda"
    distributed_backend: Literal["nccl", "gloo"] = "nccl"

    lr: float = 1e-4
    lr_scheduler: Optional[Scheduler.Config] = None
    weight_decay: float = 0.0

    kv_cache_initializer: Optional[KVCacheFactory.Config] = None
    
    # Cartridge configuration
    cartridge_sizes: Optional[dict[str, int]] = None  # e.g., {"cart_1": 512, "cart_100": 10} - for empty init

    # Memory budget configuration
    # Maximum number of cartridges allowed on GPU simultaneously.
    # Defaults to total number of cartridges (all on GPU, no swapping).
    # Set to a smaller value to enable GPU/CPU swapping for large cartridge counts.
    cartridge_budget: Optional[int] = None

    # Fixed token budget for the KV cache.  When set, the cache is always
    # padded to exactly this many tokens so FlexAttention sees a constant
    # tensor shape and never recompiles.  Cartridges that would exceed the
    # budget are dropped from the KV prompt.  None (default) disables.
    # Example: budget_cart_tokens = cartridge_budget * 512 for uniform 512-token carts.
    budget_cart_tokens: Optional[int] = None

    # Use FSDP2 instead of DDP for base model sharding and gradient sync.
    use_fsdp: bool = False

    # Number of optimizer steps between cartridge pool rotations.
    # 1 = rotate every step (default).  Higher values keep the same
    # cartridges on GPU for longer, reducing swap overhead but training
    # each cartridge more before moving to the next set.
    rotate_every_n_steps: int = 1

    # Fraction of the cartridge budget to swap at each rotation.
    # 1.0 = replace all cartridges (default).  0.25 = replace 25% of the
    # budget, keeping 75% for continued training.  Smaller values reduce
    # rotation overhead and smooth the loss curve.
    swap_fraction: float = 1.0

    # How often (in pool rotations) to call empty_cache() to prevent
    # CUDA allocator memory creep.  0 = never.  Default 20.
    empty_cache_interval: int = 20

    # Per-cartridge LR warmup: number of optimizer steps over which a
    # freshly-trained cartridge ramps its effective LR from 0 to the global LR.
    # 0 = disabled (default).
    per_cartridge_warmup_steps: int = 0

    # When True, pool rotation preferentially swaps in cartridges that have
    # received the fewest optimizer steps, ensuring uniform coverage.
    prioritize_least_trained: bool = False

    # NOTE: steps here is the number of **optimizer steps**, which we keep track of
    # with the `optimizer_step` variable. This is different than the number of batches
    # processed, which is given by `iter_idx`.
    save_every_n_steps: Optional[int] = 512
    save_after_training: bool = True
    # Number of checkpoints to keep on disk. None means keep all (caution: each
    # checkpoint includes all cartridge .pt files + a training state;
    # set to 2-3 for long runs to avoid exhausting disk space).
    keep_last_n_states: Optional[int] = None

    max_grad_norm: Optional[float] = 1.0

    # When True, clip gradients per-cartridge instead of globally.
    # Each cartridge's gradient norm is clipped independently to max_grad_norm.
    # This prevents one cartridge's gradient spike from scaling down all others.
    # Recommended for budget-aware training where cartridges are at different
    # training stages.
    per_cartridge_grad_clip: bool = False

    # Maintain FP32 master copies of cartridge parameters for the optimizer step.
    # The forward/backward pass uses bf16 params (no change), but the optimizer
    # updates FP32 copies and casts back to bf16.  Prevents NaN from Adam
    # overflow in bf16 at the cost of +72 MiB/cartridge GPU and CPU memory.
    fp32_optimizer: bool = True

    # Offload Adam optimizer state (exp_avg, exp_avg_sq) to local NVMe disk
    # for CPU-resident cartridges. Keeps CPU memory bounded to just cartridge
    # parameters. State is loaded back on swap-in. Adds ~100-200ms I/O per
    # rotation but prevents OOM with large cartridge counts + fp32 optimizer.
    offload_optimizer_state: bool = True

    # Directory for offloading Adam state. Default /tmp is tmpfs (RAM-backed)
    # which is fast but still uses RAM. Set to /mnt/local for real NVMe disk
    # to free RAM at the cost of slightly slower I/O.
    offload_dir: str = "/tmp"

    seed: int = 42

    # Verify gradient isolation in dynamic cartridge training
    verify_gradient_isolation: bool = False
    
    # Disable cartridge-specific backward propagation (still accumulates per-cartridge losses)
    enable_per_cartridge_backward: bool = False
    
    # Log per-cartridge losses during training
    log_per_cartridge_loss: bool = False

    # How to slice the full KV cache into individual cartridges:
    # "sequential" (default) assigns each cartridge a unique sequential slice;
    # "shared" gives every cartridge the same first-K-token slice;
    # "cart-specific" initializes each cartridge from its own text (requires cart_init_texts_path).
    cartridge_init_strategy: Literal["sequential", "shared", "cart-specific"] = "sequential"

    # Path to JSONL file mapping doc_id -> init text (for cart-specific init strategy)
    cart_init_texts_path: Optional[str] = None

    # How to compress the full document's KV cache into the cartridge size
    # (only used with cart-specific init strategy for non-system cartridges):
    # "truncate" (default) tokenizes only up to max_tokens;
    # "mean_pool" / "max_pool" pool the full cache; "topk_norm" keeps highest-norm tokens;
    # "sliding_window" averages overlapping windows;
    compression_strategy: str = COMPRESSION_TRUNCATE

    # WHICH SIDE of the (keys, values) pair trains.
    #   "both"   (default) — ordinary cartridge training.
    #   "keys"   — train the keys, hold the values at their initialisation.
    #   "values" — train the values, hold the keys at their initialisation.
    # The cartridge geometry and the written cartridge format are unchanged either way.
    trainable_kv: Literal["both", "keys", "values"] = "both"

    # Probability of training a cartridge in isolation (no other cartridges visible)
    isolation_probability: float = 0.5

    # Min additional cartridges visible when not isolated
    min_active_cartridges: int = 1

    # Max additional cartridges visible when not isolated (None = no limit)
    max_active_cartridges: Optional[int] = None

    # Where the query sits relative to a fused cartridge set (see FUSE_LAYOUTS).
    fuse_layout: str = "contig"

    gradient_checkpointing: bool = False

    # Profile the first N batches with CUDA event timing and log the breakdown.
    # 0 = disabled (default).  Set to e.g. 16 to capture 2 optimizer steps.
    profile_batches: int = 0

    # Compile the model with torch.compile for faster forward/backward.
    torch_compile: bool = False

    # Percentile of cartridge sizes used to size the persistent gradient sync
    # buffer.  1.0 (default) = worst case (budget filled with the largest
    # cartridges).  Lower values (e.g. 0.75) save GPU memory when cartridge
    # sizes have high variance — the few steps that exceed the buffer fall
    # back to chunked all_reduce using the persistent buffer as the chunk.
    sync_buffer_percentile: float = 0.9

    # Save cartridge checkpoints at step 0 (right after initialization, before
    # any gradient updates).  Useful for evaluating initialization quality.
    save_step_zero: bool = False

    # Exit immediately after initialization (and step-0 save if enabled).
    # Use together with save_step_zero=True to produce init-only checkpoints
    # without running any training steps.
    skip_training_after_initialization: bool = False

    def run(self):
        return train(self)


# Query-cursor placement for a fused set during training (see TrainConfig.fuse_layout).
FUSE_LAYOUTS = ("stack", "contig")


def _fused_query_offset(cache, active_cartridges: list[int], fuse_layout: str) -> int:
    """Position offset applied to the QUERY for one packed element's active cartridge set."""
    widths = [
        cache.loaded_cartridges[cache.seqid_to_cid[cid]].num_real_cartridge_tokens()
        for cid in active_cartridges
        if cid in cache.seqid_to_cid
    ]
    if not widths:
        return 0
    if fuse_layout == "stack":
        return max(widths)
    if fuse_layout == "contig":
        return sum(widths)
    raise ValueError(f"unknown fuse_layout {fuse_layout!r}; expected one of {FUSE_LAYOUTS}")


def _prepare_dynamic_cartridge_masking(cache: DynamicCartridgeCache, batch, isolation_probability: float = 0.5, min_active_cartridges: int = 1, max_active_cartridges: Optional[int] = None, fuse_layout: str = "contig") -> list[list[int]]:
    """Prepare masking IDs and update position IDs for dynamic cartridge cache.
    
    Returns:
        masking_ids_list
    """
    relevant_cids = {x[0]["trainable_cartridge_id"] for x in batch.metadata}
    cache.shuffle_and_filter(relevant_cids)
    processing_idx = [cache.cid_to_seqid.get(x[0]["trainable_cartridge_id"], -1) for x in batch.metadata]
    
    def _sample_cartridge_mask(relevant_id: int) -> list[int]:
        mask = [relevant_id]
        if "system" in cache.loaded_cartridges:
            mask.append(cache.cid_to_seqid["system"])

        if random.random() < isolation_probability:
            return mask
            
        possible_seq_ids = [idx for idx in cache.cid_to_seqid.values() if idx not in mask]
        num_ids = len(possible_seq_ids)
        upper = min(num_ids, max_active_cartridges) if max_active_cartridges is not None else num_ids
        lower = min(num_ids, min_active_cartridges)

        if num_ids and (k := random.randint(lower, upper)):
            mask += random.sample(possible_seq_ids, k)
        return mask
    
    masking_ids_list = [_sample_cartridge_mask(relevant_id=idx) for idx in processing_idx]
    for packed_idx, active_cartridges in enumerate(masking_ids_list):
        num_tokens = _fused_query_offset(cache, active_cartridges, fuse_layout)
        batch.position_ids[batch.element_ids == packed_idx] += num_tokens
    
    return masking_ids_list


def _get_mountpoint(path: str) -> str:
    """Return the mountpoint for the given path."""
    p = Path(path).resolve()
    while not p.is_mount():
        p = p.parent
    return str(p)


def _log_disk_usage(mountpoint: str, label: str):
    """Log disk usage of the given mountpoint."""
    try:
        usage = shutil.disk_usage(mountpoint)
        logger.info(
            f"[Disk {label}] mount={mountpoint} free={usage.free / (1024**3):.2f} GB / {usage.total / (1024**3):.2f} GB"
        )
    except Exception:
        logger.warning(f"[Disk {label}] Failed to get disk usage", exc_info=True)


# Background checkpoint saver — snapshots tensors to CPU and writes to disk
# in a daemon thread so the training loop is not blocked by I/O.
_checkpoint_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt-saver")
_checkpoint_lock = threading.Lock()


def _snapshot_cartridge(cartridge: TrainableCache, page_size: int = 16) -> dict:
    """Create a CPU copy of a cartridge's saveable state (keys + values + frozen)."""
    # Verify the KV-axis freeze held rather than trusting it.
    if hasattr(cartridge, "assert_kv_axis_unchanged"):
        cartridge.assert_kv_axis_unchanged()
    total = cartridge.num_cartridge_tokens()
    if total % page_size != 0:
        logger.warning(
            f"Cartridge has {total} tokens which is not divisible by page_size={page_size}. "
            f"This will break paged KV-cache inference."
        )
    snapshot = {
        "trainable_keys": [k.detach().cpu().clone() if k is not None else None for k in cartridge.trainable_keys],
        "trainable_values": [v.detach().cpu().clone() if v is not None else None for v in cartridge.trainable_values],
    }
    if cartridge.frozen_keys is not None:
        snapshot["frozen_keys"] = [k.detach().cpu().clone() if k is not None else None for k in cartridge.frozen_keys]
        snapshot["frozen_values"] = [v.detach().cpu().clone() if v is not None else None for v in cartridge.frozen_values]
    else:
        snapshot["frozen_keys"] = None
        snapshot["frozen_values"] = None
    # Real (unpadded) width of the cartridge, recorded as its RoPE offset.
    _served_width = getattr(cartridge, "_num_real_tokens", None)
    if _served_width is not None:
        snapshot["rope_offset"] = int(_served_width)
    return snapshot


def _write_checkpoint_to_disk(
    snapshots: dict[str, dict],
    manifest: dict,
    run_dir: str,
    step_suffix: str,
):
    """Write pre-snapshotted cartridge data as a single .tar archive (runs in background thread).

    All cartridge .pt files and the budget manifest are bundled into
    ``cartridges_{step_suffix}.tar``, written atomically (.tmp, then rename).
    """
    save_checkpoint_archive(snapshots, manifest, run_dir, step_suffix)


def _save_checkpoint(config: TrainConfig, step_suffix: str, budget_manager: BudgetManager):
    """Snapshot all cartridge parameters to CPU and schedule disk write in background.

    The CPU snapshot is fast (memcpy from GPU + CPU pinned memory) and happens
    on the main thread.  The slow part (torch.save + fsync for 200 files) runs
    in a single background thread so training can continue immediately.
    """
    # Wait for any previous checkpoint write to finish before snapshotting
    # new data (prevents two writes racing on the same files).
    with _checkpoint_lock:
        t0 = time.time()
        snapshots: dict[str, dict] = {}
        for cartridge_id, cartridge in budget_manager.gpu_pool.items():
            snapshots[cartridge_id] = _snapshot_cartridge(cartridge)
        for cartridge_id, state in budget_manager.cpu_store.items():
            snapshots[cartridge_id] = _snapshot_cartridge(state.cartridge)

        manifest = {
            "budget": budget_manager.budget,
            "gpu_cids": list(budget_manager.gpu_pool.keys()),
            "cpu_cids": list(budget_manager.cpu_store.keys()),
        }
        logger.info(
            f"Saving checkpoint {step_suffix} to {config.run_dir} "
            f"({len(snapshots)} cartridges, snapshot took {time.time() - t0:.2f}s)"
        )

        _checkpoint_executor.submit(
            _write_checkpoint_to_disk, snapshots, manifest, config.run_dir, step_suffix,
        )


def _write_training_state_to_disk(
    state: dict,
    save_path: str,
):
    """Write training state to disk (runs in background thread).

    Written atomically (.tmp, then rename): a run killed mid-write must not leave a truncated
    latest state, which resume would pick up and fail to load."""
    tmp_path = save_path + ".tmp"
    torch.save(state, tmp_path)
    state.clear()
    _fsync_file(tmp_path)
    os.replace(tmp_path, save_path)


def _deep_copy_optimizer_state(state_dict: dict) -> dict:
    """Deep-copy an optimizer state_dict so all tensors are independent CPU clones."""
    import copy
    result = {}
    for k, v in state_dict.items():
        if k == "state":
            result[k] = {
                param_id: {
                    sk: sv.cpu().clone() if isinstance(sv, torch.Tensor) else sv
                    for sk, sv in param_state.items()
                }
                for param_id, param_state in v.items()
            }
        elif isinstance(v, torch.Tensor):
            result[k] = v.cpu().clone()
        else:
            result[k] = copy.deepcopy(v)
    return result


def _save_training_state(
    config: TrainConfig,
    optimizer: optim.Optimizer,
    optimizer_step: int,
    iter_idx: int,
    epoch_idx: int,
):
    """Snapshot optimizer and training loop state, then write to disk in background."""
    state = {
        "optimizer_state_dict": _deep_copy_optimizer_state(optimizer.state_dict()),
        "optimizer_step": optimizer_step,
        "iter_idx": iter_idx,
        "epoch_idx": epoch_idx,
        "rng_python": random.getstate(),
        "rng_torch": torch.random.get_rng_state(),
        "rng_cuda": [s.cpu() for s in torch.cuda.get_rng_state_all()],
    }
    training_state_dir = Path(config.run_dir) / "training_state"
    training_state_dir.mkdir(parents=True, exist_ok=True)
    save_path = str(training_state_dir / f"training_state_step{optimizer_step}.pt")
    _checkpoint_executor.submit(_write_training_state_to_disk, state, save_path)


def _find_checkpoint_steps(run_dir: str) -> list[int]:
    """Find all training_state checkpoint steps in run_dir, sorted ascending."""
    run_path = Path(run_dir)
    files = list((run_path / "training_state").glob("training_state_step*.pt"))
    if not files:
        files = list(run_path.glob("training_state_step*.pt"))
    steps = []
    for f in files:
        try:
            step = int(f.name.replace("training_state_step", "").replace(".pt", ""))
            steps.append(step)
        except ValueError:
            continue
    return sorted(steps)


def _find_latest_checkpoint(run_dir: str) -> Optional[int]:
    """Find the latest training_state checkpoint step in run_dir, or None."""
    steps = _find_checkpoint_steps(run_dir)
    return steps[-1] if steps else None


def _cleanup_old_checkpoints(config: TrainConfig, keep_last_n: Optional[int]):
    """Delete old optimizer/training state, keeping the last N.

    Deletes training_state_step*.pt and budget_manifest_step*.json for old steps. Cartridge
    archives (cartridges_step*.tar) are always kept: they are what evaluation reads, and they are
    small next to the fp32 optimizer state.

    Waits for any pending background checkpoint writes to finish first to
    avoid deleting files that are still being written.
    """
    if keep_last_n is None or keep_last_n <= 0:
        return
    # Ensure the background writer has finished before we delete old files.
    with _checkpoint_lock:
        pass
    steps = _find_checkpoint_steps(config.run_dir)
    if len(steps) <= keep_last_n:
        return
    steps_to_delete = steps[:-keep_last_n]
    run_path = Path(config.run_dir)
    for step in steps_to_delete:
        # Delete training state
        for parent in [run_path / "training_state", run_path]:
            state_file = parent / f"training_state_step{step}.pt"
            if state_file.exists():
                state_file.unlink()
                logger.info(f"Deleted old training state: {state_file}")
        # Delete budget manifest (legacy individual-file format)
        manifest_file = run_path / f"budget_manifest_step{step}.json"
        if manifest_file.exists():
            manifest_file.unlink()
            logger.info(f"Deleted old budget manifest: {manifest_file}")


def _load_checkpoint_from_dir(
    state_dir: str,
    cart_dir: str,
    step: int,
    all_cids: dict[str, "TrainableCache"],
    optimizer: optim.Optimizer,
    device,
    budget_manager: BudgetManager,
) -> tuple[int, int, int]:
    """Load all cartridge weights and training state.

    Cartridge files are read from `cart_dir` (`<cid>_step<N>.pt`); the training state from `state_dir`.
    Returns (optimizer_step, iter_idx, epoch_idx).
    """
    state_path = Path(state_dir) / "training_state" / f"training_state_step{step}.pt"
    if not state_path.exists():
        state_path = Path(state_dir) / f"training_state_step{step}.pt"

    for cid, cartridge in all_cids.items():
        path = f"{cart_dir}/{cid}_step{step}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        # Refuse a mismatched layout instead of zip() silently truncating to the shorter list.
        for what, params, entries in (
            ("trainable_keys", cartridge.trainable_keys, checkpoint["trainable_keys"]),
            ("trainable_values", cartridge.trainable_values, checkpoint["trainable_values"]),
        ):
            if len(params) != len(entries):
                raise ValueError(
                    f"cartridge '{cid}': {what} has {len(entries)} checkpoint entries but the live "
                    f"cartridge has {len(params)}. Refusing to load a mismatched layout."
                )
        cartridge.load_cart_kv_(checkpoint["trainable_keys"], checkpoint["trainable_values"])
        logger.info(f"Loaded cartridge '{cid}' from {path}")

    budget_manager._reapply_allocation()

    map_location = f"cuda:{device}" if isinstance(device, int) else device
    state = torch.load(str(state_path), map_location=map_location, weights_only=False)
    optimizer.load_state_dict(state["optimizer_state_dict"])

    # After load_state_dict, ALL optimizer state is on GPU (due to map_location).
    # However, PyTorch's load_state_dict may reset 'step' tensors to CPU float64
    # regardless of map_location. Explicitly move all 'step' tensors to the correct
    # device to prevent "Tensors of the same index must be on the same device" errors
    # in fused/foreach Adam during the next optimizer.step().
    for param, param_state in optimizer.state.items():
        if "step" in param_state and isinstance(param_state["step"], torch.Tensor):
            if param_state["step"].device != param.device:
                param_state["step"] = param_state["step"].to(param.device)

    # Move state for CPU-resident cartridges to the correct location:
    # either offload to disk or move to CPU memory.
    for cid, cpu_state in budget_manager.cpu_store.items():
        cartridge = cpu_state.cartridge
        if budget_manager._adam_state_dir is not None:
            budget_manager._offload_adam_state(cartridge, cid)
        else:
            budget_manager._move_optimizer_state(optimizer, cartridge, "cpu")
    random.setstate(state["rng_python"])
    torch.random.set_rng_state(state["rng_torch"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])
    lr_values = [g["lr"] for g in optimizer.param_groups]
    logger.info(
        f"Resumed from step {state['optimizer_step']} "
        f"(iter_idx={state['iter_idx']}, epoch_idx={state['epoch_idx']}, "
        f"lr={lr_values})"
    )
    return state["optimizer_step"], state["iter_idx"], state["epoch_idx"]


def _load_training_state(
    config: TrainConfig,
    cache,
    optimizer: optim.Optimizer,
    step: int,
    device,
    budget_manager: BudgetManager,
) -> tuple[int, int, int]:
    """Load training state from a local checkpoint. Returns (optimizer_step, iter_idx, epoch_idx).

    Loads all cartridges (GPU- and CPU-resident at save time); the BudgetManager then re-applies its
    allocation policy. Cartridge files come from `cartridges_step<N>.tar` when present (extracted to a
    temporary directory), otherwise from the individual `<cid>_step<N>.pt` files in run_dir.
    """
    import tempfile

    run_dir = config.run_dir
    all_cids: dict[str, TrainableCache] = {}
    for cid, cartridge in budget_manager.gpu_pool.items():
        all_cids[cid] = cartridge
    for cid, cpu_state in budget_manager.cpu_store.items():
        all_cids[cid] = cpu_state.cartridge

    state_path = Path(run_dir) / "training_state" / f"training_state_step{step}.pt"
    if not state_path.exists():
        state_path = Path(run_dir) / f"training_state_step{step}.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"Cannot resume from step {step}: missing training state {state_path}")

    archive = find_archive(run_dir, step)
    if archive is not None:
        with tempfile.TemporaryDirectory(prefix="cartridge_resume_") as tmp:
            extract_archive(archive, tmp)
            return _load_checkpoint_from_dir(run_dir, tmp, step, all_cids, optimizer, device, budget_manager)

    missing = [cid for cid in all_cids if not (Path(run_dir) / f"{cid}_step{step}.pt").exists()]
    if missing:
        raise FileNotFoundError(f"Cannot resume from step {step}: missing cartridge files for {missing}")
    return _load_checkpoint_from_dir(run_dir, run_dir, step, all_cids, optimizer, device, budget_manager)


def _log_resume_validation(optimizer_step: int, loss: float, lr: float):
    """Log the first training step after resume for manual validation."""
    logger.info(
        f"[RESUME VALIDATION] first step after resume: "
        f"optimizer_step={optimizer_step}, loss={loss:.6f}, lr={lr:.6e}"
    )


@contextlib.contextmanager
def _with_gradient_verification(verify: bool, cache: DynamicCartridgeCache, cid: str):
    """Context manager for gradient verification.
    
    Code before yield runs on __enter__ (entering 'with' block).
    Code after yield runs on __exit__ (exiting 'with' block).
    """
    if not verify:
        yield
        return
    
    # __enter__: Capture gradient state before backward pass
    pre_grads = {c: {id(p): p.grad.detach().clone() if p.grad is not None else None for p in cartridge.parameters()}
                 for c, cartridge in cache.loaded_cartridges.items()}
    
    yield  # Execution returns to 'with' block where backward pass happens
    
    # __exit__: Verify gradient isolation after backward pass
    for c, cartridge in cache.loaded_cartridges.items():
        for param in cartridge.parameters():
            pre = pre_grads[c][id(param)]
            if c == cid:
                assert param.grad is not None and (pre is None or not torch.equal(param.grad, pre))
            else:
                assert pre is param.grad or (pre is not None and torch.equal(param.grad, pre))
    logger.info(f"Verified gradient isolation for cartridge {cid}")
    
    # Clean up cloned gradients
    del pre_grads


def _verify_cartridge_params(cartridge, frozen_params_idx: int, is_target: bool = False):
    """Verify cartridge parameters have correct requires_grad state and shapes."""
    n_layers = cartridge.config.n_layers
    # Total params: if frozen exist, it's 4*n_layers (frozen_keys + frozen_values + trainable_keys + trainable_values)
    # Otherwise it's 2*n_layers (trainable_keys + trainable_values)
    total_params = n_layers * 4 if frozen_params_idx > 0 else n_layers * 2
    
    for param_idx, param in enumerate(cartridge.parameters()):
        if param_idx < frozen_params_idx:
            assert not param.requires_grad, f"Frozen param {param_idx} should have requires_grad=False"
            expected_shape = (1, cartridge.config.n_heads, cartridge._num_frozen_tokens, cartridge.config.head_dim)
            assert param.shape == expected_shape, f"Frozen param {param_idx} has shape {param.shape}, expected {expected_shape}"
        elif param_idx < total_params:
            if is_target:
                assert param.requires_grad, f"Trainable param {param_idx} should have requires_grad=True"
            expected_shape = (1, cartridge.config.n_heads, cartridge._num_trainable_tokens, cartridge.config.head_dim)
            assert param.shape == expected_shape, f"Trainable param {param_idx} has shape {param.shape}, expected {expected_shape}"


def _compute_per_cartridge_losses(
    ce_by_token: torch.Tensor,
    batch: DatasetBatch,
    accumulate_grad_steps: int
) -> dict[str, torch.Tensor]:
    """Compute per-cartridge losses without backward pass.
    
    Returns:
        Dictionary mapping cartridge IDs to their losses
    """
    cid_to_seqs = defaultdict(list)
    for seq_idx, metadata_list in enumerate(batch.metadata):
        cid_to_seqs[metadata_list[0]["trainable_cartridge_id"]].append(seq_idx)
    
    per_cartridge_losses = {}
    for cid, seq_indices in cid_to_seqs.items():
        seq_indices_tensor = torch.tensor(seq_indices, device=batch.element_ids.device)
        seq_mask = torch.isin(batch.element_ids.detach(), seq_indices_tensor)
        seq_topk_mask = seq_mask[batch.topk_token_idxs.detach() - 1]
        cart_loss = ce_by_token[seq_topk_mask].mean() / accumulate_grad_steps
        per_cartridge_losses[cid] = cart_loss.detach()
    
    return per_cartridge_losses


def _perform_cartridge_backward(
    ce_by_token: torch.Tensor,
    batch: DatasetBatch,
    cache: DynamicCartridgeCache,
    accumulate_grad_steps: int,
    verify_isolation: bool = False
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Perform backward pass with per-cartridge gradient isolation.
    
    Returns:
        Tuple of (total_loss, per_cartridge_losses)
    """
    
    # Disable donated buffer to allow retain_graph=True
    torch._functorch.config.donated_buffer = False
    
    cid_to_seqs = defaultdict(list)
    for seq_idx, metadata_list in enumerate(batch.metadata):
        cid_to_seqs[metadata_list[0]["trainable_cartridge_id"]].append(seq_idx)
    
    per_cartridge_losses = {}
    # Precompute number of frozen parameters for each cartridge
    # Skip frozen parameters: first n_layers are frozen_keys, next n_layers are frozen_values
    frozen_params_idx_by_cid = {
        c: cartridge.config.n_layers * 2 if cartridge._num_frozen_tokens > 0 else 0
        for c, cartridge in cache.loaded_cartridges.items()
    }
    
    for cart_idx, (cid, seq_indices) in enumerate(cid_to_seqs.items()):
        seq_indices_tensor = torch.tensor(seq_indices, device=batch.element_ids.device)
        seq_mask = torch.isin(batch.element_ids.detach(), seq_indices_tensor)
        seq_topk_mask = seq_mask[batch.topk_token_idxs.detach() - 1]
        cart_loss = ce_by_token[seq_topk_mask].mean() / accumulate_grad_steps
        per_cartridge_losses[cid] = cart_loss.detach()
        
        with _with_gradient_verification(verify=verify_isolation, cache=cache, cid=cid):
            for c, cartridge in cache.loaded_cartridges.items():
                is_target = c == cid
                frozen_params_idx = frozen_params_idx_by_cid[c]
                for param_idx, param in enumerate(cartridge.parameters()):
                    param.requires_grad = is_target and param_idx >= frozen_params_idx
                _verify_cartridge_params(cartridge=cartridge, frozen_params_idx=frozen_params_idx, is_target=is_target)
            
            cart_loss.backward(retain_graph=(cart_idx < len(cid_to_seqs) - 1))
        
        # Clean up tensors to free memory
        del seq_indices_tensor, seq_mask, seq_topk_mask, cart_loss
    
    # Re-enable all trainable parameters
    for c, cartridge in cache.loaded_cartridges.items():
        frozen_params_idx = frozen_params_idx_by_cid[c]
        for param_idx, param in enumerate(cartridge.parameters()):
            param.requires_grad = param_idx >= frozen_params_idx
        _verify_cartridge_params(cartridge=cartridge, frozen_params_idx=frozen_params_idx, is_target=True)
    
    return ce_by_token.mean() / accumulate_grad_steps, per_cartridge_losses



def _log_cartridge_creation_summary(cartridge_sizes: dict[str, int], extra: str = ""):
    """Log a grouped summary of created cartridges, one line per unique size."""
    size_to_ids: dict[int, list[str]] = defaultdict(list)
    for cid, size in cartridge_sizes.items():
        size_to_ids[size].append(cid)

    suffix = f" {extra}" if extra else ""
    for size, ids in size_to_ids.items():
        logger.info(f"Created {len(ids)} cartridges{suffix} with {size} tokens: {ids}")


def train(config: TrainConfig):
    seed_everything(config.seed)

    # Reduce CUDA memory fragmentation from repeated cartridge swaps.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # Enable TF32 for fp32 matmuls — ~2× faster with negligible precision loss
    # (19-bit mantissa vs 23-bit, still better than bf16's 8-bit).
    torch.backends.cuda.matmul.allow_tf32 = True

    is_distributed = "LOCAL_RANK" in os.environ
    
    # Clean up non-rank-zero directories created by pydrantic CLI before DDP init
    if is_distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        
        torch.cuda.set_device(local_rank)

        # SE (03/21): Sometimes, we want to run train multiple times within
        # a single launch of `torchrun`. So, we need to check if the process group
        # if the process group is already initialized, in which case we can reuse it.
        if not dist.is_initialized():
            dist.init_process_group(
                backend=config.distributed_backend, device_id=torch.device(local_rank),
                timeout=datetime.timedelta(minutes=60),
            )
        logger.info(f"[Rank {dist.get_rank()}] initialized.")
        is_rank_zero = dist.get_rank() == 0
        num_devices = dist.get_world_size()
    else:
        local_rank = config.device
        is_rank_zero = True
        num_devices = 1

    # compute the correct number of gradient accumulation steps
    assert config.global_batch_size % num_devices == 0
    accumulate_grad_steps = (
        config.global_batch_size // num_devices
    )
    logger.info(f"Global batch size: {config.global_batch_size}")
    logger.info(f"Num devices: {num_devices}")

    # Synchronize run_dir across all ranks
    if is_distributed:
        if is_rank_zero:
            run_dir_list = [config.run_dir]
        else:
            run_dir_list = [None]
        dist.broadcast_object_list(run_dir_list, src=0)
        config.run_dir = run_dir_list[0]

    logger.info(f"Train outputs will be saved to {config.run_dir}")
    output_mountpoint = _get_mountpoint(config.run_dir)

    tokenizer = config.tokenizer_cfg.instantiate()

    t0 = time.time()
    dataset = config.dataset.instantiate(tokenizer=tokenizer, seed=config.seed)
    logger.info(
        f"Fininshed loading training dataset from disk, took {(time.time() - t0):.3}s"
    )

    ppl_evals: list[tuple[LossEvalConfig, TrainDataset]] = [
        (ds_config, ds_config.dataset.instantiate(tokenizer=tokenizer, seed=config.seed))
        for ds_config in config.loss_evals
    ]
    logger.info(
        f"Finished loading eval datasets from disk, took {(time.time() - t0):.2}s"
    )

    model = config.model_cfg.instantiate().to(local_rank).to(torch.bfloat16)

    attn_config = build_attn_config(model)

    logger.info(f"Attention configuration used for training: {attn_config}")

    load_start_time = time.time()

    initializer = config.kv_cache_initializer.instantiate()
    full_cache: TrainableCache = initializer.initialize_kv_cache(
        tokenizer=tokenizer, model=model, attn_config=attn_config,
    )
    logger.info("Using dynamic cartridge system")
    if not config.cartridge_sizes:
        raise ValueError("Must specify cartridge_sizes for dynamic cartridges")
    
    cache = DynamicCartridgeCache(attn_config, device=local_rank)
    num_frozen_tokens = initializer.config.num_frozen_tokens

    if config.cartridge_init_strategy == "cart-specific":
        logger.info("Using 'cart-specific' cartridge init strategy: each cartridge initialized from its own text")
        if not config.cart_init_texts_path:
            raise ValueError("cart-specific init needs cart_init_texts_path (JSONL of doc_id -> init text)")

        # Load doc_id -> text mapping from JSONL
        doc_texts = {}
        with open(config.cart_init_texts_path) as f:
            for line in f:
                entry = json.loads(line)
                doc_texts[entry["doc_id"]] = entry["text"]

        # Invert doc_to_cartridge_id to get cart_id -> [doc_ids]
        cart_to_docs = defaultdict(list)
        for doc_id, cart_id in config.dataset.doc_to_cartridge_id.items():
            cart_to_docs[cart_id].append(doc_id)

        padding_strategy = initializer.config.padding_strategy if hasattr(initializer.config, 'padding_strategy') else "none"
        sequence_strategy = initializer.config.sequence_strategy if hasattr(initializer.config, 'sequence_strategy') else "truncate"
        compression_strategy = config.compression_strategy
        logger.info(f"Cartridge init compression_strategy: {compression_strategy}")

        for cartridge_id, num_tokens in config.cartridge_sizes.items():
            num_trainable_tokens = num_tokens - num_frozen_tokens
            if cartridge_id == "system":
                # System cartridge uses the default full_cache (gradient.txt)
                full_cache_size = full_cache.trainable_keys[0].size(2) if full_cache.trainable_keys[0] is not None else 0
                end_idx = num_frozen_tokens + num_trainable_tokens
                if end_idx > full_cache_size:
                    raise ValueError(f"System cartridge requires indices up to {end_idx}, but full_cache only has {full_cache_size} tokens")
                indices = torch.cat([torch.arange(num_frozen_tokens), torch.arange(num_frozen_tokens, end_idx)])
                init_keys = [k[:, :, indices, :] if k is not None else None for k in full_cache.trainable_keys]
                init_values = [v[:, :, indices, :] if v is not None else None for v in full_cache.trainable_values]
                cartridge = create_trainable_cache(
                    config=attn_config, init_keys=init_keys, init_values=init_values,
                    num_frozen_tokens=num_frozen_tokens,
                )
            else:
                # Concatenate texts from all docs mapped to this cartridge
                doc_ids = cart_to_docs.get(cartridge_id, [])
                cart_text = " ".join(doc_texts[d] for d in doc_ids if d in doc_texts)
                if not cart_text:
                    raise ValueError(f"No initialization text found for cartridge '{cartridge_id}' (doc_ids: {doc_ids})")
                cartridge = initialize_single_cartridge_cache(
                    text=cart_text, max_tokens=num_tokens, tokenizer=tokenizer, model=model,
                    attn_config=attn_config, num_frozen_tokens=num_frozen_tokens,
                    sequence_strategy=sequence_strategy, padding_strategy=padding_strategy,
                    compression_strategy=compression_strategy,
                )

            cache.loaded_cartridges[cartridge_id] = cartridge
            # Use actual cartridge size (padded width, see `cart_width`)
            actual_cart_tokens = cartridge.cart_width if cartridge.trainable_keys[0] is not None else num_trainable_tokens
            cache._num_trainable_tokens += actual_cart_tokens

            # Eagerly offload to CPU once we exceed the budget to avoid OOM during init.
            # BudgetManager will re-apply the budget policy after all cartridges are created.
            # Use min(budget, 2) to be conservative: large cartridges can OOM even with a
            # larger budget if all of them are kept on GPU during sequential init.
            resolved_budget_for_init = min(config.cartridge_budget or len(config.cartridge_sizes), 2)
            if len(cache.loaded_cartridges) > resolved_budget_for_init:
                cartridge.to("cpu")

        # Log summary grouped by token size
        _log_cartridge_creation_summary(config.cartridge_sizes)
    else:
        full_cache_size = full_cache.trainable_keys[0].size(2) if full_cache.trainable_keys[0] is not None else 0
        start_idx = num_frozen_tokens
        shared_init = config.cartridge_init_strategy == "shared"
        if shared_init:
            logger.info(f"Using '{config.cartridge_init_strategy}' cartridge init strategy: all cartridges will be initialized from the same first-K tokens")
        # FIXME: remove the BOS (first frozen) from individual cartridges and add a frozen cartridge
        for cartridge_id, num_tokens in config.cartridge_sizes.items():
            num_trainable_tokens = num_tokens - num_frozen_tokens

            if shared_init:
                end_idx = num_frozen_tokens + num_trainable_tokens
            else:
                end_idx = start_idx + num_trainable_tokens

            if end_idx > full_cache_size:
                raise ValueError(f"Cartridge '{cartridge_id}' requires indices up to {end_idx}, but full_cache only has {full_cache_size} tokens")

            indices = torch.cat([torch.arange(num_frozen_tokens), torch.arange(start_idx, end_idx)])
            init_keys = [
                k[:, :, indices, :] if k is not None else None
                for k in full_cache.trainable_keys
            ]
            init_values = [
                v[:, :, indices, :] if v is not None else None
                for v in full_cache.trainable_values
            ]

            cartridge = create_trainable_cache(
                config=attn_config,
                init_keys=init_keys,
                init_values=init_values,
                num_frozen_tokens=num_frozen_tokens
            )

            cache.loaded_cartridges[cartridge_id] = cartridge
            cache._num_trainable_tokens += num_trainable_tokens
            if not shared_init:
                start_idx = end_idx

        # Log summary grouped by token size
        strategy = "shared" if shared_init else "sequential"
        _log_cartridge_creation_summary(config.cartridge_sizes, extra=f"({strategy} init)")
    
    cache._rebuild_seq_ids()

    # Free the initialization cache — individual cartridges have been created from it.
    del full_cache
    torch.cuda.empty_cache()

    # KV-AXIS FREEZE. Applied once over the finished set, before the optimizer is constructed so that
    # Adam never allocates state for the frozen side.
    if config.trainable_kv != "both":
        for _cid, _cart in cache.loaded_cartridges.items():
            _cart.freeze_kv_axis(config.trainable_kv)
        logger.info(
            f"kv axis freeze applied to {len(cache.loaded_cartridges)} cartridges: "
            f"training {config.trainable_kv} only"
        )

    total_trainable = sum(p.numel() for p in cache.parameters() if p.requires_grad)
    logger.info(f"Total trainable parameters in cache: {total_trainable}")

    logger.info(
        f"Done loading trainable cache, time: {(time.time() - load_start_time):.2f}s"
    )

    # For custom prefix tuning, freeze the model params and train only the cache
    for param in model.parameters():
        param.requires_grad = False

    # Enable gradient checkpointing to reduce activation memory.
    # This recomputes intermediate activations during backward instead of
    # storing them (more compute, less activation memory).
    if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        logger.info("Gradient checkpointing enabled")

    # Compile the model for faster forward/backward via kernel fusion.
    # Requires PyTorch >= 2.7 for FlexAttention compile support.
    # Only compile the MLP blocks — attention uses dynamic cartridge masks
    # that cause repeated recompilation if the full model is compiled.
    if config.torch_compile:
        try:
            import torch._inductor.config as inductor_config
            inductor_config.max_autotune_gemm_backends = "ATEN,TRITON"
            compiled_count = 0
            for layer in model.model.layers:
                layer.mlp = torch.compile(layer.mlp)
                compiled_count += 1
            logger.info(f"Compiled {compiled_count} MLP blocks with torch.compile")
        except Exception as e:
            logger.warning(f"torch.compile failed: {e}. Continuing without compilation.")

    # Move only the first `budget` cartridges to GPU; the BudgetManager
    # will handle the rest (keeping them on CPU with pinned memory).
    # We do NOT call `cache.to(local_rank)` here because that would move
    # all cartridges to GPU at once, causing OOM with large cartridge counts.

    # --- BudgetManager: always created, defaults to all-on-GPU when budget is None ---
    resolved_budget = config.cartridge_budget or len(config.cartridge_sizes)
    budget_manager = BudgetManager(
        budget=resolved_budget,
        cache=cache,
        device=local_rank,
        empty_cache_interval=config.empty_cache_interval,
        budget_cart_tokens=config.budget_cart_tokens,
        fp32_optimizer=config.fp32_optimizer,
        offload_optimizer_state=config.offload_optimizer_state,
        offload_dir=config.offload_dir,
        run_id=str(config.run_dir),  # keeps concurrent runs' offloaded Adam state apart
        per_cartridge_warmup_steps=config.per_cartridge_warmup_steps,
        prioritize_least_trained=config.prioritize_least_trained,
    )
    logger.info(
        f"BudgetManager created: budget={resolved_budget}, "
        f"gpu={budget_manager.num_gpu_cartridges}, "
        f"cpu={budget_manager.num_cpu_cartridges}, "
        f"total={budget_manager.num_gpu_cartridges + budget_manager.num_cpu_cartridges}"
    )

    # Convert GPU-resident cartridge parameters to fp32 for optimizer stability.
    # CPU-resident cartridges stay in bf16 to save memory; BudgetManager handles
    # bf16→fp32 on swap-in and fp32→bf16 on swap-out.
    if config.fp32_optimizer:
        for cartridge in budget_manager.gpu_pool.values():
            for p in cartridge.parameters():
                p.data = p.data.float()
        logger.info(
            f"Converted {len(budget_manager.gpu_pool)} GPU-resident cartridge "
            f"parameters to fp32 for optimizer stability"
        )

    # The per-cartridge backward path reassigns requires_grad by parameter index, which would re-enable
    # the frozen side of a KV freeze, so the combination is refused rather than silently trained.
    if config.trainable_kv != "both" and config.enable_per_cartridge_backward:
        raise ValueError(
            f"trainable_kv='{config.trainable_kv}' is not supported with enable_per_cartridge_backward=True: "
            f"that path reassigns requires_grad by parameter index. Set one of them back to its default."
        )

    # --- Startup memory usage reporting (Requirement 11.1) ---
    total_cartridges = budget_manager.num_gpu_cartridges + budget_manager.num_cpu_cartridges
    gpu_mem_bytes = sum(
        p.numel() * p.element_size()
        for cartridge in budget_manager.gpu_pool.values()
        for p in cartridge.parameters()
    )
    cpu_mem_bytes = sum(
        p.numel() * p.element_size()
        for state in budget_manager.cpu_store.values()
        for p in state.cartridge.parameters()
    )
    logger.info(
        f"[Budget Config] total_cartridges={total_cartridges}, "
        f"cartridge_budget={resolved_budget}, "
        f"estimated_gpu_memory={gpu_mem_bytes / (1024**2):.1f} MiB "
        f"({gpu_mem_bytes / (1024**3):.2f} GiB), "
        f"estimated_cpu_memory={cpu_mem_bytes / (1024**2):.1f} MiB "
        f"({cpu_mem_bytes / (1024**3):.2f} GiB)"
    )

    wrapped_model = CacheAndModel(cache, model)
    
    # Debug: Check trainable parameters in wrapped_model
    trainable_params = sum(p.numel() for p in wrapped_model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters in wrapped_model before DDP: {trainable_params}")
    logger.info(f"Cache parameters: {sum(p.numel() for p in cache.parameters())}")
    logger.info(f"Cache trainable parameters: {sum(p.numel() for p in cache.parameters() if p.requires_grad)}")

    if is_distributed:

        # When cartridge_budget is set, the BudgetAwareBatchIterator handles
        # batching — no need for the DistributedSampler to shuffle.
        sampler_shuffle = config.cartridge_budget is None
        train_sampler = DistributedSampler(
            dataset,
            shuffle=sampler_shuffle,
            seed=config.seed,
            drop_last=config.cartridge_budget is not None,
        )

        if config.use_fsdp:
            # --- FSDP2 path: shard the frozen base model across ranks ---
            from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
            # Cartridges are NOT FSDP-wrapped; their gradients are synced
            # manually via _sync_cartridge_gradients on the step boundary.
            logger.info("Wrapping base model with FSDP2 (fully_shard)")
            logger.info(f"local_rank: {local_rank}")

            mesh = dist.device_mesh.init_device_mesh("cuda", (dist.get_world_size(),))
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            )

            # Wrap each transformer layer individually so FSDP can overlap
            # all-gather / reduce-scatter with computation.
            for layer in model.model.layers:
                fully_shard(layer, mesh=mesh, mp_policy=mp_policy)

            # Root model: use reshard_after_forward=False so that full
            # parameters remain available during the backward pass.
            # Without this, FSDP frees the unsharded params after forward
            # and the backward through cartridges fails with a
            # "storage of size 0" error.
            fully_shard(
                model, mesh=mesh, mp_policy=mp_policy,
                reshard_after_forward=False,
            )
            logger.info(
                f"FSDP2 wrapping complete: {len(model.model.layers)} layers + root model "
                f"(reshard_after_forward=False). "
                "Cartridges are NOT FSDP-wrapped; gradient sync uses manual all_reduce."
            )
        else:
            # --- No-wrapping path (single-node / model fits per GPU) ---
            # The base model is frozen (no gradients to sync).
            # Cartridge gradients are synced manually via _sync_cartridge_gradients.
            logger.info(
                f"Distributed training: {dist.get_world_size()} ranks, "
                f"local_rank={local_rank}. No DDP/FSDP wrapping — "
                f"frozen model is replicated, cartridge grads synced manually."
            )

        dist.barrier()
    else:
        # SE (04/17): We need to set a seed for the random sampler so that the
        # results are reproducible with or without DDP
        if config.cartridge_budget is not None:
            # Sequential sampler — BudgetAwareBatchIterator handles batching.
            train_sampler = torch.utils.data.SequentialSampler(dataset)
        else:
            train_sampler = torch.utils.data.RandomSampler(
                dataset,
                replacement=False,
                num_samples=None,
                generator=torch.Generator().manual_seed(config.seed),
            )

    # Use dataset's sequence_strategy to determine dataloader configuration
    is_sequence_packed = dataset.config.sequence_strategy != SEQUENCE_STRATEGY_DISABLED
    logger.info(f"Dataset sequence strategy: {dataset.config.sequence_strategy}")

    # When budget-aware batching is active, BudgetAwareBatchIterator handles
    # all batching — the DataLoader is unused.  Skip spawning worker processes
    # to avoid forking 4 COW copies of the main process per rank.
    use_budget_aware = config.cartridge_budget is not None
    dl_num_workers = 0 if use_budget_aware else 4

    if is_sequence_packed:
        # Use sequence packing: dataset handles batching internally
        dataloader = DataLoader(
            dataset,
            sampler=train_sampler,
            batch_size=1,
            collate_fn=lambda x: x[0],
            num_workers=dl_num_workers,
            prefetch_factor=2 if dl_num_workers > 0 else None,
            persistent_workers=dl_num_workers > 0,
        )
    else:
        # Use individual element batching: DataLoader handles batching with dataset's collate_batch
        dataloader = DataLoader(
            dataset,
            sampler=train_sampler,
            batch_size=accumulate_grad_steps,
            collate_fn=dataset.collate_batch,
            num_workers=dl_num_workers,
            prefetch_factor=2 if dl_num_workers > 0 else None,
            persistent_workers=dl_num_workers > 0,
        )

    optimizer = optim.Adam(
        budget_manager.get_all_parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
        fused=True,  # Single-kernel Adam — faster than foreach on GPU
    )

    # Bind optimizer to budget manager so swap_in/swap_out can move Adam state
    # alongside parameters, preventing device mismatches.
    budget_manager.set_optimizer(optimizer)

    # Pre-allocate the persistent gradient sync buffer once, sized by
    # sync_buffer_percentile.  This avoids per-step CUDA allocations that
    # cause memory fragmentation with dynamically-sized cartridges.
    if is_distributed:
        budget_manager.init_sync_buffer(
            dtype=torch.bfloat16,
            percentile=config.sync_buffer_percentile,
        )

    # Initialize counter variables
    # optimizer_step: number of optimizer steps taken, iter_idx: number of loop iterations, epoch_idx: number of epochs completed
    optimizer_step, iter_idx, epoch_idx = 0, 0, 0
    resume_epoch, resume_iter, resume_step = 0, 0, 0
    _resume_validated = False
    accum_loss = 0.0
    accum_num_unmasked_cartridges = 0.0
    accum_cartridge_losses = defaultdict(float)
    accum_swapped_in = 0
    accum_swapped_out = 0
    accum_relevant_cartridges = 0
    accum_filler_cartridges = 0
    nan_skipped_steps = 0

    # Resume from latest checkpoint if requested
    if config.resume:
        latest_step = _find_latest_checkpoint(config.run_dir)
        if latest_step is not None:
            optimizer_step, iter_idx, epoch_idx = _load_training_state(
                config, cache, optimizer, latest_step, device=local_rank,
                budget_manager=budget_manager,
            )
            # A training state is written after its step's optimizer update and before the step
            # counter advances: its optimizer_step is DONE (and iter_idx already counts that step's
            # batches). Continue at the next step, so the checkpointed step is not trained twice.
            optimizer_step += 1
            resume_epoch = epoch_idx
            resume_iter = iter_idx
            resume_step = optimizer_step
        else:
            logger.warning("resume=True but no training_state checkpoint found — starting from scratch")

    logger.info("Starting training")

    # Initialize metric logger (local JSONL + python logging, optional tensorboard)
    tensorboard_log_dir = None
    if config.tensorboard and is_rank_zero:
        # Use parent directory of run_dir for tensorboard logs
        tensorboard_log_dir = str(Path(config.run_dir).parent / "tensorboard")

    run_path = Path(config.run_dir)
    metric_logger = MetricLogger(
        use_tensorboard=config.tensorboard and is_rank_zero,
        tensorboard_log_dir=tensorboard_log_dir,
        # metrics.jsonl / params.json belong to THIS training-NNN, not to the <unique_id>/tensorboard
        # directory every run of the same id shares (and they must be written with --tensorboard false).
        run_dir=str(run_path) if is_rank_zero else None,
        # MLflow (rank 0, only if MLFLOW_TRACKING_URI is set); a resumed run continues the same MLflow run
        mlflow_run_name=f"{run_path.parent.name}/{run_path.name}" if is_rank_zero else None,
        mlflow_run_id_file=str(run_path / "mlflow_run_id") if is_rank_zero else None,
    )

    # Log training parameters
    if is_rank_zero:
        _log_training_parameters(config=config, cache=cache, budget_manager=budget_manager, metric_logger=metric_logger)

        model_stats = {
            "num_model_params": sum(p.numel() for p in wrapped_model.parameters()),
            "num_trainable_params": sum(p.numel() for p in wrapped_model.parameters() if p.requires_grad),
            "num_trainable_tokens": cache._num_trainable_tokens,
            "cache_trainable_params": sum(p.numel() for p in cache.parameters() if p.requires_grad),
        }
        metric_logger.log_metrics(model_stats)
        logger.info(f"Setup logging with model stats: {model_stats}")

    def do_nll_evaluation(use_cache: bool):
        is_rank_zero = (not is_distributed) or (dist.get_rank() == 0)
        all_metrics = {}
        
        for ds_config, dataset in ppl_evals:
            metrics = evaluate_log_likelihood(
                model=wrapped_model,
                cache=cache if use_cache else None,
                eval_dataset=dataset,
                device=local_rank,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
            )
            all_metrics[f"validation/{ds_config.name}/avg_nll"] = metrics["avg_nll"]

        if is_rank_zero and all_metrics:
            metric_logger.log_metrics(all_metrics, step=optimizer_step)
            metrics_str = ", ".join(f"{k}: {v:.4f}" for k, v in all_metrics.items())
            logger.info(f"Evaluation metrics - {metrics_str}")

    if config.lr_scheduler is not None:
        if config.lr_scheduler.max_steps is None:
            total_iters = len(dataloader) * config.epochs
            config.lr_scheduler.max_steps = (total_iters // accumulate_grad_steps) + int(total_iters % accumulate_grad_steps != 0)
            logger.info(f"Auto-computed lr_scheduler.max_steps={config.lr_scheduler.max_steps}")
        lr_scheduler: Scheduler = config.lr_scheduler.instantiate()
    else:
        lr_scheduler = None
    # Disable donated buffer globally to prevent memory corruption during backward.
    torch._functorch.config.donated_buffer = False

    # --- Save step-0 checkpoint (init-only) ---
    # ONLY when this process really is at step 0. A RESUMED attempt holds trained cartridges, and writing
    # them under the `step0` name would destroy the untrained round-trip control.
    if config.save_step_zero and is_rank_zero:
        if optimizer_step > 0:
            logger.warning(
                "save_step_zero=True but this attempt RESUMED at optimizer_step=%d (epoch %d) -- NOT "
                "writing a step0 checkpoint, because the cartridges are trained and would overwrite the "
                "untrained round-trip control. The step0 artefact from the original attempt is kept.",
                optimizer_step, epoch_idx,
            )
        else:
            logger.info("Saving step-0 checkpoint (initialization only, no training)")
            _save_checkpoint(config=config, step_suffix="step0", budget_manager=budget_manager)

    # --- Early exit if skip_training_after_initialization ---
    if config.skip_training_after_initialization:
        logger.info("skip_training_after_initialization=True, exiting without training.")
        # Wait for any pending background checkpoint writes and uploads before exiting.
        _checkpoint_executor.shutdown(wait=True)
        logger.info("All background checkpoint writes complete.")
        if is_distributed:
            dist.barrier()
        metric_logger.close()
        return

    for epoch_idx in range(1, config.epochs + 1):
        if epoch_idx < resume_epoch:
            continue

        if is_distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch_idx)

        # --- Choose batch source ---
        if use_budget_aware:
            from cartridges.datasets import BudgetAwareBatchIterator
            batch_iter = BudgetAwareBatchIterator(
                dataset=dataset,
                budget_manager=budget_manager,
                accumulate_grad_steps=accumulate_grad_steps,
                global_batch_size=config.global_batch_size,
                rank=dist.get_rank() if is_distributed else 0,
                world_size=num_devices,
                seed=config.seed + epoch_idx,
            )

            _budget_step_rng = random.Random(config.seed + epoch_idx)

            def _budget_batch_generator():
                """Yield batches from the current GPU pool.

                Pool rotation is handled by the outer training loop (at the
                optimizer-step boundary) so that ``last_swap`` reflects the
                true optimizer step and the generator doesn't run ahead.
                """
                total_examples = sum(len(v) for v in batch_iter._cid_to_idxs.values())
                num_opt_steps = max(1, total_examples // config.global_batch_size)
                for _ in range(num_opt_steps):
                    active_cids = list(cache.loaded_cartridges.keys())
                    batches = batch_iter.generate_step_batches(active_cids)
                    yield from batches

            batch_source = _budget_batch_generator()
            batch_count = len(batch_iter)  # batches per epoch (same as DataLoader convention)
        else:
            batch_source = dataloader
            batch_count = len(dataloader)

        opt_steps_per_epoch = batch_count // accumulate_grad_steps
        logger.info(
            f"Epoch {epoch_idx}: {opt_steps_per_epoch} opt steps, "
            f"{batch_count} batches/rank ({num_devices} ranks x {accumulate_grad_steps} accum)"
        )
        # Resume: skip the optimizer steps of this epoch that the checkpoint already covers. The
        # position is derived from the restored optimizer_step (not from the saved iteration count,
        # which is cumulative and measured in per-rank batches), so it is also correct when the run
        # resumes on a different number of GPUs. optimizer_step and iter_idx are already restored
        # (iter_idx already counts the skipped batches), so neither is advanced here.
        resume_opt_steps_to_skip = 0
        if epoch_idx == resume_epoch and resume_step:
            resume_opt_steps_to_skip = min(
                max(resume_step - (epoch_idx - 1) * opt_steps_per_epoch, 0), opt_steps_per_epoch
            )
        batches_to_skip = resume_opt_steps_to_skip * accumulate_grad_steps
        if batches_to_skip:
            logger.info(
                f"Resuming at optimizer step {optimizer_step}: skipping {resume_opt_steps_to_skip} "
                f"optimizer steps ({batches_to_skip} batches) in epoch {epoch_idx}"
            )
        batch_iterator = iter(itertools.islice(batch_source, batches_to_skip, None))
        remaining_opt_steps = opt_steps_per_epoch - resume_opt_steps_to_skip

        train_pbar = tqdm(
            range(remaining_opt_steps),
            desc=f"Epoch {epoch_idx}",
            leave=False,
            disable=not is_rank_zero,
        )

        for epoch_opt_step in train_pbar:

            # --- Pool rotation (budget-aware only) ---
            if use_budget_aware and optimizer_step % config.rotate_every_n_steps == 0 and optimizer_step > 0:
                swapped_in, swapped_out = budget_manager.rotate_pool(rng=_budget_step_rng, swap_fraction=config.swap_fraction)
                if swapped_in or swapped_out:
                    logger.debug(
                        f"Pool rotation: in={len(swapped_in)}, out={len(swapped_out)} "
                        f"(gpu={budget_manager.num_gpu_cartridges}, "
                        f"cpu={budget_manager.num_cpu_cartridges})"
                    )
                accum_swapped_in += len(swapped_in)
                accum_swapped_out += len(swapped_out)
                budget_manager._last_rotation_step = optimizer_step

            # --- Accumulation loop: accumulate_grad_steps forward/backward passes ---
            accum_loss = 0.0
            last_loss = None
            _do_profile_step = config.profile_batches > 0 and iter_idx < config.profile_batches + accumulate_grad_steps and is_rank_zero

            for accum_idx in range(accumulate_grad_steps):
                try:
                    batch = next(batch_iterator)
                except StopIteration:
                    break

                _do_profile = config.profile_batches > 0 and iter_idx < config.profile_batches and is_rank_zero
                _t_overhead = _t_mask = _t_fwd = _t_logprob = _t_bwd = 0.0
                if _do_profile:
                    _t_batch_start = time.time()

                relevant_cids = {
                    d["trainable_cartridge_id"]
                    for elem_meta in batch.metadata
                    for d in elem_meta
                    if "trainable_cartridge_id" in d
                }
                num_relevant = len(relevant_cids)
                num_filler = budget_manager.num_gpu_cartridges - num_relevant
                if "system" in budget_manager.gpu_pool and "system" not in relevant_cids:
                    num_filler -= 1
                accum_relevant_cartridges += num_relevant
                accum_filler_cartridges += max(num_filler, 0)

                # Prepare cartridge masking
                if _do_profile:
                    _t_mask_start = time.time()
                masking_ids_list = _prepare_dynamic_cartridge_masking(
                    cache=cache, batch=batch,
                    isolation_probability=config.isolation_probability,
                    min_active_cartridges=config.min_active_cartridges,
                    max_active_cartridges=config.max_active_cartridges,
                    fuse_layout=config.fuse_layout,
                )
                masking_ids = _convert_masking_ids_to_tensor(masking_ids_list, batch.element_ids, local_rank)
                if _do_profile:
                    _t_mask = time.time() - _t_mask_start
                    _t_overhead = time.time() - _t_batch_start

                # Loss eval on first accum batch of the step
                if (
                    accum_idx == 0
                    and config.loss_eval_every_n_steps is not None
                    and optimizer_step % config.loss_eval_every_n_steps == 0
                ):
                    do_nll_evaluation(use_cache=not config.evaluate_before_training or optimizer_step > 0)
                    torch.cuda.empty_cache()

                _do_profile = config.profile_batches > 0 and iter_idx < config.profile_batches and is_rank_zero
                with contextlib.nullcontext():
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        if _do_profile:
                            torch.cuda.synchronize()
                            _t_fwd_start = time.time()

                        outputs = _perform_forward_pass(
                            wrapped_model, batch, is_sequence_packed, local_rank, masking_ids,
                        )

                        if _do_profile:
                            torch.cuda.synchronize()
                            _t_fwd = time.time() - _t_fwd_start
                            _t_logprob_start = time.time()

                        # Compute log_softmax and loss in fp32 to avoid bf16
                        # precision loss where log_softmax rounds to 0.0 for
                        # peaked logits, producing false-zero loss while
                        # backward still computes non-zero gradients.
                        with torch.amp.autocast(device_type="cuda", enabled=False):
                            topk_pred_logprobs = _calculate_topk_logprobs(outputs, batch, is_sequence_packed, local_rank)
                            topk_logprobs = _get_topk_logprobs(batch, is_sequence_packed, local_rank)
                            ce_by_token = (
                                -topk_logprobs.exp()
                                * topk_pred_logprobs
                            )

                        if _do_profile:
                            torch.cuda.synchronize()
                            _t_logprob = time.time() - _t_logprob_start

                    if _do_profile:
                        torch.cuda.synchronize()
                        _t_bwd_start = time.time()

                    per_cartridge_losses = None
                    if config.enable_per_cartridge_backward:
                        loss, per_cartridge_losses = _perform_cartridge_backward(
                            ce_by_token=ce_by_token,
                            batch=batch,
                            cache=cache,
                            accumulate_grad_steps=accumulate_grad_steps,
                            verify_isolation=config.verify_gradient_isolation,
                        )
                    else:
                        if len(cache.loaded_cartridges) < 4:
                            per_cartridge_losses = _compute_per_cartridge_losses(
                                ce_by_token=ce_by_token,
                                batch=batch,
                                accumulate_grad_steps=accumulate_grad_steps,
                            )
                            for cid, cart_loss in per_cartridge_losses.items():
                                accum_cartridge_losses[cid] += cart_loss.item()
                        loss = ce_by_token.mean() / accumulate_grad_steps
                        loss.backward()

                    # --- NaN detection: catch the first occurrence ---
                    if torch.isnan(loss) or torch.isinf(loss):
                        _nan_carts = list(cache.loaded_cartridges.keys())
                        _nan_kv_check = {}
                        for _cid in _nan_carts:
                            _cart = cache.loaded_cartridges[_cid]
                            _has_nan = any(
                                torch.isnan(t).any() or torch.isinf(t).any()
                                for t in _cart.iter_kv_tensors()
                            )
                            if _has_nan:
                                _nan_kv_check[_cid] = "NaN/Inf in KV"
                        logger.error(
                            f"[NaN detected] step={optimizer_step}, iter={iter_idx}, "
                            f"accum_idx={accum_idx}, loss={loss.item()}, "
                            f"ce_by_token has_nan={torch.isnan(ce_by_token).any().item()}, "
                            f"topk_pred_logprobs has_nan={torch.isnan(topk_pred_logprobs).any().item()}, "
                            f"topk_logprobs has_nan={torch.isnan(topk_logprobs).any().item()}, "
                            f"outputs.logits has_nan={torch.isnan(outputs.logits).any().item()}, "
                            f"loaded_carts={_nan_carts}, "
                            f"carts_with_nan_kv={_nan_kv_check}, "
                            f"last_swap={getattr(budget_manager, '_last_rotation_step', -1)}"
                        )

                    if _do_profile:
                        torch.cuda.synchronize()
                        _t_bwd = time.time() - _t_bwd_start

                if _do_profile:
                    _n_carts = len(cache.loaded_cartridges)
                    _seq_len = batch.input_ids.shape[-1] if hasattr(batch, 'input_ids') else 0
                    logger.info(
                        f"[Profile batch {iter_idx}] overhead={_t_overhead:.3f}s mask={_t_mask:.3f}s "
                        f"fwd={_t_fwd:.3f}s logprob={_t_logprob:.3f}s "
                        f"bwd={_t_bwd:.3f}s "
                        f"total={_t_overhead + _t_fwd + _t_logprob + _t_bwd:.3f}s "
                        f"carts={_n_carts} seq_len={_seq_len}"
                    )

                # Count active cartridges per example
                active_counts = [len(masks) - masks.count(_CARTRIDGE_MASKING_PAD_VALUE) for masks in masking_ids_list]
                accum_num_unmasked_cartridges += sum(active_counts) / len(active_counts)

                accum_loss += loss.detach().item()
                last_loss = loss
                cache.clear()
                iter_idx += 1

            # --- Optimizer step (after all accumulation batches) ---
            _t_sync = 0.0
            _sync_stats = SyncStats()
            if is_distributed:
                _t_sync_start = time.time()
                accum_loss, _sync_stats = _sync_cartridge_gradients(cache, accum_loss, budget_manager)
                _t_sync = time.time() - _t_sync_start
                if _do_profile_step and is_rank_zero:
                    logger.info(f"[Profile step {optimizer_step}] sync={_t_sync:.3f}s")


            grad_norm, lr_stats = budget_manager.optimizer_step_all(
                optimizer=optimizer,
                max_grad_norm=config.max_grad_norm,
                per_cartridge_clip=config.per_cartridge_grad_clip,
            )

            # --- NaN detection after optimizer step ---
            if grad_norm is not None and (math.isnan(grad_norm) or math.isinf(grad_norm)):
                logger.error(
                    f"[NaN grad_norm] step={optimizer_step}, grad_norm={grad_norm}"
                )
            # Check if optimizer produced NaN params (only when grad_norm is suspicious
            # or periodically, to avoid per-step overhead)
            if grad_norm is not None and (math.isnan(grad_norm) or math.isinf(grad_norm) or optimizer_step % 10 == 0):
                _nan_after_step = []
                for _cid, _cart in budget_manager.gpu_pool.items():
                    for _p in _cart.parameters():
                        if torch.isnan(_p.data).any() or torch.isinf(_p.data).any():
                            _nan_after_step.append(_cid)
                            break
                if _nan_after_step:
                    logger.error(
                        f"[NaN params after optimizer step] step={optimizer_step}, "
                        f"carts_with_nan={_nan_after_step}"
                    )

            if lr_scheduler is not None:
                new_lr = lr_scheduler.get_lr(config.lr, optimizer_step)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = new_lr

            # Log first step after resume for validation
            if resume_iter > 0 and not _resume_validated:
                _resume_validated = True
                _log_resume_validation(
                    optimizer_step=optimizer_step,
                    loss=last_loss.detach().item() if last_loss is not None else 0.0,
                    lr=optimizer.param_groups[0]["lr"],
                )

            # Kick async system metrics collection (all ranks must participate)
            metric_logger.kick_system_metrics_collection(optimizer_step)

            # --- Progress bar and logging (rank 0 only) ---
            if is_rank_zero:
                global_examples = (optimizer_step + 1) * accumulate_grad_steps * num_devices * (batch_iter._avg_elem_per_batch if use_budget_aware else 1)
                _sys = metric_logger.get_system_metrics()
                _gpu_mem_pct = _sys.get("system/gpu_memory_used_percentage_avg", 0)
                train_pbar.set_postfix(
                    {
                        "step": f"{optimizer_step}",
                        "loss": f"{accum_loss:.4f}",
                        "ppl": f"{math.exp(accum_loss):.2f}",
                        "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                        "sync": f"{_t_sync:.2f}s",
                        "global_ex": f"{global_examples:,}",
                        "last_swap": f"{getattr(budget_manager, '_last_rotation_step', '-')}",
                        "mem%": f"{_gpu_mem_pct:.0f}",
                    }
                )
                logger.info(
                    f"[Step {epoch_opt_step + 1}/{remaining_opt_steps} | global_step={optimizer_step}] "
                    f"epoch={epoch_idx}, loss={accum_loss:.4f}, "
                    f"ppl={math.exp(accum_loss):.2f}, "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}, "
                    f"global_examples={global_examples:,}, "
                    f"gpu_mem={_gpu_mem_pct:.0f}%"
                )

                avg_num_unmasked_cartridges = accum_num_unmasked_cartridges / accumulate_grad_steps
                avg_relevant = accum_relevant_cartridges / accumulate_grad_steps
                avg_filler = accum_filler_cartridges / accumulate_grad_steps
                log_dict = {
                    "train/loss": accum_loss,
                    "train/perplexity": math.exp(accum_loss),
                    "train/epoch_idx": epoch_idx,
                    "train/optimizer_step": optimizer_step,
                    "train/iter_idx": iter_idx,
                    "cartridges/prompt_cartridges": len(cache.loaded_cartridges),
                    "cartridges/prompt_tokens": cache.num_cartridge_tokens(),
                    "cartridges/padding_tokens": cache._num_padding_tokens,
                    "cartridges/gpu_cartridges": budget_manager.num_gpu_cartridges,
                    "cartridges/cpu_cartridges": budget_manager.num_cpu_cartridges,
                    "cartridges/disk_cartridges": budget_manager.num_disk_cartridges,
                    "cartridges/num_unmasked_cartridges_mean": avg_num_unmasked_cartridges,
                    "cartridges/relevant_cartridges_mean": avg_relevant,
                    "cartridges/filler_cartridges_mean": avg_filler,
                }
                if config.log_per_cartridge_loss:
                    for cid in cache.loaded_cartridges.keys():
                        if cid == "system":
                            continue
                        cart_loss = accum_cartridge_losses.get(cid)
                        log_dict[f"cartridges/cartridge_loss/{cid}"] = cart_loss if cart_loss is not None else 0.0

                log_dict.update({
                    f"optimizer/lr_group{i}": param_group["lr"]
                    for i, param_group in enumerate(optimizer.param_groups)
                })
                if grad_norm is not None:
                    log_dict["optimizer/grad_norm"] = grad_norm
                    if math.isnan(grad_norm) or math.isinf(grad_norm):
                        nan_skipped_steps += 1
                log_dict["optimizer/nan_skipped_steps"] = nan_skipped_steps

                # Per-cartridge effective LR stats
                log_dict["optimizer/lr_effective_avg"] = lr_stats["lr_avg"]
                log_dict["optimizer/lr_effective_min"] = lr_stats["lr_min"]
                log_dict["optimizer/lr_effective_max"] = lr_stats["lr_max"]

                log_dict["rotation/swapped_in"] = accum_swapped_in
                log_dict["rotation/swapped_out"] = accum_swapped_out
                last_swap_step = getattr(budget_manager, '_last_rotation_step', -1)
                if last_swap_step >= 0:
                    log_dict["rotation/last_swap_step"] = last_swap_step

                log_dict["sync/buf_utilization_pct"] = _sync_stats.used_numel / budget_manager.sync_buf.numel() * 100 if budget_manager._sync_buf is not None else 0
                log_dict["sync/num_chunks"] = _sync_stats.num_chunks

                # TRAINING-COST instrumentation. Needed to answer "is training fewer parameters
                # actually cheaper?" with a measurement rather than a parameter count — the forward
                # and backward still run through the whole frozen model either way, so the saving is
                # optimizer state and gradients, not FLOPs. `trainable_params` makes the ratio
                # explicit per run instead of being recomputed by hand from the cart size.
                if torch.cuda.is_available():
                    log_dict["cost/peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                    log_dict["cost/reserved_mem_gb"] = torch.cuda.max_memory_reserved() / 1e9
                # Count over EVERY trainable cartridge, not just the GPU-resident ones: with
                # `cartridge_budget < num_cartridges` the rest live on CPU, and counting only the
                # pool under-reports exactly the ratio this instrumentation exists to measure.
                _all_carts = list(budget_manager._gpu_pool.values()) + [
                    e.cartridge for e in getattr(budget_manager, "_cpu_store", {}).values()
                ]
                log_dict["cost/trainable_params"] = sum(
                    c.num_effective_trainable_params()
                    for c in _all_carts
                    if hasattr(c, "num_effective_trainable_params")
                )

                metric_logger.log_metrics(log_dict, step=optimizer_step, log_system_metrics=True)

            # --- Checkpoint save ---
            if (
                config.save_every_n_steps is not None
                and optimizer_step > 0
                and optimizer_step >= resume_step  # resume_step is the first step after the checkpoint
                and optimizer_step % config.save_every_n_steps == 0
                and is_rank_zero
            ):
                _log_disk_usage(output_mountpoint, f"before save step {optimizer_step}")
                _save_checkpoint(config=config, step_suffix=f"step{optimizer_step}", budget_manager=budget_manager)
                _save_training_state(
                    config=config, optimizer=optimizer,
                    optimizer_step=optimizer_step, iter_idx=iter_idx, epoch_idx=epoch_idx,
                )
                _cleanup_old_checkpoints(config, keep_last_n=config.keep_last_n_states)
                _log_disk_usage(output_mountpoint, f"after save step {optimizer_step}")

            optimizer_step += 1
            accum_num_unmasked_cartridges = 0.0
            accum_cartridge_losses = defaultdict(float)
            accum_swapped_in = 0
            accum_swapped_out = 0
            accum_relevant_cartridges = 0
            accum_filler_cartridges = 0

    # We do a final evaluation and generation after training.
    # This is also useful for doing evaluation of a pretrained model without training
    if config.loss_eval_every_n_steps is not None:
        do_nll_evaluation(use_cache=True)

    if config.save_after_training and is_rank_zero:
        _log_disk_usage(output_mountpoint, "before save final")
        _save_checkpoint(
            config=config,
            step_suffix="final",
            budget_manager=budget_manager,
        )
        _log_disk_usage(output_mountpoint, "after save final")

    logger.info("Done training waiting for final barrier.")

    # Wait for any pending background checkpoint writes and uploads before exiting.
    _checkpoint_executor.shutdown(wait=True)
    logger.info("All background checkpoint writes complete.")

    # SE (03/21): Careful to synchronize all processes before finishing in case
    # there's another call to `train` in the same process
    # after that will reuse the same process group.
    if is_distributed:
        dist.barrier()

    metric_logger.close()

def _log_training_parameters(
    config: TrainConfig,
    cache: DynamicCartridgeCache,
    budget_manager: BudgetManager,
    metric_logger: MetricLogger
):
    """Prepare structured training parameters, log them into the metrics_logger and into a file."""
    params = config.to_dict()

    if cache is not None:
        params["cache_type"] = type(cache).__name__
        for attr in ["cartridge_id_to_size", "doc_to_cartridge_id"]:
            # Drop the attr from the dataset, and assign it to a top-level argument.
            if (attr_value := params["dataset"].pop(attr, None)) is not None:
                params[attr] = attr_value

        # Use budget_manager to get ALL cartridges (GPU + CPU), not just
        # cache.loaded_cartridges which only has the GPU-resident subset.
        all_cartridges: dict[str, TrainableCache] = {}
        for cid, cartridge in budget_manager.gpu_pool.items():
            all_cartridges[cid] = cartridge
        for cid, state in budget_manager.cpu_store.items():
            all_cartridges[cid] = state.cartridge

        params["num_cartridges"] = len(all_cartridges)
        params["cartridge_sizes"] = {
            cid: cart.num_cartridge_tokens()
            for cid, cart in all_cartridges.items()
        }
        params["total_cartridge_size"] = sum(params["cartridge_sizes"].values())

    # Save structured params (including dataset mappings) to run_dir
    params_path = Path(config.run_dir) / "training_params.json"
    params_path.write_text(json.dumps(params, indent=2, default=str))
    logger.info("Saved training params to %s", params_path)
    flat_params = MetricLogger.flatten_params(
        params,
        exclude_flatten={
            "cartridge_sizes",
            "cartridge_id_to_size",
            "doc_to_cartridge_id",
            "loss_evals",
        },
    )
    metric_logger.log_params(flat_params)



def _sync_cartridge_gradients(
    cache: DynamicCartridgeCache,
    accum_loss: float = 0.0,
    budget_manager: "BudgetManager | None" = None,
) -> tuple[float, SyncStats]:
    """Synchronize gradients for GPU-resident cartridges across ranks.

    Only syncs cartridges currently in the GPU pool — CPU-resident
    cartridges have no gradients and are skipped entirely.  All ranks
    share the same GPU pool (same rotation RNG seed) so the buffer
    layout is consistent.

    Uses a persistent pre-allocated buffer (created once via
    ``budget_manager.init_sync_buffer()``) to avoid CUDA memory fragmentation from
    repeated allocations of varying sizes.  If the current step's
    gradients exceed the buffer, falls back to chunked all_reduce
    using the same persistent buffer — no new CUDA allocations.

    Returns ``(averaged_loss, sync_stats)``.
    """
    if budget_manager is not None:
        gpu_cids = sorted(budget_manager.gpu_pool.keys())
    else:
        gpu_cids = sorted(cache.loaded_cartridges.keys())

    if not gpu_cids:
        return accum_loss, SyncStats()

    rank_device = torch.device(f"cuda:{dist.get_rank() % 8}")

    # Gather all GPU-resident trainable params in stable order.
    trainable_params: list[torch.nn.Parameter] = []
    for cid in gpu_cids:
        if budget_manager is not None:
            cart = budget_manager.gpu_pool[cid]
        else:
            cart = cache.loaded_cartridges[cid]
        trainable_params.extend(p for p in cart.parameters() if p.requires_grad)

    if not trainable_params:
        # Still need to sync loss
        loss_buf = torch.tensor([accum_loss], dtype=torch.bfloat16, device=rank_device)
        dist.all_reduce(loss_buf, op=dist.ReduceOp.AVG)
        return loss_buf.item(), SyncStats()

    total_numel = sum(p.numel() for p in trainable_params)
    dtype = trainable_params[0].dtype
    # +1 for the loss scalar piggybacked onto the gradient data.
    needed = total_numel + 1

    # --- Persistent buffer: must be pre-allocated via budget_manager.init_sync_buffer() ---
    buf = budget_manager.sync_buf
    buf_size = buf.numel()

    _t0 = time.time()

    if needed <= buf_size:
        # --- Fast path: everything fits in one all_reduce ---
        # Pack grads into buffer
        buf[:needed].zero_()
        offset = 0
        for param in trainable_params:
            n = param.numel()
            if param.grad is not None:
                buf[offset:offset + n].copy_(param.grad.view(-1))
            offset += n
        buf[total_numel] = accum_loss

        dist.all_reduce(buf[:needed], op=dist.ReduceOp.AVG)

        # Scatter back averaged gradients.
        # PyTorch 2.4+ enforces that param.grad must match param's grad_dtype
        # (defaults to param.dtype).  When the optimizer keeps master weights in
        # fp32, grad_dtype may be float32 even though the param data is bf16.
        # We respect whatever dtype the param expects for its gradient.
        offset = 0
        for param in trainable_params:
            n = param.numel()
            grad_chunk = buf[offset:offset + n].reshape(param.data.shape)
            expected_dtype = getattr(param, 'grad_dtype', None) or param.dtype
            if param.grad is None:
                param.grad = grad_chunk.to(expected_dtype).clone()
            else:
                param.grad.copy_(grad_chunk)
            offset += n
        avg_loss = buf[total_numel].item()
    else:
        # --- Chunked path: reuse the persistent buffer as a fixed-size chunk ---
        # Flatten all grads + loss into a contiguous CPU-pinned staging area
        # would defeat the purpose, so instead we iterate over the param list
        # in chunks that fit the buffer.
        _overflow_count = getattr(_sync_cartridge_gradients, '_overflow_count', 0)
        if _overflow_count < 3 and dist.get_rank() == 0:
            logger.warning(
                f"[Gradient sync] Overflow: need {needed:,} elements but buffer has {buf_size:,}. "
                f"Using chunked all_reduce ({math.ceil(needed / buf_size)} chunks). "
                f"Consider raising sync_buffer_percentile in TrainConfig."
            )
        _sync_cartridge_gradients._overflow_count = _overflow_count + 1

        # Build a flat view of all grad data + loss for chunked iteration.
        # We process buf_size elements at a time through the persistent buffer.
        # To avoid allocating a full flat tensor, we iterate param-by-param.
        param_idx = 0
        param_inner_offset = 0  # offset within current param's flattened grad

        # Append a virtual "loss param" at the end.
        loss_tensor = torch.tensor([accum_loss], dtype=dtype, device=rank_device)
        extended_params = list(trainable_params) + [None]  # None = loss sentinel
        extended_numels = [p.numel() for p in trainable_params] + [1]

        # We need to scatter results back, so track chunk boundaries.
        chunk_start = 0
        while chunk_start < needed:
            chunk_end = min(chunk_start + buf_size, needed)
            chunk_len = chunk_end - chunk_start
            buf[:chunk_len].zero_()

            # Fill this chunk from params.
            buf_offset = 0
            pi = param_idx
            pi_inner = param_inner_offset
            while buf_offset < chunk_len and pi < len(extended_params):
                p = extended_params[pi]
                n = extended_numels[pi]
                remaining_in_param = n - pi_inner
                remaining_in_chunk = chunk_len - buf_offset
                copy_len = min(remaining_in_param, remaining_in_chunk)

                if p is None:  # loss sentinel
                    buf[buf_offset:buf_offset + copy_len].copy_(loss_tensor[pi_inner:pi_inner + copy_len])
                elif p.grad is not None:
                    buf[buf_offset:buf_offset + copy_len].copy_(
                        p.grad.view(-1)[pi_inner:pi_inner + copy_len]
                    )
                # else: stays zero (no grad)

                buf_offset += copy_len
                pi_inner += copy_len
                if pi_inner >= n:
                    pi += 1
                    pi_inner = 0

            dist.all_reduce(buf[:chunk_len], op=dist.ReduceOp.AVG)

            # Scatter back from this chunk.
            buf_offset = 0
            while buf_offset < chunk_len and param_idx < len(extended_params):
                p = extended_params[param_idx]
                n = extended_numels[param_idx]
                remaining_in_param = n - param_inner_offset
                remaining_in_chunk = chunk_len - buf_offset
                copy_len = min(remaining_in_param, remaining_in_chunk)

                if p is None:  # loss sentinel
                    loss_tensor[param_inner_offset:param_inner_offset + copy_len].copy_(
                        buf[buf_offset:buf_offset + copy_len]
                    )
                else:
                    # Respect param's expected grad_dtype (may be fp32 if
                    # optimizer keeps master weights).
                    expected_dtype = getattr(p, 'grad_dtype', None) or p.dtype
                    if p.grad is None:
                        p.grad = torch.zeros(p.data.shape, dtype=expected_dtype, device=p.data.device)
                    p.grad.view(-1)[param_inner_offset:param_inner_offset + copy_len].copy_(
                        buf[buf_offset:buf_offset + copy_len]
                    )

                buf_offset += copy_len
                param_inner_offset += copy_len
                if param_inner_offset >= n:
                    param_idx += 1
                    param_inner_offset = 0

            chunk_start = chunk_end

        avg_loss = loss_tensor.item()

    torch.cuda.synchronize(rank_device)
    _t_ar = time.time() - _t0

    # Log on first few calls.
    _call_count = getattr(_sync_cartridge_gradients, '_call_count', 0)
    if _call_count < 3 and dist.get_rank() == 0:
        _used_gib = needed * 2 / 1024**3
        _buf_gib = buf_size * 2 / 1024**3
        _n_chunks = math.ceil(needed / buf_size)
        _bw = _used_gib / _t_ar if _t_ar > 0 else 0
        logger.info(
            f"[Gradient sync] {len(gpu_cids)} GPU carts, "
            f"used={_used_gib:.1f} GiB / buf={_buf_gib:.1f} GiB, "
            f"chunks={_n_chunks}, "
            f"all_reduce={_t_ar:.3f}s, bw={_bw:.1f} GiB/s"
        )
    _sync_cartridge_gradients._call_count = _call_count + 1

    stats = SyncStats(
        used_numel=needed,
        num_chunks=math.ceil(needed / buf_size),
    )
    return avg_loss, stats



def _perform_forward_pass(wrapped_model, batch, is_sequence_packed: bool, local_rank, masking_ids):
    """Perform forward pass with appropriate parameters based on sequence packing strategy."""
    torch.compiler.cudagraph_mark_step_begin()
    if is_sequence_packed:
        return wrapped_model(
            input_ids=batch.input_ids.to(local_rank),
            seq_ids=batch.element_ids.to(local_rank),
            position_ids=batch.position_ids.to(local_rank),
            masking_ids=masking_ids,
            mode="train",
        )
    else:
        return wrapped_model(
            input_ids=batch["input_ids"].to(local_rank),
            masking_ids=masking_ids,
            mode="train",
        )


def _calculate_topk_logprobs(outputs, batch, is_sequence_packed: bool, local_rank):
    """Calculate top-k predicted log probabilities.
    
    Computes log_softmax in fp32 at only the gathered positions to avoid
    bf16 precision loss where peaked distributions round to 0.0 in log-space,
    without materializing a full fp32 logits copy.
    """
    logits = outputs.logits
    if is_sequence_packed:
        # Gather the logits at target positions first (small), then fp32 log_softmax
        target_idxs = batch.topk_token_idxs.to(local_rank) - 1
        target_ids = batch.topk_token_ids.to(local_rank)
        # We need full vocab at target positions for log_softmax
        target_logits = logits[0, target_idxs, :].float()  # [num_targets, vocab]
        log_probs = F.log_softmax(target_logits, dim=-1)
        return log_probs[torch.arange(len(target_ids), device=target_ids.device), target_ids]
    else:
        batch_size = batch["input_ids"].size(0)
        all_topk_pred_logprobs = []

        topk_token_idxs = batch["topk_token_idxs"].to(local_rank)
        topk_token_ids = batch["topk_token_ids"].to(local_rank)
        seq_lengths = batch["seq_lengths"]

        start_idx = 0
        for batch_idx in range(batch_size):
            end_idx = start_idx + seq_lengths[batch_idx]
            seq_topk_idxs = topk_token_idxs[start_idx:end_idx] - 1
            seq_topk_ids = topk_token_ids[start_idx:end_idx]

            target_logits = logits[batch_idx, seq_topk_idxs, :].float()
            log_probs = F.log_softmax(target_logits, dim=-1)
            seq_pred_logprobs = log_probs[torch.arange(len(seq_topk_ids), device=seq_topk_ids.device), seq_topk_ids]
            all_topk_pred_logprobs.append(seq_pred_logprobs)
            start_idx = end_idx

        return torch.cat(all_topk_pred_logprobs)


def _get_topk_logprobs(batch, is_sequence_packed: bool, local_rank):
    """Get the ground truth top-k log probabilities from batch."""
    if is_sequence_packed:
        return batch.topk_logprobs.to(local_rank)
    else:
        return batch["topk_logprobs"].to(local_rank)


def _convert_masking_ids_to_tensor(
    masking_ids_list: list[list[int]],
    element_ids: torch.Tensor,
    device,
) -> torch.Tensor:
    """Convert per-element masking_ids to a per-token padded tensor.

    Builds the tensor on CPU then moves once to GPU to avoid per-element
    GPU kernel launches.
    """
    max_masks = max(len(m) for m in masking_ids_list)

    # Build per-element padded tensor on CPU.
    n_elems = len(masking_ids_list)
    elem_masks = torch.full(
        (n_elems, max_masks), _CARTRIDGE_MASKING_PAD_VALUE, dtype=torch.long
    )
    for i, masks in enumerate(masking_ids_list):
        elem_masks[i, :len(masks)] = torch.tensor(masks, dtype=torch.long)

    # Scatter to per-token via element_ids indexing (single GPU op).
    elem_ids_cpu = element_ids.cpu() if element_ids.is_cuda else element_ids
    masking_tensor = elem_masks[elem_ids_cpu].to(device)
    return masking_tensor


# ---- Learning rate scheduler code ----
#
class Scheduler(metaclass=ABCMeta):
    class Config(ObjectConfig):
        _pass_as_config = True

        # This maximum number of steps is used to calculate the schedule, it is not
        # used to limit the number of steps that training runs for. Once the steps
        # exceed this, the schedule will simply use the final learning rate.
        max_steps: Optional[int]

        # The starting point for the warmup
        warmup_min_lr: Optional[float] = 5e-3

        # Number of steps to linearly ramp lr from warmup_min_lr to initial_lr
        warmup_steps: int

        # Final lr as a fraction of initial_lr (lr decays to initial_lr * alpha_f)
        alpha_f: float = 0.1

    def __init__(self, config: Config):
        self.config = config

    def _linear_warmup(self, initial_lr: float, step: int, warmup_steps: int = 2000) -> float:
        warmup_min_lr = self.config.warmup_min_lr if self.config.warmup_min_lr is not None else initial_lr * 0.10
        assert 0 <= warmup_min_lr < initial_lr
        return warmup_min_lr + (initial_lr - warmup_min_lr) * min(step, warmup_steps) / warmup_steps

    @abstractmethod
    def _interpolate(self, initial_lr: float, eta_min: float, step: int, max_steps: int) -> float:
        raise NotImplementedError

    def get_lr(self, initial_lr: float, step: int) -> float:
        max_steps = self.config.max_steps
        eta_min = initial_lr * self.config.alpha_f
        if step < self.config.warmup_steps:
            return self._linear_warmup(initial_lr, step, self.config.warmup_steps)
        elif max_steps is not None and step >= max_steps:
            return eta_min
        else:
            decay_step = step - self.config.warmup_steps
            decay_max = max_steps - self.config.warmup_steps if max_steps is not None else decay_step + 1
            return self._interpolate(initial_lr, eta_min, decay_step, decay_max)


@dataclass
class CosWithWarmup(Scheduler):

    class Config(Scheduler.Config):
        pass

    def __init__(self, config: Config):
        self.config = config

    def _interpolate(self, initial_lr: float, eta_min: float, step: int, max_steps: int) -> float:
        return eta_min + (initial_lr - eta_min) * (1 + cos(pi * step / max_steps)) / 2


@dataclass
class LinearWithWarmup(Scheduler):

    class Config(Scheduler.Config):
        pass

    def __init__(self, config: Config):
        self.config = config

    def _interpolate(self, initial_lr: float, eta_min: float, step: int, max_steps: int) -> float:
        return initial_lr - (initial_lr - eta_min) * (step / max_steps)
