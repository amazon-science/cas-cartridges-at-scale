# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import os

import torch
import torch.amp
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from pydrantic import BaseConfig
from transformers.modeling_utils import PreTrainedModel

from cartridges.cache import TrainableCache
from cartridges.dynamic_cache import DynamicCartridgeCache
from cartridges.datasets import (
    DatasetBatch,
    LossEvalDataset,
    TrainDataset,
)
from cartridges.utils import get_logger

logger = get_logger(__name__)


class LossEvalConfig(BaseConfig):
    dataset: LossEvalDataset.Config | TrainDataset.Config
    # Name of this eval set; used in log lines and as the metric key prefix.
    name: str

def compute_log_likelihood_from_ids(
    model: PreTrainedModel,
    cache: TrainableCache | DynamicCartridgeCache | None,
    input_ids: torch.Tensor,
    seq_ids: torch.Tensor,
    position_ids: torch.Tensor,
    pad_token_id: int,
    device: str = "cuda"
) -> dict[str, float]:
    """Compute log likelihood from pre-tokenized input_ids, ignoring padding tokens."""
    model.eval()
    
    if isinstance(cache, DynamicCartridgeCache):
        # Use all loaded cartridges for evaluation
        masking_ids = list(cache.cid_to_seqid.values())
        masking_ids_tensor = torch.tensor([masking_ids] * len(input_ids), dtype=torch.long, device=device)
        # Adjust position_ids for all active cartridges
        num_catrdige_tokens = sum(c.num_cartridge_tokens() for c in cache.loaded_cartridges.values())
        
    elif cache is not None:
        masking_ids_tensor = torch.full((len(input_ids), 1), -1, dtype=torch.long, device=device)
        num_catrdige_tokens = cache.num_cartridge_tokens()
    else:
        masking_ids_tensor = None
        num_catrdige_tokens = 0

    position_ids = position_ids + num_catrdige_tokens
    
    with torch.no_grad():
        torch.compiler.cudagraph_mark_step_begin()
        outputs = model(
            input_ids=input_ids,
            seq_ids=seq_ids,
            position_ids=position_ids,
            past_key_values=cache,
            masking_ids=masking_ids_tensor,
            use_cache=cache is not None,
            mode="train",
        )
    
    if outputs.logits.dim() == 3:
        logits = outputs.logits[0, :-1, :]
        targets = input_ids[1:]
    else:
        logits = outputs.logits[:-1, :]
        targets = input_ids[1:]
    
    # Create mask for non-padding tokens
    non_pad_mask = targets != pad_token_id
    
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    token_log_probs = log_probs[torch.arange(len(targets)), targets]
    
    # Apply mask to exclude padding tokens
    masked_token_log_probs = token_log_probs[non_pad_mask]
    
    total_log_likelihood = masked_token_log_probs.sum().item()
    avg_log_likelihood = masked_token_log_probs.mean().item()
    perplexity = torch.exp(-masked_token_log_probs.mean()).item()
    
    return {
        "total_nll": -total_log_likelihood,
        "avg_nll": -avg_log_likelihood,
        "perplexity": perplexity,
        "num_tokens": non_pad_mask.sum().item(),
    }


def evaluate_log_likelihood(
    model,
    cache: TrainableCache | DynamicCartridgeCache | None,
    eval_dataset: LossEvalDataset,
    device: str,
    pad_token_id: int,
) -> dict[str, float]:
    """Evaluate log likelihood of sequences and return metrics."""
    is_ddp = "LOCAL_RANK" in os.environ

    if is_ddp:
        unwrapped_model = model.module.model if hasattr(model, "module") else model.model
    else:
        unwrapped_model = model.model if hasattr(model, "model") else model

    sampler = DistributedSampler(eval_dataset) if is_ddp else None
    dataloader = DataLoader(
        eval_dataset,
        sampler=sampler,
        batch_size=1,
        collate_fn=lambda x: x[0],
        num_workers=1,
    )

    with torch.no_grad():
        sum_normalized_nll = torch.tensor(0.0, device=device)
        num_samples = torch.tensor(0, device=device)

        for batch in dataloader:
            batch: DatasetBatch
            input_ids = batch.input_ids.squeeze(0).to(device)
            
            metrics = compute_log_likelihood_from_ids(
                model=unwrapped_model,
                cache=cache,
                input_ids=input_ids,
                seq_ids=batch.element_ids.squeeze(0).to(device),
                position_ids=batch.position_ids.squeeze(0).to(device),
                pad_token_id=pad_token_id,
                device=device
            )

            sum_normalized_nll += metrics["avg_nll"] 
            num_samples += 1

            if cache is not None:
                cache.clear()

        if is_ddp:
            dist.all_reduce(sum_normalized_nll, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_samples, op=dist.ReduceOp.SUM)
            dist.barrier()

        avg_nll = (sum_normalized_nll / num_samples).item()
        perplexity = torch.exp(torch.tensor(avg_nll)).item()

    return {
        "avg_nll": avg_nll,
        "perplexity": perplexity,
        "num_samples": num_samples.item()
    }
