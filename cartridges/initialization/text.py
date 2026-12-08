# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from typing import Literal, Optional
import torch
import torch.nn.functional as F

from cartridges.cache import AttnConfig, KVCacheFactory, TrainableCache, create_trainable_cache
from cartridges.initialization.tokenization_utils import MODEL_TO_SYSTEM_PROMPT_TOKENIZER, lookup_model
from cartridges.types import (
    SequenceStrategy, SEQUENCE_STRATEGY_TRUNCATE, SEQUENCE_STRATEGY_DISABLED,
    CompressionStrategy, COMPRESSION_TRUNCATE, COMPRESSION_MEAN_POOL,
    COMPRESSION_MAX_POOL, COMPRESSION_TOPK_NORM, COMPRESSION_SLIDING_WINDOW,
)
from cartridges.utils import get_logger

logger = get_logger(__name__)

PaddingStrategy = Literal["none", "zero", "repeat"]


DEFAULT_TEXT_SOURCE = str(
    Path(__file__).resolve().parent / "data" / "gradient.txt"
)


class KVFromText(KVCacheFactory):
    class Config(KVCacheFactory.Config):
        max_tokens: Optional[int]
        text_source: str = DEFAULT_TEXT_SOURCE
        sequence_strategy: SequenceStrategy = SEQUENCE_STRATEGY_TRUNCATE
        system_prompt_template: Optional[str] = "{text}"
        padding_strategy: PaddingStrategy = "none"
        compression_strategy: CompressionStrategy = COMPRESSION_TRUNCATE

    def initialize_kv_cache(
        self,
        tokenizer,
        model,
        attn_config: AttnConfig,
    ) -> TrainableCache:
        content = Path(self.config.text_source).read_text()
        if self.config.system_prompt_template is not None:
            content = self.config.system_prompt_template.format(text=content)

        return initialize_single_cartridge_cache(
            text=content,
            max_tokens=self.config.max_tokens,
            tokenizer=tokenizer,
            model=model,
            attn_config=attn_config,
            num_frozen_tokens=self.config.num_frozen_tokens,
            sequence_strategy=self.config.sequence_strategy,
            padding_strategy=self.config.padding_strategy,
            compression_strategy=self.config.compression_strategy,
        )

def _pad_kv(
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    target_tokens: int,
    strategy: PaddingStrategy,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Pad KV cache tensors along the token dimension to reach target_tokens."""
    def _pad_tensor(t: torch.Tensor) -> torch.Tensor:
        actual = t.shape[2]
        if actual >= target_tokens:
            return t[:, :, :target_tokens, :]
        if strategy == "zero":
            pad = torch.zeros(
                t.shape[0], t.shape[1], target_tokens - actual, t.shape[3],
                dtype=t.dtype, device=t.device,
            )
            return torch.cat([t, pad], dim=2)
        # strategy == "repeat"
        repeats = (target_tokens + actual - 1) // actual
        return t.repeat(1, 1, repeats, 1)[:, :, :target_tokens, :]

    return [_pad_tensor(k) for k in keys], [_pad_tensor(v) for v in values]


def _compress_kv(
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    target_tokens: int,
    strategy: CompressionStrategy,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compress KV cache tensors along the token dimension to reach target_tokens.

    Each tensor has shape (1, n_heads, num_tokens, head_dim).
    """
    actual = keys[0].shape[2]
    if actual <= target_tokens:
        return keys, values

    if strategy == COMPRESSION_TRUNCATE:
        return (
            [k[:, :, :target_tokens, :] for k in keys],
            [v[:, :, :target_tokens, :] for v in values],
        )

    if strategy == COMPRESSION_MEAN_POOL:
        # Reshape into target_tokens groups and average each group
        def _mean_pool(t: torch.Tensor) -> torch.Tensor:
            # t: (1, H, S, D)
            S = t.shape[2]
            # Use adaptive_avg_pool1d: expects (N, C, L)
            flat = t.squeeze(0).reshape(-1, S)  # (H*D, S)
            pooled = F.adaptive_avg_pool1d(flat, target_tokens)  # (H*D, target)
            return pooled.reshape(t.shape[1], t.shape[3], target_tokens).permute(0, 2, 1).unsqueeze(0)
            # -> (1, H, target, D)
        return [_mean_pool(k) for k in keys], [_mean_pool(v) for v in values]

    if strategy == COMPRESSION_MAX_POOL:
        def _max_pool(t: torch.Tensor) -> torch.Tensor:
            S = t.shape[2]
            flat = t.squeeze(0).reshape(-1, S)  # (H*D, S)
            pooled = F.adaptive_max_pool1d(flat, target_tokens)
            return pooled.reshape(t.shape[1], t.shape[3], target_tokens).permute(0, 2, 1).unsqueeze(0)
        return [_max_pool(k) for k in keys], [_max_pool(v) for v in values]

    if strategy == COMPRESSION_TOPK_NORM:
        # Score each token by the mean L2 norm of its KV vectors across all layers
        # keys[i]: (1, H, S, D)
        norms = torch.zeros(actual, device=keys[0].device)
        for k, v in zip(keys, values):
            if k is not None:
                # (H, S) norms averaged over heads
                norms += k.squeeze(0).norm(dim=-1).mean(dim=0)
                norms += v.squeeze(0).norm(dim=-1).mean(dim=0)
        _, topk_idx = norms.topk(target_tokens)
        topk_idx, _ = topk_idx.sort()  # preserve original order
        return (
            [k[:, :, topk_idx, :] if k is not None else None for k in keys],
            [v[:, :, topk_idx, :] if v is not None else None for v in values],
        )

    if strategy == COMPRESSION_SLIDING_WINDOW:
        # Slide a window of size target_tokens over the sequence with uniform stride,
        # averaging overlapping positions.
        S = actual
        T = target_tokens
        # Number of windows: enough to cover the full sequence
        n_windows = max(1, (S - T) // (T // 2) + 1) if T < S else 1
        stride = max(1, (S - T) // max(n_windows - 1, 1))

        def _sliding_avg(t: torch.Tensor) -> torch.Tensor:
            # t: (1, H, S, D)
            accum = torch.zeros(1, t.shape[1], T, t.shape[3], dtype=t.dtype, device=t.device)
            counts = torch.zeros(T, dtype=t.dtype, device=t.device)
            for w in range(n_windows):
                start = min(w * stride, S - T)
                window = t[:, :, start:start + T, :]
                accum += window
                counts += 1
            return accum / counts.unsqueeze(0).unsqueeze(0).unsqueeze(-1)

        return [_sliding_avg(k) for k in keys], [_sliding_avg(v) for v in values]

    raise ValueError(f"Unknown compression strategy: {strategy}")

def initialize_single_cartridge_cache(
    text: str,
    max_tokens: int,
    tokenizer,
    model,
    attn_config: AttnConfig,
    num_frozen_tokens: int = 1,
    sequence_strategy: SequenceStrategy = SEQUENCE_STRATEGY_TRUNCATE,
    padding_strategy: PaddingStrategy = "none",
    compression_strategy: CompressionStrategy = COMPRESSION_TRUNCATE,
) -> TrainableCache:
    """Initialize a single cartridge's KV cache from text content.

    Args:
        compression_strategy: How to fit the full document's KV cache into max_tokens.
            - "truncate": tokenize only up to max_tokens (default).
            - "mean_pool": adaptive average pooling of the full KV cache.
            - "max_pool": adaptive max pooling of the full KV cache.
            - "topk_norm": keep the tokens with the highest mean KV L2 norm.
            - "sliding_window": average overlapping sliding windows over the full cache.
        padding_strategy: "none", "zero" or "repeat" to pad a cache shorter than max_tokens.
    """
    tokenize_fn = lookup_model(MODEL_TO_SYSTEM_PROMPT_TOKENIZER, tokenizer.name_or_path)

    # For non-truncate compression, tokenize the full document so the model sees everything
    tok_max = max_tokens if compression_strategy == COMPRESSION_TRUNCATE else None
    input_ids = tokenize_fn(tokenizer=tokenizer, content=text, max_tokens=tok_max).squeeze(0)

    init_cache = create_trainable_cache(config=attn_config)

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            input_ids = input_ids.to(model.device)
            if sequence_strategy != SEQUENCE_STRATEGY_DISABLED:
                # Standard sequence strategy: use seq_ids and position_ids for sequence packing
                seq_ids = torch.full_like(input_ids, 0, dtype=torch.long)
                position_ids = torch.arange(input_ids.shape[-1], dtype=torch.long).to(model.device)
                model(input_ids=input_ids, seq_ids=seq_ids, position_ids=position_ids,
                      use_cache=True, past_key_values=init_cache, mode="generate")
            else:
                # Disabled sequence strategy: add batch dimension and don't use seq_ids/position_ids
                model(input_ids=input_ids.unsqueeze(0), use_cache=True,
                      past_key_values=init_cache, mode="generate")

        init_keys = init_cache._keys
        init_values = init_cache._values

        # Compress the full KV cache down to max_tokens
        if compression_strategy != COMPRESSION_TRUNCATE:
            actual_tokens = init_keys[0].shape[2]
            if actual_tokens > max_tokens:
                logger.info(
                    f"Compressing KV cache from {actual_tokens} to {max_tokens} tokens "
                    f"using strategy '{compression_strategy}'"
                )
                init_keys, init_values = _compress_kv(
                    init_keys, init_values, max_tokens, compression_strategy,
                )

        # The number of real tokens is the length of the (possibly compressed) cache
        num_real_tokens = init_keys[0].shape[2]

        if padding_strategy != "none":
            if num_real_tokens < max_tokens:
                logger.info(f"Text produced {num_real_tokens} tokens, padding to {max_tokens} using strategy '{padding_strategy}'")
                init_keys, init_values = _pad_kv(init_keys, init_values, max_tokens, padding_strategy)

        cache = create_trainable_cache(
            config=attn_config,
            init_keys=init_keys,
            init_values=init_values,
            num_frozen_tokens=num_frozen_tokens,
        )
        cache._num_real_tokens = num_real_tokens
        return cache
