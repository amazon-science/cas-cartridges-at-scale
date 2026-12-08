# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
import torch

from typing import Optional, Union, Literal
from torch.nn.attention.flex_attention import create_block_mask, flex_attention, BlockMask

from cartridges.cache import CARTRIDGE_SEQ_ID, TrainableCache
from cartridges.utils import get_logger

logger = get_logger(__name__)

# Padding value for masking_tensor (must not match any valid seq_id)
# This is used to prepare the masking_ids tensors, some examples might have a different set of active cartridges,
# and that's why we need unify the lengths across examples in the packed batches.
_CARTRIDGE_MASKING_PAD_VALUE = -10_000_000

# SE (07/21): `dynamic=False` is necessary to avoid a "PassManager::run failed" error
# when interacting with torch.amp.autocast during training. This is okay since we pack
# all sequences to the same length during training.
# SE (07/22): The `mode="max-autotune-no-cudagraphs"` gives a ~2x speedup on 
# backward running on a single A100.
flex_attention_train = torch.compile(flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")

# # SE (07/25): For generation, we need to use `dynamic=True` to avoid a "PassManager::run failed" error
flex_attention_generate = torch.compile(flex_attention, dynamic=True) 
# Set once compiled generation has failed on this process; generation then runs flex attention eagerly.
_GENERATE_EAGER = False


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)



def _compute_cartridge_mask(
    masking_ids: torch.Tensor,  # [Q_LEN, max_masks]
    kv_seq_ids: torch.Tensor,   # [KV_LEN]
) -> torch.Tensor:
    """Compute cartridge mask using vectorized operations.
    
    Returns: [Q_LEN, KV_LEN] bool tensor where True means q can attend to kv.
    """
    # masking_ids: [Q_LEN, max_masks], kv_seq_ids: [KV_LEN]
    # Compare each (q, mask_slot) with each kv position: [Q_LEN, max_masks, KV_LEN]
    matches = masking_ids.unsqueeze(-1) == kv_seq_ids.unsqueeze(0).unsqueeze(0)
    # Reduce over mask_slot dimension: if any mask_id matches, allow attention
    return matches.any(dim=1)  # [Q_LEN, KV_LEN]


@torch.compiler.disable
def create_block_mask_w_cache(
    cache: Optional[TrainableCache],
    seq_ids: torch.LongTensor,  # [sum(seq_lens)]
    masking_ids: Optional[torch.Tensor],  # [Q_LEN, max_masks] padded tensor or None
    device: torch.device,
):
    cache_len = cache.num_tokens() if cache is not None else 0

    kv_seq_ids = seq_ids
    if cache_len > 0:
        kv_seq_ids = torch.cat([cache.seq_ids(), kv_seq_ids])

    cartridge_mask = None
    if masking_ids is not None:
        cartridge_mask = _compute_cartridge_mask(masking_ids, kv_seq_ids)

    def mask_func(b, _h, q_idx, kv_idx):
        # Causal within same sequence
        mask = (seq_ids[q_idx] == kv_seq_ids[kv_idx]) & (q_idx + cache_len >= kv_idx)

        if cartridge_mask is not None:
            # Training: masking_ids says which cartridge(s) each query may read.
            mask = mask | cartridge_mask[q_idx, kv_idx]
        else:
            # Generation: every query reads the cartridge (its tokens carry CARTRIDGE_SEQ_ID).
            mask = mask | (kv_seq_ids[kv_idx] == CARTRIDGE_SEQ_ID)

        return mask

    block_mask = create_block_mask(
        mask_func, B=1, H=1, Q_LEN=len(seq_ids), KV_LEN=len(kv_seq_ids),
        device=device,
    )
    return block_mask


def flex_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Union[torch.Tensor, "BlockMask"],
    scaling: Optional[float] = None,
    mode: Literal["train", "generate"] = "train",
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:

    if kwargs.get("dropout", 0.0) > 0:
        raise ValueError(
            "`flex_attention` does not support `dropout`. Please use it with inference"
            " only (`model.eval()`) or turn off the attention dropout in the respective config."
        )

    block_mask = None
    if isinstance(attention_mask, BlockMask):
        block_mask = attention_mask

    enable_gqa = True
    num_local_query_heads = query.shape[1]

    # SE (07/25): For grouped-query attention, to work, the `Number of shared query
    # heads sharing the same KV head must be power of 2`
    # When it is not (e.g. 24 query heads over 8 KV heads), we need to repeat
    # the key  and value and turn off GQA. :(
    if not ((num_local_query_heads & (num_local_query_heads - 1)) == 0):
        key = repeat_kv(key, query.shape[1] // key.shape[1])
        value = repeat_kv(value, query.shape[1] // value.shape[1])
        enable_gqa = False

    kernel_options = kwargs.get("kernel_options", None)
    attn = flex_attention_train if mode == "train" else flex_attention_generate

    # SE (07/26): This helps to avoid recompiles, since during prefix tuning, the first
    # layer's query does not require grad.
    if key.requires_grad and not query.requires_grad:
        query.requires_grad = True

    attn_kwargs = dict(
        block_mask=block_mask, enable_gqa=enable_gqa, scale=scaling,
        kernel_options=kernel_options, return_lse=False,
    )
    global _GENERATE_EAGER
    if mode != "train" and _GENERATE_EAGER:
        attn = flex_attention
    try:
        attn_output = attn(query, key, value, **attn_kwargs)
    except Exception as e:  # torch._inductor.exc.InductorError on some decode shapes
        if mode == "train" or attn is flex_attention:
            raise
        logger.warning("Compiled flex attention failed during generation (%s: %.200s); "
                       "falling back to uncompiled flex attention for generation.", type(e).__name__, e)
        _GENERATE_EAGER = True
        attn_output = flex_attention(query, key, value, **attn_kwargs)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output

