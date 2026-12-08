# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""RoPE initialisation and tied-weight declarations that work across transformers 4.x and 5.x.

transformers 5 removed the "default" entry from ``ROPE_INIT_FUNCTIONS`` (plain RoPE is now computed
inside each model). The model files here still look RoPE types up by name, so plain RoPE is provided
locally; every other type ("linear", "dynamic", "yarn", "llama3", ...) is taken from transformers.
"""
import torch
import transformers
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

TRANSFORMERS_V5 = int(transformers.__version__.split(".")[0]) >= 5

# transformers 5 declares tied weights as {target: source}; 4.x as a list of targets.
TIED_LM_HEAD = {"lm_head.weight": "model.embed_tokens.weight"} if TRANSFORMERS_V5 else ["lm_head.weight"]


def _rope_theta(config) -> float:
    theta = getattr(config, "rope_theta", None)
    if theta is None:
        theta = (getattr(config, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
    return float(theta)


def compute_default_rope_parameters(config, device=None, seq_len=None, **kwargs):
    """Plain RoPE inverse frequencies (same math as transformers 4.x's default)."""
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    base = _rope_theta(config)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0


def get_rope_init_fn(rope_type: str):
    if rope_type == "default":
        return ROPE_INIT_FUNCTIONS.get("default", compute_default_rope_parameters)
    return ROPE_INIT_FUNCTIONS[rope_type]
