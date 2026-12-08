# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from typing import NamedTuple

import torch

class CartridgeConfig(NamedTuple):
    doc_to_cartridge_id: dict[str, str] | None
    cartridge_definitions: dict[str, int]

class CacheAndModel(torch.nn.Module):
    def __init__(self, cache, model):
        super(CacheAndModel, self).__init__()
        self.cache = cache
        self.model = model


    def forward(
        self,
        input_ids: torch.Tensor,
        mode: str,
        seq_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        masking_ids: list | None = None,
        **kwargs,
    ):
        # **kwargs so extra forward arguments (e.g. underscore-prefixed model-specific extras) reach
        # the patched model forward. This wrapper sits between the trainer and the model, so every new
        # forward argument has to be threaded through here too.
        extra_models_args = dict(kwargs)
        if seq_ids is not None:
            extra_models_args["seq_ids"] = seq_ids
        if position_ids is not None:
            extra_models_args["position_ids"] = position_ids
        if masking_ids is not None:
            extra_models_args["masking_ids"] = masking_ids

        out = self.model(
            input_ids=input_ids,
            mode=mode,
            use_cache=True,
            past_key_values=self.cache,
            **extra_models_args
        )

        return out
