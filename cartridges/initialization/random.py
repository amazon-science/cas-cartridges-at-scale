# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0

import torch
from cartridges.cache import AttnConfig, KVCacheFactory, TrainableCache

class KVFromRandomVectors(KVCacheFactory):
    class Config(KVCacheFactory.Config):
        max_tokens: int

    def __init__(self, config: Config):
        self.config = config

    def initialize_kv_cache(
        self,
        tokenizer,
        model,
        attn_config: AttnConfig,
    ) -> TrainableCache:
        rand_vectors = lambda: [
            torch.randn(
                1, attn_config.n_heads, self.config.max_tokens, attn_config.head_dim,
                dtype=torch.bfloat16,
            )
            for _ in range(attn_config.n_layers)
        ]

        return TrainableCache(
            config=attn_config,
            init_keys=rand_vectors(),
            init_values=rand_vectors(),
            num_frozen_tokens=self.config.num_frozen_tokens,
        )
