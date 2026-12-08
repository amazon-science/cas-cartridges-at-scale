# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from typing import Optional

import torch
from transformers import AutoTokenizer

from cartridges.cache import AttnConfig, KVCacheFactory, TrainableCache
from cartridges.utils import get_logger

logger = get_logger(__name__)


class KVFromPretrained(KVCacheFactory):
    """Initialize a cartridge from a cartridge checkpoint saved on local disk (a `torch.save`
    file written by `TrainableCache.save`, e.g. a previous run's `cache_last.pt`)."""

    class Config(KVCacheFactory.Config):
        path: str
        device: str = "cuda"

    def __init__(self, config: Config):
        self.config = config

    def initialize_kv_cache(
        self,
        tokenizer: Optional[AutoTokenizer] = None,
        model: Optional[torch.nn.Module] = None,
        attn_config: Optional[AttnConfig] = None,
    ) -> TrainableCache:
        logger.info(f"Loading cache from {self.config.path}")
        return TrainableCache.from_pretrained(self.config.path, device=self.config.device)
