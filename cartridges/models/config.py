# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from typing import Optional, Type

from pydrantic import BaseConfig
from transformers import PreTrainedModel

from cartridges.utils import get_logger

logger = get_logger(__name__)


class ModelConfig(BaseConfig):
    def instantiate(self):
        raise NotImplementedError("This method should be implemented by the subclass")


class HFModelConfig(ModelConfig):
    """A Hugging Face causal LM, loaded with `model_cls` (default: AutoModelForCausalLM)."""

    pretrained_model_name_or_path: Optional[str] = None
    model_cls: Optional[Type[PreTrainedModel]] = None

    def instantiate(self):
        if self.model_cls is None:
            from transformers import AutoModelForCausalLM
            model_cls = AutoModelForCausalLM
        else:
            model_cls = self.model_cls
        logger.info(f"Loading model checkpoint from {self.pretrained_model_name_or_path}...")
        return model_cls.from_pretrained(self.pretrained_model_name_or_path)


class TokenizerConfig(BaseConfig):
    tokenizer_name_or_path: Optional[str] = None

    def instantiate(self):
        from transformers import AutoTokenizer
        logger.info(f"Loading tokenizer from {self.tokenizer_name_or_path}...")
        return AutoTokenizer.from_pretrained(self.tokenizer_name_or_path)
