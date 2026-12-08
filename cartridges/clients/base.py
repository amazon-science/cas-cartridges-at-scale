# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np
from pydrantic import ObjectConfig
from cartridges.clients.usage import Usage
from dataclasses import dataclass


class ClientConfig(ObjectConfig):
    _pass_as_config: bool = True

    model_name: str

    def instantiate(self, *args, **kwargs) -> "Client":
        return super().instantiate(*args, **kwargs)


class Client(ABC):
    def __init__(self, config: ClientConfig):
        self.config = config

    @abstractmethod
    async def chat(
        self,
        chats: List[List[Dict[str, Any]]],
        temperature: float = 0.6,
        stop: List[str] = [],
        max_completion_tokens: Optional[int] = None,
        top_logprobs: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        sampling_params: Optional[Dict[str, Any]] = None,
    ) -> ClientResponse:
        raise NotImplementedError


@dataclass(slots=True)
class ClientResponse:
    samples: List[ClientSample]
    usage: Usage


@dataclass(slots=True)
class ClientSample:
    text: str
    token_ids: Optional[List[int]] = None

    top_logprobs: Optional[TopLogprobs] = None



@dataclass(slots=True)
class FlatTopLogprobs:
    """
    A flat / sparse view produced by `TopLogprobs.flatten`.

    token_idx  – 1-D  [N]   row number in the original matrix
    token_id   – 1-D  [N]   vocabulary id
    logprobs   – 1-D  [N]   natural-log probabilities
    shape      – tuple(int,int) – (num_tokens , num_top_logprobs)
    """
    token_idx: np.ndarray
    token_id:  np.ndarray
    logprobs:  np.ndarray
    shape:     tuple[int, int]


@dataclass(slots=True)
class TopLogprobs:
    """
    logprobs  – [num_tokens , num_top_logprobs]  (sorted, ln p)
    token_ids – [num_tokens , num_top_logprobs]
    """
    logprobs:  np.ndarray
    token_ids: np.ndarray

    # ──────────────────────────────────────────────────────────
    # Flatten while retaining only the leading columns whose
    # cumulative probability per row ≥ `threshold`
    # ──────────────────────────────────────────────────────────
    def flatten(self, threshold: float = 0.99) -> FlatTopLogprobs:
        if self.logprobs.ndim != 2 or self.token_ids.ndim != 2:
            raise ValueError("logprobs and token_ids must be 2-D arrays")
        if self.logprobs.shape != self.token_ids.shape:
            raise ValueError("Shapes of logprobs and token_ids differ")
        if not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must be in (0, 1]")

        T, K = self.logprobs.shape

        # 1. cumulative probability mass (rows already sorted)
        probs      = np.exp(self.logprobs)                 # [T , K]
        cum_mass   = np.cumsum(probs, axis=1)              # [T , K]

        # 2. per-row cut-off index (inclusive)
        cut_idx    = (cum_mass >= threshold).argmax(axis=1)   # [T]

        # 3. build a boolean mask: keep columns 0 … cut_idx[row]
        mask       = np.arange(K) < (cut_idx[:, None] + 1)    # [T , K]

        # 4. flatten
        token_idx  = np.repeat(np.arange(T), K)[mask.ravel()]  # [N]
        token_id   = self.token_ids[mask]                      # [N]
        logprobs   = self.logprobs[mask]                       # [N]

        return FlatTopLogprobs(
            token_idx=token_idx,
            token_id=token_id,
            logprobs=logprobs,
            shape=(T, K),
        )