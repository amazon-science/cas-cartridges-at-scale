# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
import os
from enum import Enum
from typing import Optional
from urllib.parse import urljoin

from cartridges.clients.base import ClientConfig
from cartridges.clients.openai import OpenAIClient


class ClientModelType(Enum):
    """How the served model reacts to the `enable_thinking` flag.

    openai: a hosted OpenAI-style model (reasoning_effort is sent instead of a chat-template kwarg).
    hf:     an open-weights model whose chat template accepts `enable_thinking` (e.g. Qwen3).
    """

    OPENAI = "openai"
    HF = "hf"


def create_client_config(
    model_name: str,
    base_url: str,
    base_timeout: int = 200,
    model_type: ClientModelType = ClientModelType.HF,
    tokenizer_name_or_path: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ClientConfig:
    """Build a config for an OpenAI-compatible server (a local inference server, an OpenAI endpoint, ...).

    `base_url` is the server root, e.g. `http://localhost:8000`; `/v1` is appended.
    The API key defaults to the `OPENAI_KEY` environment variable, or "empty" for local servers.
    """
    return OpenAIClient.Config(
        base_url=urljoin(base_url.rstrip("/") + "/", "v1"),
        model_name=model_name,
        api_key=api_key or os.getenv("OPENAI_KEY", "empty"),
        type=model_type.value,
        # Wire base_timeout through to the httpx timeout; otherwise it stays at the 60s default and
        # long-prompt requests time out and get dropped as empty.
        timeout=float(base_timeout),
        tokenizer_name_or_path=tokenizer_name_or_path,
    )
