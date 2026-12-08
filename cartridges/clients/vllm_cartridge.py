# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
"""Client for a vLLM server running the cartridge KV connector (launch command in the README).

Requests go to the OpenAI-compatible `/v1/chat/completions` endpoint. The cartridge is named in the
TOP-LEVEL `kv_transfer_params` field of the request JSON (vLLM reads it from there; it is NOT read
from `extra_body`):

    {"model": "...", "messages": [...], "max_tokens": 512, "temperature": 0.0,
     "chat_template_kwargs": {"enable_thinking": false},
     "kv_transfer_params": {"cartridges": [{"id": "/abs/path/doc_0_step200.pt", "source": "local"}]}}

The cartridge path must be readable by the server process (same machine or a shared filesystem).
A request without cartridges is a plain chat completion (the text-in-context baseline). With a server
started with `--data-parallel-size`, `data_parallel_rank` pins a request to one rank.
"""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from cartridges.utils import get_logger

logger = get_logger(__name__)


@dataclass
class VLLMCartridgeResult:
    """One completion plus the metadata the evaluator records."""

    text: str
    token_ids: Optional[List[int]] = None
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: Optional[str] = None


def _parse_token_id(token: str) -> Optional[int]:
    # With return_tokens_as_token_ids, vLLM renders every token as "token_id:<id>".
    if token.startswith("token_id:"):
        try:
            return int(token[len("token_id:"):])
        except ValueError:
            return None
    return None


@dataclass
class VLLMCartridgeClient:
    """Async client for one vLLM server with the cartridge connector."""

    model_name: str
    url: str = "http://127.0.0.1:8000"
    max_retries: int = 5
    base_timeout: float = 600.0
    timeout_multiplier: float = 1.5
    on_failure: Literal["raise", "continue"] = "continue"
    _session: Any = field(default=None, init=False, repr=False)

    async def _get_session(self):
        import aiohttp  # lazy: only needed when talking to a server

        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=0, force_close=False, enable_cleanup_closed=True,
                                             keepalive_timeout=30)
            self._session = aiohttp.ClientSession(connector=connector)
        return self._session

    async def close(self):
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def _send_request(self, payload: dict, data_parallel_rank: Optional[int] = None) -> dict:
        """POST one chat completion with retries (exponential backoff with jitter).

        `data_parallel_rank` routes the request to that rank of a server started with
        `--data-parallel-size` (vLLM's `X-data-parallel-rank` header)."""
        import aiohttp

        headers = {"X-data-parallel-rank": str(data_parallel_rank)} if data_parallel_rank is not None else None
        last_error: Optional[BaseException] = None
        for retry_idx in range(self.max_retries):
            try:
                timeout = aiohttp.ClientTimeout(total=self.base_timeout * (self.timeout_multiplier ** retry_idx))
                session = await self._get_session()
                async with session.post(
                    f"{self.url.rstrip('/')}/v1/chat/completions", json=payload, timeout=timeout, headers=headers,
                ) as resp:
                    if resp.status != 200:
                        error_text = await resp.text()
                        raise aiohttp.ClientResponseError(
                            request_info=resp.request_info, history=resp.history, status=resp.status,
                            message=f"HTTP {resp.status}: {error_text[:500]}",
                        )
                    return await resp.json()
            except Exception as e:  # noqa: BLE001 - every failure is retried, then reported
                last_error = e
                logger.warning("Request to %s failed (try %d/%d): %s: %s", self.url,
                               retry_idx + 1, self.max_retries, type(e).__name__, e)
                if retry_idx + 1 < self.max_retries:
                    await asyncio.sleep(random.uniform(0, min(2 ** retry_idx, 60)))
        message = f"failed after {self.max_retries} tries: {type(last_error).__name__}: {last_error}"
        if self.on_failure == "raise":
            raise RuntimeError(f"{self.url}: {message}")
        return {"error": message}

    def build_payload(
        self,
        messages: List[Dict[str, Any]],
        max_completion_tokens: int,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        cartridges: Optional[List[Dict[str, Any]]] = None,
        seed: Optional[int] = None,
        return_token_ids: bool = False,
    ) -> dict:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_completion_tokens,
            "temperature": temperature,
            # Rendered with the model's own chat template; templates without a thinking switch ignore it.
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if seed is not None:
            payload["seed"] = seed
        if return_token_ids:
            payload["logprobs"] = True
            payload["top_logprobs"] = 0
            payload["return_tokens_as_token_ids"] = True
        if cartridges:
            # TOP-LEVEL field: vLLM hands it to the KV connector as request.kv_transfer_params.
            payload["kv_transfer_params"] = {"cartridges": list(cartridges)}
        return payload

    async def generate(self, messages: List[Dict[str, Any]], max_completion_tokens: int,
                       data_parallel_rank: Optional[int] = None, **kwargs) -> VLLMCartridgeResult:
        """One chat completion, optionally pinned to a data-parallel rank. kwargs as in `build_payload`."""
        payload = self.build_payload(messages, max_completion_tokens, **kwargs)
        response = await self._send_request(payload, data_parallel_rank=data_parallel_rank)
        return self.parse_response(response)

    @staticmethod
    def parse_response(response: dict) -> VLLMCartridgeResult:
        choices = response.get("choices") or []
        if not choices:
            error = response.get("error") or "response has no choices"
            return VLLMCartridgeResult(text="", error=str(error))
        choice = choices[0]
        message = choice.get("message") or {}
        usage = response.get("usage") or {}

        token_ids = None
        content = (choice.get("logprobs") or {}).get("content")
        if content:
            ids = [_parse_token_id(str(t.get("token", ""))) for t in content]
            if all(i is not None for i in ids):
                token_ids = ids

        return VLLMCartridgeResult(
            text=message.get("content") or "",
            token_ids=token_ids,
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )
