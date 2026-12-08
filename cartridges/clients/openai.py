# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
import os
from typing import Any, Dict, List, Literal, Optional, Type
import openai
from openai.types.chat.chat_completion import ChatCompletion
import asyncio
import numpy as np
from cartridges.utils.thinking import MODEL_TO_THINKING_OVERRIDES, is_native_thinker
from cartridges.clients.base import Client, ClientSample, ClientConfig, ClientResponse, TopLogprobs
from cartridges.clients.usage import Usage
from cartridges.utils import get_logger

class OpenAIClient(Client):
    """This client works with any inference server that supports the OpenAI API.
    It is simply a wrapper around the OpenAI Python client that handles retrying and
    exposes a batch interface with async parallel execution.

    Features:
    - Async batch processing with asyncio.gather for parallel requests
    - Message truncation and retry logic for context length issues
    - Conversation tracking for prompt caching
    - Works with any OpenAI-compatible API endpoint

    Example:
        config = OpenAIClient.Config(
            model_name="<served model name>",
            base_url="http://localhost:8000/v1"
        )
        client = OpenAIClient(config)
        
        response = await client.chat(
            chats=[
                [{"role": "user", "content": "Hello"}],
                [{"role": "user", "content": "How are you?"}]
            ],
            temperature=0.7,
            max_completion_tokens=100
        )

    Concurrency is bounded by `max_connections` (the httpx connection pool). Logprobs are read
    from the standard chat-completions `logprobs` field, which is slow to parse for very large
    batches but is supported by every OpenAI-compatible server.
    """

    client_class: Type[openai.AsyncOpenAI] = openai.AsyncOpenAI



    class Config(ClientConfig):
        """Configuration options for the OpenAIClient."""
        _pass_as_config: bool = True

        model_name: str = "gpt-4o"
        base_url: Optional[str] = None
        api_key: Optional[str] = None
        timeout: float = 60.0
        tokenizer_name_or_path: Optional[str] = None
        max_connections: int = 4096

        # "openai": send `reasoning_effort` for thinking; "hf": send `chat_template_kwargs`.
        type: Literal["openai", "hf"] = "hf"

        # if we max out the context length, retry truncating the messages to fit in the 
        # max length
        truncate_messages_and_retry: bool = True  


    def __init__(self, config: Config):
        """
        Initialize the OpenAI client with the provided config.
        If config.api_key is set, it will override OPENAI_API_KEY in the environment.
        """
        self.config = config

        self.type = config.type

        import httpx
        self.client = self.client_class(
            api_key=config.api_key if config.api_key else os.getenv("OPENAI_API_KEY"),
            base_url=config.base_url,
            timeout=config.timeout,
            http_client=httpx.AsyncClient(
                limits=httpx.Limits(
                    max_connections=config.max_connections,
                    max_keepalive_connections=config.max_connections,
                ),
                timeout=httpx.Timeout(config.timeout, connect=30.0),
            ),
        )
        self.logger = get_logger("OpenAIClient")

        self._tokenizer = None
        self._token_to_id_cache: dict[str, int] = {}

    def _parse_token_id(self, token_text: str) -> int:
        """Parse a token ID from logprobs. Handles both `token_id:N` and plain-text token formats."""
        if token_text.startswith("token_id:"):
            return int(token_text.replace("token_id:", ""))
        # Servers that return text tokens: use the tokenizer to map back to an ID
        if token_text in self._token_to_id_cache:
            return self._token_to_id_cache[token_text]
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            path = self.config.tokenizer_name_or_path or self.config.model_name
            self._tokenizer = AutoTokenizer.from_pretrained(path)
        ids = self._tokenizer.encode(token_text, add_special_tokens=False)
        token_id = ids[0] if ids else 0
        self._token_to_id_cache[token_text] = token_id
        return token_id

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
        assert len(chats) > 0

        # Handle legacy single chat format
        if isinstance(chats[0], Dict):
            chats = [chats]

        extra_body = {}
        kwargs = {}

        # Extra sampling params. `top_p` is a native OpenAI Chat Completions field; the rest
        # (top_k, min_p, repetition_penalty, ...) are server extensions read from `extra_body`.
        # `presence_penalty`/`frequency_penalty` are native.
        if sampling_params:
            _NATIVE = {"top_p", "presence_penalty", "frequency_penalty"}
            for _k, _v in sampling_params.items():
                if _k in _NATIVE:
                    kwargs[_k] = _v
                else:
                    extra_body[_k] = _v
        # A model that thinks NATIVELY takes the chat-template kwarg, whichever `type` it is served
        # under. This branch is FIRST because `type == "openai"` below sends `reasoning_effort`,
        # which an OpenAI-compatible server may ignore. See MODEL_TO_THINKING_OVERRIDES.
        #
        # Both branches MUTATE `extra_body` rather than replacing it: reassigning discards the
        # sampling params (`top_k`, `min_p`, `repetition_penalty`, ...) collected just above.
        if enable_thinking is not None and is_native_thinker(self.config.model_name):
            extra_body["chat_template_kwargs"] = MODEL_TO_THINKING_OVERRIDES[
                self.config.model_name.lower()
            ](enable_thinking)
        elif enable_thinking is not None and self.type == "hf":
            extra_body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        elif self.type == "openai":
            kwargs["reasoning_effort"] = "high" if enable_thinking else "low"

        # Create individual async tasks for each chat
        async def process_single_chat(messages: List[Dict[str, Any]]) -> tuple[ChatCompletion, List[Dict[str, Any]]]:
            async def chat_single(m: List[Dict[str, Any]]) -> ChatCompletion:
                return await self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=m,
                    max_completion_tokens=max_completion_tokens,
                    temperature=temperature,
                    stop=stop if stop else None,
                    n=1,
                    top_logprobs=top_logprobs,
                    logprobs=top_logprobs is not None,
                    extra_body=extra_body,
                    **kwargs,
                )
            
            # Handle message truncation with retry logic
            error = None
            for num_truncated_messages in range(len(messages)):
                try:
                    used_messages = messages[num_truncated_messages:]
                    response: ChatCompletion = await chat_single(used_messages)
                    return response, used_messages
                except openai.BadRequestError as e:
                    error = e
                    if e.body.get("code", "") not in ("context_length_exceeded", "too_many_messages"):    
                        raise e
                    
                    if not self.config.truncate_messages_and_retry:
                        raise ValueError(
                            f"OpenAI returned the following BadRequestError: {e}." 
                            "Set truncate_messages_and_retry=True to retry with truncated messages."
                        )
                    
                    self.logger.warning(
                        f"OpenAI returned the following BadRequestError: {e}. "
                        f"Truncating first {num_truncated_messages + 1} messages and retrying..."
                    )                        
            else:
                raise ValueError(
                    f"OpenAI returned the following BadRequestError: {error}. "
                    "Even though you have set truncate_messages_and_retry=True, "
                    "the last message is still too long."
                )
        
        # Execute all chats in parallel using asyncio.gather
        chat_results = await asyncio.gather(*[process_single_chat(messages) for messages in chats])

        # Process results
        responses = []
        usage = Usage(prompt_tokens=0, completion_tokens=0)
        
        for response, used_messages in chat_results:
            # Handle usage counting
            curr_usage = Usage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                cached_prompt_tokens=response.usage.prompt_tokens_details.cached_tokens if response.usage.prompt_tokens_details else 0,
            )
            
            usage += curr_usage
            
            # Process the response choice
            choice = response.choices[0]
            
            # Extract token IDs if available from logprobs
            top_logprobs = None
            token_ids = None
            if choice.logprobs and choice.logprobs.content:
                logprobs_list = []
                token_ids_list = []
                token_ids = []
                for token in choice.logprobs.content:
                    token_ids.append(self._parse_token_id(token.token))
                    logprobs_list.append([])
                    token_ids_list.append([])
                    if token.top_logprobs:
                        for t in token.top_logprobs:
                            if t.logprob is None or t.token is None:
                                continue
                            logprobs_list[-1].append(t.logprob)
                            token_ids_list[-1].append(self._parse_token_id(t.token))

                        assert len(logprobs_list) == len(token_ids_list), f"Logits: {logprobs_list}, token_ids: {token_ids}\n\ntoken: {token}"
                    else:
                        logprobs_list[-1].append(token.logprob)
                        token_ids_list[-1].append(self._parse_token_id(token.token))
                
                if logprobs_list:
                    # Pad all rows to same length
                    max_len = max(len(row) for row in logprobs_list)
                    
                    padded_log_props = [row + [-1000.0] * (max_len - len(row)) for row in logprobs_list]
                    padded_token_ids = [row + [-1] * (max_len - len(row)) for row in token_ids_list]
                    
                    # Create TopLogprobs object - simplified since we don't have token IDs
                    top_logprobs = TopLogprobs(
                        logprobs=np.array(padded_log_props, dtype=np.float32),
                        token_ids=np.array(padded_token_ids, dtype=np.int32)
                    )
                    
            
            # With a reasoning parser (e.g. qwen3) the server splits the output: `content` holds
            # the post-</think> answer and `reasoning_content` the think block. A SHORT answer
            # can land entirely in `reasoning_content`, leaving `content` null -- and an empty
            # string is indistinguishable from a refusal downstream, so the grader scores it
            # WRONG instead of erroring. Prefer `content`, fall back rather than return nothing.
            text = choice.message.content
            if not text:
                text = getattr(choice.message, "reasoning_content", None) or getattr(
                    choice.message, "reasoning", None
                )
                if text:
                    self.logger.info(
                        "answer recovered from the reasoning field (content was empty)"
                    )

            responses.append(ClientSample(
                text=text,
                token_ids=token_ids,
                top_logprobs=top_logprobs,
            ))
        return ClientResponse(samples=responses, usage=usage)

