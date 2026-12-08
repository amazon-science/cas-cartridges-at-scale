# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import time
import random
from typing import List, Optional

from cartridges.structs import Conversation
from cartridges.clients.base import ClientConfig, ClientSample, FlatTopLogprobs
from cartridges.synthesizers.base import AsyncConvoSynthesizer
from cartridges.utils import get_logger
from cartridges.data.resources import Resource

logger = get_logger(__name__)

SYSTEM_PROMPT_TEMPLATE = """
You are in a conversation about the following user information.

<info>
{subcorpus}
</info>"""


class SelfStudySynthesizer(AsyncConvoSynthesizer):

    class Config(AsyncConvoSynthesizer.Config):
        client: ClientConfig
        client_a: Optional[ClientConfig] = None

        resources: List[Resource.Config]

        system_prompt_template: str = SYSTEM_PROMPT_TEMPLATE

        # Number of user/assistant exchanges to generate per conversation. Self-study
        # uses a single round; the decoupled producer-consumer path requires 1.
        max_rounds: int = 1

        temperature_a: float = 0.6
        max_completion_tokens_a: int = 512
        prob_thinking: float = 0.0

        temperature_b: float = 0.0
        max_completion_tokens_b: int = 1024

        # Decoding parameters for model B beyond temperature (e.g. top_p, presence_penalty),
        # forwarded verbatim to the client's `sampling_params`.
        sampling_params_b: dict = {}

        num_questions_per_batch: Optional[int] = None

        # If False, the system prompt (context) is NOT fed to model-B during
        # answer generation, while still being stored on the saved Conversation.
        # Model-A always keeps the context (it needs it to generate questions).
        include_system_prompt_b: bool = True

        num_top_logprobs: Optional[int] = 20
        min_prob_mass: float = 0.99


    def __init__(self, config: Config):
        self.config = config

        self.client = self.config.client.instantiate()
        self.client_a = self.config.client_a.instantiate() if self.config.client_a else self.client

        self.is_setup = False

        random.seed(82)
    
    async def setup(self):
        self.resources: List[Resource] = [
            resource.instantiate() for resource in self.config.resources
        ]
        await asyncio.gather(*[resource.setup() for resource in self.resources])

        self.is_setup = True

    async def cleanup(self):
        """Release resources."""
        self.is_setup = False
    
    async def __aenter__(self):
        await self.setup()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.cleanup()
        return False

    def _supports_decoupled(self) -> bool:
        """Decoupled producer-consumer is only valid for a single round: multi-round
        flows interleave A and B in ways that can't be cleanly split."""
        return self.config.max_rounds == 1

    async def fast_forward(self, batch_sizes: list[int]) -> None:
        """Replay the sampling half of `sample_questions` for already-completed batches.

        Mirrors the two RNG/state-consuming steps at the top of `sample_questions` -- the resource
        choice and `resource.sample_prompt` -- and nothing else. No model is called, so this is
        cheap: it advances the document/note cursors and the pool index so a resumed run continues
        through the corpus instead of restarting at the beginning of it.
        """
        if not batch_sizes:
            return
        for batch_size in batch_sizes:
            resource = random.choice(self.resources)
            await resource.sample_prompt(
                batch_size=batch_size,
                num_questions_per_batch=self.config.num_questions_per_batch,
            )
        logger.info(
            "fast_forward: replayed sampling state for %d completed batches (no model calls)",
            len(batch_sizes),
        )

    async def sample_questions(
        self, batch_idx: int, batch_size: int, total_batches: int
    ) -> Optional[dict]:
        """Producer phase: sample context + run model-A to generate questions.

        Returns an intermediate dict with everything model-B needs, or None if
        all questions failed to parse / were empty. Does NOT call model-B.
        """
        batch_id = f"{batch_idx}"
        if not self.is_setup:
            raise RuntimeError("Synthesizer not setup. Call setup() first.")

        # (1) Sample context + seed prompts
        resource = random.choice(self.resources)
        result = await resource.sample_prompt(
            batch_size=batch_size,
            num_questions_per_batch=self.config.num_questions_per_batch,
        )
        ctx, raw_prompts, metadata = result
        seed_type_names = [t for t, _ in raw_prompts]
        seed_prompts = [p for _, p in raw_prompts]
        initial_system_prompt = self.config.system_prompt_template.format(subcorpus=ctx)
        assert len(seed_prompts) == batch_size

        convos: List[List[dict]] = [[] for _ in range(batch_size)]
        contexts: List[str] = [initial_system_prompt] * batch_size
        metas: List[dict] = [
            {
                "seed_prompt": seed_prompt,
                "seed_type": seed_type,
                "initial_system_prompt": initial_system_prompt,
                **(metadata if isinstance(metadata, dict) else {}),
            }
            for seed_prompt, seed_type in zip(seed_prompts, seed_type_names)
        ]

        # (2) Model-A generates questions
        t_model_a = time.time()
        resps = await self.client_a.chat(
            [
                trim_fields([system(ctx), user(seed), *flip_roles(convo)])
                for ctx, seed, convo in zip(contexts, seed_prompts, convos)
            ],
            temperature=self.config.temperature_a,
            max_completion_tokens=self.config.max_completion_tokens_a,
                        enable_thinking=False,
        )
        resps = resps.samples
        model_a_time = time.time() - t_model_a

        # (3) Build the user turns for model-B (multi-question fan-out or single)
        new_convos, new_contexts, new_metas = [], [], []
        num_empty_responses = 0
        num_failures = 0
        for convo, resp, ctx, meta in zip(convos, resps, contexts, metas):
            questions = _parse_multi_questions(resp.text) if self.config.num_questions_per_batch else [resp.text]
            if not resp.text or not questions:
                num_failures += 1
                num_empty_responses += bool(not resp.text)
                continue
    
            for q in questions:
                new_convos.append(convo + [user(q, resp_obj=resp)])
                new_contexts.append(ctx)
                new_metas.append({**meta, "original_bot_a_response": resp.text})
        
        if num_failures:
            logger.warning(
                f"[batch={batch_id}] Failed to parse "
                f"{num_failures}/{len(resps)} responses ({num_empty_responses} empty), skipping those"
            )

        # Stats for this producer step (used for logging)
        stats = {
            "model_a_time": model_a_time,
            "num_questions_parsed": len(new_convos),
            "num_parse_failures": num_failures,
            "num_empty_responses": num_empty_responses,
            "num_responses": len(resps),
        }

        if not new_convos:
            logger.warning(f"[batch={batch_id}] No valid questions from model-A, skipping batch")
            return {
                "batch_id": batch_id,
                "convos": [],
                "contexts": [],
                "metas": [],
                "stats": stats,
            }

        return {
            "batch_id": batch_id,
            "convos": new_convos,
            "contexts": new_contexts,
            "metas": new_metas,
            "stats": stats,
        }

    async def answer_questions(self, questions: dict) -> tuple[list[Conversation], dict]:
        """Consumer phase: run model-B to answer the questions produced by model-A.

        Returns (conversations, stats) where stats carries timing and counts.
        """
        convos = questions["convos"]
        contexts = questions["contexts"]
        metas = questions["metas"]

        t_model_b = time.time()
        # For clients that don't honor enable_thinking (e.g. an OpenAI-compatible client serving a
        # non-reasoning model), we manually append a CoT suffix to the last user message so the model produces elaborated
        # answers. Sampled per-example so 20-100% of samples get a CoT trace
        # depending on prob_thinking.
        from cartridges.utils.thinking import add_thinking_prompt as _add_cot
        from cartridges.utils.thinking import is_native_thinker

        # A NATIVE thinker must never be handed a CoT text instruction: it already reasons inside its
        # own <think> block, so the instruction makes it reason twice. `enable_thinking` below still
        # follows prob_thinking, so thinking itself is unaffected.
        _native = is_native_thinker(getattr(self.client.config, "model_name", None))
        do_cot_flags = [
            (not _native) and random.random() < self.config.prob_thinking for _ in convos
        ]
        prepared_chats = []
        for ctx, convo, do_cot in zip(contexts, convos, do_cot_flags):
            chat = ([system(ctx), *convo] if self.config.include_system_prompt_b
                    else [*convo])
            if do_cot and len(chat) > 0 and chat[-1]["role"] == "user":
                chat = [*chat[:-1], {**chat[-1], "content": _add_cot(chat[-1]["content"])}]
            prepared_chats.append(trim_fields(chat))
        resps = await self.client.chat(
            prepared_chats,
            temperature=self.config.temperature_b,
            top_logprobs=self.config.num_top_logprobs,
            max_completion_tokens=self.config.max_completion_tokens_b,
                        # NOT any(do_cot_flags): those are False for a native thinker by design, and
            # using them here would switch thinking OFF for exactly the models that do it best.
            enable_thinking=self.config.prob_thinking > 0,
            # `or None` so an empty dict behaves exactly as before this was plumbed: no keys are
            # added to the request and the server's own defaults stand.
            sampling_params=self.config.sampling_params_b or None,
        )
        resps = resps.samples
        model_b_time = time.time() - t_model_b

        num_empty_answers = sum(1 for r in resps if not r.text)
        convos = [
            convo + [assistant(resp.text, resp_obj=resp)]
            for convo, resp in zip(convos, resps)
        ]
        examples = self._responses_and_chats_to_training_examples(
            samples=resps,
            convos=convos,
            metas=metas,
            contexts=contexts,
        )
        stats = {
            "model_b_time": model_b_time,
            "num_answers": len(examples),
            "num_empty_answers": num_empty_answers,
            "num_qa_pairs": sum(1 for r in resps if r.text),
        }
        return examples, stats

    async def sample_convos(
        self, batch_idx: int, batch_size: int, total_batches: int
    ) -> list[Conversation]:
        batch_id = f"{batch_idx}"

        if not self.is_setup:
            raise RuntimeError("Synthesizer not setup. Call setup() first.")

        # (1) Get initial system prompt and seed prompts
        # --- begin prompt sampling ---
        t0 = time.time()
        resource = random.choice(self.resources)
        result = await resource.sample_prompt(
            batch_size=batch_size,
            num_questions_per_batch=self.config.num_questions_per_batch,
        )
        ctx, raw_prompts, metadata = result
        seed_type_names = [t for t, _ in raw_prompts]
        seed_prompts = [p for _, p in raw_prompts]

        initial_system_prompt = self.config.system_prompt_template.format(subcorpus=ctx)
        assert len(seed_prompts) == batch_size
        logger.debug(f"[batch={batch_id}] Prompt sampling took {time.time() - t0} seconds")
        # --- end prompt sampling ---

        # (2) Initialize convos
        # --- begin initialization of convos ---
        t0 = time.time()
        convos: List[List[dict]] = [[] for _ in range(batch_size)]
        contexts: List[str] = [initial_system_prompt] * batch_size
        metas: List[dict] = [
            {
                "seed_prompt": seed_prompt,
                "seed_type": seed_type,
                "initial_system_prompt": initial_system_prompt,
                **(metadata if isinstance(metadata, dict) else {}),
            }
            for seed_prompt, seed_type in zip(seed_prompts, seed_type_names)
        ]
        logger.debug(f"[batch={batch_id}] Initialization of convos took {time.time() - t0} seconds")
        # --- end initialization of convos ---
        # (3) Generate convos
        for round_idx in range(self.config.max_rounds):

            # (3.1) bot_a requests new content to be added to the context

            # (3.2) With new information in context, generate user message
            # --- begin bot A response generation ---
            t0 = time.time()
            resps = await self.client_a.chat(
                [
                    trim_fields([system(ctx), user(seed), *flip_roles(convo)])
                    for ctx, seed, convo in zip(contexts, seed_prompts, convos)
                ],
                temperature=self.config.temperature_a,
                max_completion_tokens=self.config.max_completion_tokens_a,
                                enable_thinking=False,  # we never think for bot A (the "user" role)
            )
            resps = resps.samples
            logger.debug(
                f"[batch={batch_id}] Round {round_idx}: Bot A response generation took {time.time() - t0} seconds"
            )

            # (3.2b) If multi-question mode, fan out: parse each response into
            # individual questions and replicate contexts/metas accordingly.
            if self.config.num_questions_per_batch:
                fan_convos, fan_contexts, fan_metas = [], [], []
                num_parse_failures = 0
                for convo, resp, ctx, meta in zip(convos, resps, contexts, metas):
                    questions = _parse_multi_questions(resp.text)
                    if not questions:
                        num_parse_failures += 1
                        continue
                    for q in questions:
                        fan_convos.append(convo + [user(q, resp_obj=resp)])
                        fan_contexts.append(ctx)
                        fan_metas.append({**meta, "original_bot_a_response": resp.text})
                if num_parse_failures:
                    logger.warning(
                        f"[batch={batch_id}] Round {round_idx}: "
                        f"Failed to parse {num_parse_failures}/{len(resps)} multi-question responses, skipping those"
                    )
                convos, contexts, metas = fan_convos, fan_contexts, fan_metas
                if not convos:
                    logger.warning(f"[batch={batch_id}] Round {round_idx}: All multi-question responses failed to parse, returning empty batch")
                    return []
            else:
                # Filter out responses where model-A returned None/empty content
                # (happens with reasoning models that exhaust token budget during thinking)
                orig_count = len(convos)
                new_convos, new_contexts, new_metas, new_seed_prompts = [], [], [], []
                for convo, resp, ctx, meta, sp in zip(convos, resps, contexts, metas, seed_prompts):
                    if not resp.text:
                        continue
                    new_convos.append(convo + [user(resp.text, resp_obj=resp)])
                    new_contexts.append(ctx)
                    new_metas.append(meta)
                    new_seed_prompts.append(sp)
                convos, contexts, metas, seed_prompts = new_convos, new_contexts, new_metas, new_seed_prompts
                if len(convos) < orig_count:
                    logger.warning(
                        f"[batch={batch_id}] Round {round_idx}: "
                        f"Skipped {orig_count - len(convos)}/{orig_count} examples with empty bot-A response"
                    )
                if not convos:
                    logger.warning(f"[batch={batch_id}] Round {round_idx}: All bot-A responses were empty, returning empty batch")
                    return []
            # --- end bot A response generation ---

            # (3.3) bot_b requests new content to be added to the context

            # (3.4) bot_b generates a response
            # --- begin bot B response generation ---
            t0 = time.time()
            resps = await self.client.chat(
                [trim_fields([system(ctx), *convo]) for ctx, convo in zip(contexts, convos)],
                temperature=self.config.temperature_b,
                top_logprobs=self.config.num_top_logprobs,
                max_completion_tokens=self.config.max_completion_tokens_b,
                                enable_thinking=random.random() < self.config.prob_thinking,
            )
            resps: List[ClientSample] = resps.samples
            convos = [
                convo + [assistant(resp.text, resp_obj=resp)]
                for convo, resp in zip(convos, resps)
            ]
            logger.debug(
                f"[batch={batch_id}] Round {round_idx}: Bot B response generation took {time.time() - t0} seconds"
            )
            # --- end bot B response generation ---

        # (4) Convert responses and chats to training examples
        # --- begin conversion to training examples ---
        t0 = time.time()
        examples = self._responses_and_chats_to_training_examples(
            samples=resps,
            convos=convos,
            metas=metas,
            contexts=contexts,
        )
        logger.debug(f"[batch={batch_idx}] Conversion to training examples took {time.time() - t0} seconds")
        # --- end conversion to training examples ---
        return examples

    def _responses_and_chats_to_training_examples(
        self,
        samples: list[ClientSample],
        convos: list[list[dict]],
        metas: list[dict],
        contexts: list[str] | None,
    ) -> list[Conversation]:
        examples = []
        for chat, meta, context in zip(
            convos,
            metas,
            contexts,
            strict=True,
        ):

            def prepare_logprobs(message: dict) -> FlatTopLogprobs | None:
                if message["resp_obj"].top_logprobs is not None:
                    return message["resp_obj"].top_logprobs.flatten(
                        threshold=self.config.min_prob_mass)
                else:
                    return None

            
            examples.append(
                Conversation(
                    messages=[
                        Conversation.Message(
                            role=message["role"],
                            content=message["content"],
                            token_ids=message["resp_obj"].token_ids,
                            top_logprobs=prepare_logprobs(message),
                        )
                        for message in chat
                    ],
                    type=meta.get("seed_type", "todo"),
                    metadata=meta,
                    system_prompt=context,
                )
            )
        return examples


# --- begin chat helper functions ---
def system(content: str) -> dict:
    return dict(role="system", content=content)


def user(content: str, resp_obj: ClientSample = None) -> dict:
    return dict(role="user", content=content, resp_obj=resp_obj)


def assistant(content: str, resp_obj: ClientSample) -> dict:
    return dict(role="assistant", content=content, resp_obj=resp_obj)


def flip_roles(convo: list[dict]) -> list[dict]:
    def flip_role(role: str) -> str:
        if role == "user":
            return "assistant"
        elif role == "assistant":
            return "user"
        return role

    return [dict(role=flip_role(d["role"]), content=d["content"]) for d in convo]

def trim_fields(convo: list[dict]) -> list[dict]:
    return [dict(role=d["role"], content=d["content"]) for d in convo]


def _parse_multi_questions(text: str) -> List[str] | None:
    """Parse a JSON array of questions from bot A's response."""
    if not text:
        return None

    text = text.strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    # Find the JSON array in the response
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1:
        try:
            parsed = json.loads(text[start:end + 1])
            if isinstance(parsed, list):
                return [str(q).strip() for q in parsed if str(q).strip()]
        except json.JSONDecodeError:
            pass
    return []

# --- end chat helper functions ---

