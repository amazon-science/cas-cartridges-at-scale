# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
"""Generic JSONL evaluation dataset.

Expects a JSONL file where each line has at minimum:
  - ``qid``      – unique question identifier
  - ``question`` – the question text
  - ``answer``   – the reference answer

Customise behaviour by passing ``answer_extraction`` and ``scoring_function``
callables directly to ``__init__``. Per-dataset system prompts live in ``prompts.py`` and are
selected with ``--system-prompt-id`` in ``scripts/run_evaluation.py``.
"""

import json
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

from openai import AsyncOpenAI
from transformers import PreTrainedTokenizerFast

from cartridges.datasets import GenerateEvalDataset, GenerateEvalDatasetElement, ScoringMixin
from cartridges.data.generic.scorers import (
    default_answer_extraction,
    default_scoring_function,
    formula_score,
    mc_answer_extraction,
    mc_scoring_function,
    token_f1_answer_extraction,
    token_f1_scoring_function,
)
from cartridges.data.judge_scorers import JUDGE_USER_PROMPT, judge_single
from cartridges.utils import get_logger

logger = get_logger(__name__)


_USER_PROMPT_WITH_CONTEXT = "Context:\n{context}\n\nQuestion: {question}"

_USER_PROMPT_NO_CONTEXT = "{question}"

# When context_in_system=True the context is placed in the system turn and only
# the question goes in the user turn.
_SYSTEM_PROMPT_WITH_CONTEXT = "{system_prompt}\n\nContext:\n{context}"
_USER_PROMPT_QUESTION_ONLY = "{question}"


# ---------------------------------------------------------------------------
# Scoring variant registry  –  add new variants here
# ---------------------------------------------------------------------------

SCORING_VARIANTS: dict[str, tuple] = {
    "default":        (default_answer_extraction, default_scoring_function),
    "finqa":          (default_answer_extraction, formula_score),
    "quality":        (mc_answer_extraction, mc_scoring_function),
    "multiple_choice": (mc_answer_extraction, mc_scoring_function),
    "longhealth":     (mc_answer_extraction, mc_scoring_function),
    "token_f1":       (token_f1_answer_extraction, token_f1_scoring_function),
    "qasper":         (token_f1_answer_extraction, token_f1_scoring_function),
    # LLMaaJ uses default_answer_extraction; scoring is handled via judge_single
    # in score_one rather than a synchronous scoring function.
    "llmaaj":         (default_answer_extraction, None),
}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class GenericJsonlGenerateDataset(ScoringMixin, GenerateEvalDataset):
    class Config(GenerateEvalDataset.Config):
        _pass_as_config = True
        input_jsonl: str
        max_questions: Optional[int] = None
        cot: bool = True
        include_context: bool = False  # True for ICL baseline, False for cartridge mode
        context_in_system: bool = False  # When True, prepend context to the system prompt
                                         # instead of the user turn. Requires include_context=True.
        scoring_variant: Optional[str] = None  # key into SCORING_VARIANTS; None = default
        judge_client: Optional[dict] = None  # required when scoring_variant="llmaaj"
        max_seq_length: Optional[int] = None  # server token limit; enables context truncation
        max_completion_tokens: int = 4096  # reserved for generation output
        truncation_budget: Optional[int] = None  # truncate context to this many tokens (from the end, keeping most recent)
        min_context_tokens: Optional[int] = None  # skip questions whose context has fewer tokens than this
        max_context_tokens: Optional[int] = None  # skip questions whose context has more tokens than this (uses metadata.context_cumulative_tokens if available, else tokenizes)

    def __init__(
        self,
        config: Config,
        tokenizer: PreTrainedTokenizerFast,
        seed: int,
    ):
        self.config = config
        self.tokenizer = tokenizer

        variant_key = config.scoring_variant or "default"
        if variant_key not in SCORING_VARIANTS:
            raise ValueError(f"Unknown scoring_variant {variant_key!r}. Available: {list(SCORING_VARIANTS)}")
        self._answer_extraction, self._scoring_function = SCORING_VARIANTS[variant_key]

        # Set up LLM judge when using the llmaaj variant
        self._use_llmaaj = variant_key == "llmaaj"
        if self._use_llmaaj:
            if not config.judge_client:
                raise ValueError("judge_client config is required when scoring_variant='llmaaj'")
            self._judge_client = AsyncOpenAI(
                api_key=config.judge_client["api_key"],
                base_url=config.judge_client["base_url"],
            )
            self._judge_model_name = config.judge_client["model_name"]
            self.judge_rows = []

        # Determine the token budget available for the prompt (context + question + template).
        # If max_seq_length is set, we truncate the context to fit.
        max_seq = config.max_seq_length or getattr(tokenizer, "model_max_length", None)
        self._prompt_token_budget: int | None = None
        if max_seq and config.include_context:
            # Reserve tokens for generation output + a small margin for chat template overhead
            self._prompt_token_budget = max_seq - config.max_completion_tokens - 64
            logger.info(
                "Context truncation enabled: max_seq=%d, max_completion=%d, prompt_budget=%d tokens",
                max_seq, config.max_completion_tokens, self._prompt_token_budget,
            )

        if config.min_context_tokens or config.max_context_tokens:
            logger.info(
                "Context token filtering enabled: min=%s, max=%s",
                config.min_context_tokens, config.max_context_tokens,
            )
        if config.truncation_budget:
            logger.info("Context truncation_budget enabled: %d tokens (keeps tail)", config.truncation_budget)

        truncated_count = 0
        context_token_truncated_count = 0
        filtered_count = 0
        parse_error_count = 0
        self.questions = []
        with Path(config.input_jsonl).open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line.strip())
                except json.JSONDecodeError as e:
                    parse_error_count += 1
                    if parse_error_count <= 3:
                        logger.warning("Skipping malformed JSON line (char %d): %s", e.pos, str(e)[:100])
                    continue

                # Filter by context token count (uses precomputed metadata if available)
                if config.min_context_tokens or config.max_context_tokens:
                    ctx_tokens = row.get("metadata", {}).get("context_cumulative_tokens")
                    if ctx_tokens is None:
                        ctx_tokens = len(self.tokenizer.encode(row.get("context", ""), add_special_tokens=False))
                    if config.min_context_tokens and ctx_tokens < config.min_context_tokens:
                        filtered_count += 1
                        continue
                    if config.max_context_tokens and ctx_tokens > config.max_context_tokens:
                        filtered_count += 1
                        continue

                if config.include_context:
                    context = row.get("context", "")
                    question = row["question"]
                    # Apply truncation_budget first (keeps tail / most recent)
                    if config.truncation_budget and context:
                        context, was_truncated = self._truncate_context_to_budget(
                            context, config.truncation_budget
                        )
                        if was_truncated:
                            context_token_truncated_count += 1
                    # Then apply max_seq_length truncation (fits total prompt in model window)
                    context_before_seq_trunc = context
                    context = self._maybe_truncate_context(context, question)
                    if context != context_before_seq_trunc:
                        truncated_count += 1

                    if config.context_in_system:
                        # Context goes in the system turn; user turn gets the question only.
                        # Stored in metadata["system_context"] so the generator can pick it up.
                        row["prompt"] = _USER_PROMPT_QUESTION_ONLY.format(question=question)
                        row.setdefault("metadata", {})
                        row["metadata"]["system_context"] = context
                    else:
                        row["prompt"] = _USER_PROMPT_WITH_CONTEXT.format(question=question, context=context)
                else:
                    row["prompt"] = _USER_PROMPT_NO_CONTEXT.format(question=row["question"])
                self.questions.append(row)

        if parse_error_count:
            logger.warning("Skipped %d lines with JSON parse errors", parse_error_count)
        if filtered_count:
            logger.info(
                "Filtered %d examples by context token bounds (min=%s, max=%s)",
                filtered_count, config.min_context_tokens, config.max_context_tokens,
            )
        if context_token_truncated_count:
            logger.info(
                "Pre-truncated context to %d tokens for %d / %d examples (truncation_budget)",
                config.truncation_budget, context_token_truncated_count, len(self.questions),
            )
        if truncated_count:
            logger.info("Truncated context for %d / %d examples to fit token budget", truncated_count, len(self.questions))
        logger.info("Loaded %d questions total", len(self.questions))

        random.Random(seed).shuffle(self.questions)
        if config.max_questions is not None:
            self.questions = self.questions[: config.max_questions]

        self.question_id_to_idx = {q["qid"]: i for i, q in enumerate(self.questions)}

    def _truncate_context_to_budget(self, context: str, max_tokens: int) -> tuple[str, bool]:
        """Truncate context to max_tokens, keeping the tail (most recent content).

        Uses a char-based pre-cut (~3 chars/token) to avoid tokenizing huge strings.
        Returns (truncated_context, was_truncated).
        """
        # Fast pre-cut: if text is much longer than budget, slice by chars first
        # (avg ~3 chars per token, use 4 for safety margin)
        char_budget = max_tokens * 4
        if len(context) > char_budget:
            context = context[-char_budget:]
            was_precut = True
        else:
            was_precut = False

        context_token_ids = self.tokenizer.encode(context, add_special_tokens=False)
        if len(context_token_ids) <= max_tokens:
            return context, was_precut
        truncated_ids = context_token_ids[-max_tokens:]
        return self.tokenizer.decode(truncated_ids, skip_special_tokens=True), True

    def _maybe_truncate_context(self, context: str, question: str) -> str:
        """Truncate context so the full prompt fits within the token budget."""
        if self._prompt_token_budget is None or not context:
            return context

        # Tokenize the non-context parts to measure their cost
        question_prompt = _USER_PROMPT_WITH_CONTEXT.format(question=question, context="")
        overhead_tokens = len(self.tokenizer.encode(question_prompt, add_special_tokens=False))
        context_budget = self._prompt_token_budget - overhead_tokens

        if context_budget <= 0:
            return ""

        context_token_ids = self.tokenizer.encode(context, add_special_tokens=False)
        if len(context_token_ids) <= context_budget:
            return context

        # Truncate and decode back to text
        truncated_ids = context_token_ids[:context_budget]
        return self.tokenizer.decode(truncated_ids, skip_special_tokens=True)

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, index: int) -> GenerateEvalDatasetElement:
        row = self.questions[index]
        # Propagate original row metadata (e.g. question_type)
        # so downstream per-category breakdowns can be computed.
        row_metadata = row.get("metadata", {})
        element_metadata = {"idx": index}
        if row_metadata:
            element_metadata.update(row_metadata)
        return GenerateEvalDatasetElement(
            input_ids=None,
            prompt=row["prompt"],
            answer=row["answer"],
            convo_id=row["qid"],
            metadata=element_metadata,
        )

    async def score_one(self, pred: str, answer: str, convo_id: str) -> Tuple[str, bool, Dict]:
        row = self.questions[self.question_id_to_idx[convo_id]]
        extracted_pred = self._answer_extraction(pred, row)

        if self._use_llmaaj:
            score, judge_output = await judge_single(
                row["question"], extracted_pred, answer.strip(),
                judge_client=self._judge_client,
                judge_model_name=self._judge_model_name,
            )
            judge_prompt = JUDGE_USER_PROMPT.format(
                query=row["question"], answer=extracted_pred, expected_answer=answer.strip(),
            )
            self.judge_rows.append(
                {
                    "question": row["question"],
                    "pred": extracted_pred,
                    "answer": answer,
                    "prompt": judge_prompt,
                    "judge_output": judge_output,
                    "score": score,
                }
            )
            return convo_id, score, {
                "extracted_pred": extracted_pred,
                "judge_prompt": judge_prompt,
                "judge_output": judge_output,
            }

        score = self._scoring_function(extracted_pred, answer, row)
        return convo_id, score, {"extracted_pred": extracted_pred, "judge_prompt": None, "judge_output": None}
