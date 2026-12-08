# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import abc
import random
from typing import Any, Dict, List, Literal, Callable
from pydrantic import ObjectConfig


class Resource(abc.ABC):

    class Config(ObjectConfig):
        _pass_as_config = True
        include_seed_suffix: bool = False
    
    async def setup(self):
        """This is an optional method that can be used to setup the resource.
        It is called before the first call to sample_prompt.
        """
        pass
    
    @abc.abstractmethod
    async def sample_prompt(self, batch_size: int, num_questions_per_batch: int | None = None) -> tuple[str, List[tuple[str, str]], Dict[str, Any]]:
        raise NotImplementedError()
    
    
    def to_string(self) -> str:
        raise NotImplementedError("This resource does not implement a string representation.")

SEED_TYPES = Literal[
    "structuring", "summarization", "aggregation", "question", "use_case", "creative", 'generic'
]


# --- begin seed prompt generators  ---

def structuring_seed_prompt(**kwargs):
    DATA_FORMATS = [
        "JSON",
        "YAML",
        "TOML",
        "INI",
        "XML",
        "plain text",
    ]

    data_format = random.choice(DATA_FORMATS)

    EXAMPLES = [
        (
            "Can you structure the information in {{subsection}} of {{document}} related to {{something specific}} "
            f"in the following format: {data_format}? "
            "Be sure to include precise information like any dates, times, names, and numerical values.'"
        ),
        (
            "Can you structure the information in {{subsection}} of {{document}} "
            f"in the following format: {data_format}? "
            "Be sure to include precise information like any dates, times, names, and numerical values.'"
        ),
    ]

    example = random.choice(EXAMPLES)

    return (
        f"Please generate a single chat message instructing an LLM to structure the information in {data_format}. "
        "Output only the chat message itself and absolutely nothing else. "
        "Make sure it is clear what section and document you are asking about. "
        f"The message can follow the following template, filling in details from the corpus: \n\n'{example}'"
    )


def summarization_seed_prompt(**kwargs):
    prompts = [
        (
            "Please generate a single chat message instructing an LLM to summarize part of the corpus. "
            "Make sure the instruction is very explicit about the section of the corpus that you want to summarize. "
            "Include details (ids, names, titles, dates, etc.) that make it clear what you are asking about. "
        ),
        (
            "Please generate a single chat message instructing an LLM to summarize a section. "
            "Make sure the instruction is explicit about the section that should be summarized and the document it is from."
        ),
    ]
    prompt = random.choice(prompts)
    return prompt


def question_seed_prompt(**kwargs):
    prompts = [
        (
            "Generate a question for an LLM that will test its knowledge of the information in the corpus above. "
            "In your question be sure to include details (ids, names, titles, dates, etc.) that make it clear what you are asking about. "
            "Output only a single question. Do NOT include any other text or explanation other than the question."
        ),
        (
            "Generate a message for an LLM that will test its knowledge of the information in the corpus above."
            "Be sure to include details (ids, names, titles, dates, etc.) in the question so that it can be answered without access to the corpus (i.e. closed-book setting). "
            "Output only a single question. Do NOT include any other text or explanation other than the question."
        ),
        (
            "You are helping to quiz a user about the information in the corpus. "
            "Please generate a question about the subsection of the corpus above. "
            "Be sure to include details (ids, names, titles, dates, etc.) in the question to make it clear what you are asking about. "
            "Answer only with the question, do not include any other text."
        ),
    ]
    prompt = random.choice(prompts)
    return prompt


def use_case_seed_prompt(**kwargs):
    prompt = (
        "You are working to train a language model on the information in the following corpus. "
        "Your primary goal is to think about practical, real-world tasks or applications that someone could achieve using the knowledge contained within this corpus. "
        "Consider how a user might want to apply this information, not just recall it. "
        "After considering potential use cases, your task will be to generate a sample question that reflects one of these downstream applications. "
        "This question/instruction/task should be something a user, who has access to this corpus, might ask when trying to accomplish their specific goal. "
        "Output only a single question. Do NOT include any other text or explanation other than the question."
    )
    return prompt


def creative_seed_prompt(**kwargs):
    prompt = [
        (
            "You are having a creative conversation inspired by the information in the corpus. "
            "Please generate a question for your conversation partner to start off the discussion. "
            "Answer only with the question, do not include any other text."
        ),
    ]
    return random.choice(prompt)


def generic_seed_prompt(**kwargs):
    return (
        "Please generate a single chat message to begin a conversation about the information in the corpus. Ask a question about the corpus or make a request."
    )



SEED_PROMPT_REGISTRY: dict[SEED_TYPES, Callable] = {
    "structuring": structuring_seed_prompt,
    "summarization": summarization_seed_prompt,
    "question": question_seed_prompt,
    "use_case": use_case_seed_prompt,
    "creative": creative_seed_prompt,
    "generic": generic_seed_prompt,
}

_SEED_SUFFIX = "\n\nIMPORTANT: Output only the question or message itself, with no preamble, explanation, or meta-commentary."

# --- begin multi-question seed prompt generators ---

_MULTI_JSON_SUFFIX = (
    '\n\nOutput ONLY a JSON array of strings, e.g. ["question 1", "question 2", ...]. '
    'No other text, no markdown fences, no explanation.'
)

def multi_structuring_seed_prompt(n: int, **kwargs):
    DATA_FORMATS = ["JSON", "YAML", "TOML", "INI", "XML", "plain text"]
    return (
        f"Please generate {n} diverse chat messages, each instructing an LLM to structure "
        "different parts of the corpus into a structured format "
        f"(e.g. {', '.join(random.sample(DATA_FORMATS, k=min(3, len(DATA_FORMATS))))}). "
        "Each message should target a different section or aspect of the corpus. "
        "Include precise details like dates, names, and numerical values."
        + _MULTI_JSON_SUFFIX
    )

def multi_summarization_seed_prompt(n: int, **kwargs):
    return (
        f"Please generate {n} diverse chat messages, each instructing an LLM to summarize "
        "a different section or aspect of the corpus. "
        "Each message should be explicit about which section to summarize and include "
        "identifying details (ids, names, titles, dates, numerical values, etc.)."
        + _MULTI_JSON_SUFFIX
    )

def multi_question_seed_prompt(n: int, **kwargs):
    return (
        f"Generate {n} diverse questions that test knowledge of the information in the corpus above. "
        "Each question should cover a different fact, detail, or aspect of the corpus. "
        "Vary the style: mix factual recall, comparison, reasoning, and detail-oriented questions. "
        "Include specific details (ids, names, titles, dates, numerical values, etc.) in each question "
        "so it is clear what you are asking about."
        + _MULTI_JSON_SUFFIX
    )

def multi_use_case_seed_prompt(n: int, **kwargs):
    return (
        f"You are working to train a language model on the information in the corpus. "
        f"Generate {n} diverse questions or instructions that reflect practical, real-world "
        "tasks a user might accomplish using this corpus. "
        "Each should target a different downstream application or use case. "
        "Vary the complexity and type of task."
        + _MULTI_JSON_SUFFIX
    )

def multi_creative_seed_prompt(n: int, **kwargs):
    return (
        f"You are having a creative conversation inspired by the corpus. "
        f"Generate {n} diverse and creative questions or discussion prompts, each exploring "
        "a different angle or theme from the corpus."
        + _MULTI_JSON_SUFFIX
    )

def multi_generic_seed_prompt(n: int, **kwargs):
    return (
        f"Generate {n} diverse chat messages to begin conversations about the corpus. "
        "Each should ask about a different topic, detail, or aspect. "
        "Mix questions and requests."
        + _MULTI_JSON_SUFFIX
    )

MULTI_SEED_PROMPT_REGISTRY: dict[SEED_TYPES, Callable] = {
    "structuring": multi_structuring_seed_prompt,
    "summarization": multi_summarization_seed_prompt,
    "question": multi_question_seed_prompt,
    "use_case": multi_use_case_seed_prompt,
    "creative": multi_creative_seed_prompt,
    "generic": multi_generic_seed_prompt,
}

# --- end multi-question seed prompt generators ---

def sample_seed_prompts(
    seed_types: List[SEED_TYPES],
    batch_size: int,
    include_seed_suffix: bool = False,
    num_questions_per_batch: int | None = None,
) -> List[tuple[str, str]]:
    """Returns list of (seed_type_name, prompt_text) tuples."""
    suffix = _SEED_SUFFIX if include_seed_suffix else ""
    prompts = []
    for t in random.choices(seed_types, k=batch_size):
        if num_questions_per_batch:
            base = MULTI_SEED_PROMPT_REGISTRY[t](n=num_questions_per_batch)
        else:
            base = SEED_PROMPT_REGISTRY[t]() + suffix
        prompts.append((t, base))
    return prompts

# --- end generators for 