# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Shared LLM-as-a-Judge (LLMaaJ) scoring logic.

This module is the single source of truth for the judge evaluation prompt
and the async scoring function used by tasks that rely on an LLM judge
(e.g. the generic JSONL datasets with scoring_variant="llmaaj").

The judge prompt is adapted from a turn-correctness grading prompt. The judge is any
OpenAI-compatible endpoint, configured with judge_client (base_url, api_key, model_name).
"""

import json
import logging
import re

from openai import AsyncOpenAI

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

from cartridges.utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

JUDGE_EVAL_PROMPT = """\
You are to act as an impartial judge, evaluating whether an answer to a question matches a provided reference answer. Your task is to determine if the given answer is correct based on its factual equivalence to the reference answer, ignoring differences in punctuation and phrasing.

When evaluating the answer, consider the following criteria:
1. Factual equivalence: Does the answer convey the same information as the reference answer?
2. Completeness: Does the answer address all parts of the question that the reference answer addresses?
3. Accuracy: Is the information in the answer consistent with the reference answer?
4. Additional information: If the answer contains more information than the reference answer, does it remain consistent and not contradict itself?

Your response should be structured as follows:
1. A justification for your decision, explaining your reasoning based on the evaluation criteria.
2. A grade of either "correct" or "incorrect".

Important note on deflections and invalid questions:
- If the answer is a deflection or does not attempt to answer the question, grade it as "incorrect" unless the reference answer is also a deflection (e.g., "invalid question").
- If both the answer and the reference answer indicate that the question is invalid or cannot be answered, grade it as "correct".
- Important: if the answer is a placeholder like: {{YOUR_ANSWER}}, any generic phrase that does NOT address the question or an empty answer then count it as "incorrect".

Your response should be in json format as follows:
{{"justification": (Without mentioning the student/teacher framing of this prompt, explain why the STUDENT ANSWER is Correct or Incorrect. Use one or two sentences maximum. Keep the answer as concise as possible.), "grade": (correct or incorrect)}}
The json values should be surrounded by double quotes.
"""

JUDGE_USER_PROMPT = """
Here is the question:
{query}

Here is the answer to be judged:
{answer}

Here is the reference answer:
{expected_answer}
"""

# Pre-compiled pattern for extracting JSON from judge output
_JSON_PATTERN = re.compile(r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}")


# ---------------------------------------------------------------------------
# Core judge function
# ---------------------------------------------------------------------------

async def judge_single(
    question: str,
    pred: str,
    answer: str,
    judge_client: AsyncOpenAI,
    judge_model_name: str,
) -> tuple[bool, str]:
    """Send a single (question, prediction, reference) triple to the LLM judge.

    Returns ``(is_correct, raw_judge_output_text)``.
    """
    try:
        response = await judge_client.chat.completions.create(
            model=judge_model_name,
            messages=[
                {"role": "system", "content": JUDGE_EVAL_PROMPT},
                {
                    "role": "user",
                    "content": JUDGE_USER_PROMPT.format(
                        query=question, answer=pred, expected_answer=answer,
                    ),
                },
            ],
        )
        content = response.choices[0].message.content.strip()
        json_match = _JSON_PATTERN.search(content)
        score_result = (
            json.loads(json_match.group(0)).get("grade", "").lower() == "correct"
            if json_match
            else False
        )
    except Exception as e:
        logger.warning("Judge call failed: %s", e)
        content = ""
        score_result = False

    return score_result, content
