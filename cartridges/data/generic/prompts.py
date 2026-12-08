# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0


from cartridges.data.generic.prompt_finqa import FINQA_SYSTEM_PROMPT
from cartridges.data.generic.prompt_longhealth import LONGHEALTH_SYSTEM_PROMPT

SYSTEM_PROMPTS: dict[str, str] = {
    "default": "You are a helpful assistant. Answer the user's question concisely and correctly.",

    # FinQA: adapted from g4kmu-paper (MIT), see prompt_finqa.py
    "finqa": FINQA_SYSTEM_PROMPT,

    # TechQA: IBM technical support QA over Technotes
    "techqa": """\
You are an expert technical support assistant specializing in IT infrastructure, software products, and enterprise systems.
Answer the technical question to the best of your ability.
Be concise and factual.
Wrap your answer in: <answer> YOUR_ANSWER </answer>""",





    # QuALITY — multiple-choice reading comprehension over long narratives
    # Multiple-choice format with our <answer> tag convention
    "quality": """\
You are a careful reader answering multiple-choice questions about a long article.
Read the article and choose the single best answer option.

Provide your answer as the letter (A, B, C, or D) wrapped in answer tags.

Example:
<answer>
B
</answer>""",



    # QASPER — question answering over NLP research papers
    "qasper": """\
You are a research assistant answering questions about a scientific paper.
Answer as briefly as possible. Give only the answer, no explanation.

If the question cannot be answered from the paper, say "Unanswerable".
For yes/no questions, answer "Yes" or "No".

Wrap your answer in answer tags like:
<answer>
Yes
</answer>
or:
<answer>
Unanswerable
</answer>""",

    # LongHealth — multiple-choice medical QA (5 options A-E), adapted from LongHealth (Apache-2.0), see prompt_longhealth.py
    "longhealth": LONGHEALTH_SYSTEM_PROMPT,

}
