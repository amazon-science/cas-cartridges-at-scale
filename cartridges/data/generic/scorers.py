# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Answer extractors and scoring functions for the generic QA datasets.

The FinQA formula parser is adapted from g4kmu-paper (MIT) and lives in `finqa_parser.py`.

Each extractor has signature:  (pred: str, row: dict) -> str
Each scorer has signature:     (extracted_pred: str, answer: str, row: dict) -> bool
"""

from cartridges.data.generic.finqa_parser import FinQAParser


# ---------------------------------------------------------------------------
# Numeric comparison helper
# ---------------------------------------------------------------------------

_RELATIVE_TOL = 1e-4


def _numeric_match(pred: str, answer: str) -> bool:
    try:
        return abs(float(pred) - float(answer)) <= _RELATIVE_TOL * max(1.0, abs(float(answer)))
    except (ValueError, TypeError):
        return pred.strip().lower() == answer.strip().lower()


# ---------------------------------------------------------------------------
# Formula scorer  –  shared by FinQA and ConvFinQA
# Extraction is handled by default_answer_extraction (same <answer> tags).
# ---------------------------------------------------------------------------

def formula_score(extracted_pred: str, answer: str, row: dict) -> bool:
    """Execute the formula via FinQAParser and compare numerically to the reference answer.

    If the answer is in [0, 1] but the prediction is > 1 (both positive and negative), rescale by /100 to handle
    percentage vs decimal mismatch (e.g. model outputs 66.64, answer is 0.6664).
    """
    table = row.get("table", "")
    try:
        result = FinQAParser(table).parse(extracted_pred)
    except (TypeError, ValueError, ZeroDivisionError):
        result = extracted_pred
    if _numeric_match(result, answer):
        return True
    try:
        ans_f, res_f = float(answer), float(result)
        if 0 <= abs(ans_f) <= 1 and abs(res_f) > 1:
            return _numeric_match(str(res_f / 100), answer)
    except (ValueError, TypeError):
        pass
    return False


# ---------------------------------------------------------------------------
# Default extraction / scoring  (used by GenericJsonlGenerateDataset)
# ---------------------------------------------------------------------------

import re as _re


def default_answer_extraction(pred: str, row: dict) -> str:
    match = _re.search(r"<answer>(.*?)</answer>", pred, _re.DOTALL)
    return match.group(1).strip() if match else pred.strip()


def default_scoring_function(extracted_pred: str, answer: str, row: dict) -> bool:
    return extracted_pred.lower() == answer.strip().lower()


# ---------------------------------------------------------------------------
# Multiple-choice scoring  (unified for any number of options: 4, 5, etc.)
# Reuses LongHealth fuzzy-match logic via SequenceMatcher.
# Works for QuALITY (4 options, answer=letter), LongHealth (5 options,
# answer=full text), or any other MC dataset.
# ---------------------------------------------------------------------------



def mc_answer_extraction(pred: str, row: dict) -> str:
    """Extract answer from model output for multiple-choice questions.

    Tries in order:
    1. <answer>...</answer> tags (works even with <think> blocks before them)
    2. Strip <think>...</think> block, then try letter patterns
    3. "Answer: X" or "The answer is X" patterns (letter)
    4. Standalone letter at end of text
    5. Full prediction text (for fuzzy matching against options)
    """
    # Try <answer> tags first (works regardless of thinking blocks).
    # The leading greedy `.*` anchors on the LAST <answer> opener that has a closer after it.
    # A thinking model routinely quotes its own instruction mid-reasoning ("wrap it in
    # <answer> tags"), opening a tag it never closes; a plain first-match search then runs
    # from that quoted opener to the real closer and captures the entire reasoning trace
    # instead of the answer. Matching the last complete PAIR is not enough either -- with a
    # single closer there is only one match, and it is the straddling one.
    tag_match = _re.search(r".*<answer>(.*?)</answer>", pred, _re.DOTALL)
    if tag_match:
        return tag_match.group(1).strip()

    # Strip thinking block if present
    clean_pred = _re.sub(r"<think>.*?</think>", "", pred, flags=_re.DOTALL).strip()
    if not clean_pred:
        clean_pred = pred.strip()

    # Try "Answer: X" patterns for a single letter
    answer_match = _re.search(
        r"(?:answer|my answer|the answer is|final answer)[:\s]*([A-E])\b",
        clean_pred, _re.IGNORECASE
    )
    if answer_match:
        return answer_match.group(1).upper()

    # Try standalone letter at end of text
    end_match = _re.search(r"\b([A-E])\s*[.\s]*$", clean_pred, _re.IGNORECASE)
    if end_match:
        return end_match.group(1).upper()

    return clean_pred


def mc_scoring_function(extracted_pred: str, answer: str, row: dict) -> bool:
    """Score multiple-choice: fuzzy-match prediction against options.

    Works for any number of options (4, 5, etc.). Invariant to whether
    the gold answer is a letter (A/B/C/D/E) or the full option text.

    Logic:
    1. If prediction is a single letter and answer is a single letter → compare directly.
    2. If prediction is a single letter and answer is option text → map letter to option index, compare.
    3. If prediction is text → fuzzy-match against all options, check if best match == gold.
    """
    from difflib import SequenceMatcher

    options = row.get("metadata", {}).get("options", [])
    pred_clean = extracted_pred.strip()
    answer_clean = answer.strip()

    # --- Determine gold option index ---
    gold_idx = None
    # Case: answer is a single letter (A-E) or parenthesized letter like (c)
    gold_letter_match = _re.match(r"^\(?([a-eA-E])\)?$", answer_clean)
    if gold_letter_match:
        gold_idx = ord(gold_letter_match.group(1).upper()) - ord("A")
    elif options:
        # Case: answer is the full option text — find its index
        answer_lower = answer_clean.lower()
        for i, opt in enumerate(options):
            if opt.strip().lower() == answer_lower:
                gold_idx = i
                break
        # If not found exactly, fuzzy match the answer against options
        if gold_idx is None:
            scores = [SequenceMatcher(None, answer_lower, opt.strip().lower()).ratio() for opt in options]
            gold_idx = max(range(len(scores)), key=lambda i: scores[i])

    # --- Determine predicted option index ---
    pred_idx = None
    # Case: prediction is a single letter (A-E) or parenthesized letter like (c)
    pred_letter_match = _re.match(r"^\(?([a-eA-E])\)?$", pred_clean)
    if pred_letter_match:
        pred_idx = ord(pred_letter_match.group(1).upper()) - ord("A")
    elif options:
        # Fuzzy match prediction against all options
        pred_lower = pred_clean.lower()
        option_scores = [
            SequenceMatcher(None, pred_lower, opt.strip().lower()).ratio()
            for opt in options
        ]
        pred_idx = max(range(len(option_scores)), key=lambda i: option_scores[i])

    # --- Compare ---
    if gold_idx is not None and pred_idx is not None:
        return pred_idx == gold_idx

    # Fallback: direct string comparison
    return pred_clean.lower() == answer_clean.lower()


def _normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    import string
    s = s.lower()
    # Remove articles
    s = _re.sub(r"\b(a|an|the)\b", " ", s)
    # Remove punctuation
    s = "".join(ch for ch in s if ch not in string.punctuation)
    # Collapse whitespace
    s = " ".join(s.split())
    return s


def _token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 between prediction and ground truth."""
    from collections import Counter
    pred_tokens = _normalize_answer(prediction).split()
    gold_tokens = _normalize_answer(ground_truth).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def token_f1_answer_extraction(pred: str, row: dict) -> str:
    """Extract answer for token F1 scoring.

    Tries <answer> tags first, then strips <think>...</think> blocks.
    """
    # Try <answer> tags (works regardless of thinking blocks)
    match = _re.search(r"<answer>(.*?)</answer>", pred, _re.DOTALL)
    if match:
        return match.group(1).strip()

    # Strip thinking block
    clean_pred = _re.sub(r"<think>.*?</think>", "", pred, flags=_re.DOTALL).strip()
    if not clean_pred:
        clean_pred = pred.strip()

    return clean_pred


def token_f1_scoring_function(extracted_pred: str, answer: str, row: dict) -> bool:
    """Score using token F1 (SQuAD-style).

    For QASPER, computes max F1 across all reference answers.
    Returns the F1 score as a float (0.0 to 1.0) — the framework averages
    these to produce mean F1.
    """
    # Check if we have multiple reference answers
    all_refs = row.get("metadata", {}).get("all_reference_answers", [])
    if all_refs:
        max_f1 = max(_token_f1(extracted_pred, ref) for ref in all_refs)
    else:
        max_f1 = _token_f1(extracted_pred, answer)
    return max_f1
