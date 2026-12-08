#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Convert tasksource/QuALITY (validation split) to generic JSONL format for cartridge evaluation.

Produces:
  - test.jsonl: Evaluation file (qid, question, answer, context, metadata)
  - test.doc_to_text.jsonl: Document contexts for synthesis (doc_id, text)
  - all.jsonl: Same as test.jsonl (single split)

The QuALITY dataset is multiple-choice, so we format the question with options
and the answer is the letter (A/B/C/D) of the correct option.

Input: the tasksource/QuALITY dataset from the Hugging Face Hub (fetched with
`datasets.load_dataset`; no local file needed).

Scoring: Use scoring_variant="quality" (multiple-choice letter extraction) in the
generic evaluation dataset.

Usage:
    python scripts/data_prep/convert_quality_to_generic_jsonl.py --output_dir /tmp/quality_data
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset


LABEL_TO_LETTER = {1: "A", 2: "B", 3: "C", 4: "D"}


def format_question_with_options(question: str, options: list) -> str:
    """Format a multiple-choice question with lettered options."""
    lines = [question, ""]
    for i, opt in enumerate(options):
        letter = chr(ord("A") + i)
        lines.append(f"{letter}. {opt}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Convert QuALITY to generic JSONL")
    parser.add_argument("--output_dir", default="/tmp/quality_data", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading tasksource/QuALITY (validation split) ...")
    ds = load_dataset("tasksource/QuALITY", split="validation")
    print(f"Total rows: {len(ds)}")

    # Group by article
    articles = {}  # article_id -> article text
    questions_by_article = defaultdict(list)

    for row in ds:
        aid = row["article_id"]
        if aid not in articles:
            articles[aid] = row["article"]

        gold_label = row["gold_label"]
        gold_letter = LABEL_TO_LETTER.get(gold_label, "A")

        formatted_q = format_question_with_options(row["question"], row["options"])

        qid = row.get("question_unique_id") or f"quality_{aid}_{row['set_unique_id']}"

        questions_by_article[aid].append({
            "qid": qid,
            "question": formatted_q,
            "answer": gold_letter,
            "context": row["article"],
            "metadata": {
                "context_id": f"quality_{aid}",
                "split": "validation",
                "article_id": aid,
                "title": row.get("title", ""),
                "author": row.get("author", ""),
                "difficult": row.get("difficult", 0),
                "gold_label": gold_label,
                "raw_question": row["question"],
                "options": row["options"],
            },
        })

    # Write test.jsonl (all questions)
    test_path = out_dir / "test.jsonl"
    all_rows = []
    for aid, qs in questions_by_article.items():
        all_rows.extend(qs)

    with open(test_path, "w") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Written {len(all_rows)} questions to {test_path}")

    # Write all.jsonl (same as test for single-split dataset)
    all_path = out_dir / "all.jsonl"
    with open(all_path, "w") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Written {len(all_rows)} questions to {all_path}")

    # Write test.doc_to_text.jsonl (unique documents for synthesis)
    doc_path = out_dir / "test.doc_to_text.jsonl"
    with open(doc_path, "w") as f:
        for aid, text in articles.items():
            doc = {"doc_id": f"quality_{aid}", "text": text}
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"Written {len(articles)} documents to {doc_path}")

    # Summary
    print("\n--- Summary ---")
    print(f"Articles: {len(articles)}")
    print(f"Questions: {len(all_rows)}")
    print(f"Questions per article: {len(all_rows)/len(articles):.1f}")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    main()
