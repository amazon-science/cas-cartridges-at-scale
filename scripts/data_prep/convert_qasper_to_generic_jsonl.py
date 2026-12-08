#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Convert allenai/qasper (test split) to generic JSONL format for cartridge evaluation.

Input (--input): the QASPER test-set JSON, ``qasper-test-v0.3.json``, from the
QASPER release (Dasigi et al., 2021; the "qasper-test-and-evaluator-v0.3" archive).
It is a dict mapping paper_id -> paper, where each paper has "title", "abstract",
"full_text" (list of {"section_name", "paragraphs"}) and "qas" (list of
{"question", "question_id", "answers"}).

Produces, in --output_dir:
  - test.jsonl: Evaluation file (qid, question, answer, context, metadata)
  - test.doc_to_text.jsonl: Document contexts for synthesis (doc_id, text)
  - all.jsonl: Same as test.jsonl (single split)

QASPER has multiple answer types (extractive, free-form, yes/no, unanswerable).
We use the majority/first valid answer as the reference. For scoring, we use
token-level F1 (SQuAD-style) which works for all answer types.

Scoring: Use scoring_variant="qasper" (token F1) in the generic evaluation dataset.

Usage:
    python scripts/data_prep/convert_qasper_to_generic_jsonl.py \
        --input /path/to/qasper-test-v0.3.json --output_dir /tmp/qasper_data
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def load_qasper_test(path: str):
    """Load the QASPER test set from a JSON file (see module docstring for the format)."""
    if os.path.isdir(path):
        path = os.path.join(path, "qasper-test-v0.3.json")
    with open(path) as f:
        return json.load(f)


def paper_full_text(paper):
    """Reconstruct full text from sections and paragraphs."""
    parts = []
    abstract = paper.get("abstract", "")
    if abstract:
        parts.append(abstract)
        parts.append("")  # blank line after abstract

    for section in paper.get("full_text", []):
        section_name = section.get("section_name", "")
        if section_name:
            parts.append(f"## {section_name}")
        for para in section.get("paragraphs", []):
            parts.append(para)
        parts.append("")  # blank line between sections
    return "\n\n".join(parts)


def get_best_answer(answers):
    """Get the best reference answer from multiple annotators.

    Strategy: Take the majority answer type, then pick the longest/most
    informative answer of that type. For extractive spans, join them.
    """
    answer_texts = []
    answer_types = []

    for ans_wrapper in answers:
        ans = ans_wrapper.get("answer", {})

        if ans.get("unanswerable"):
            answer_texts.append("Unanswerable")
            answer_types.append("unanswerable")
        elif ans.get("yes_no") is not None:
            answer_texts.append("Yes" if ans["yes_no"] else "No")
            answer_types.append("yes_no")
        elif ans.get("extractive_spans") and len(ans["extractive_spans"]) > 0:
            answer_texts.append(", ".join(ans["extractive_spans"]))
            answer_types.append("extractive")
        elif ans.get("free_form_answer") and ans["free_form_answer"].strip():
            answer_texts.append(ans["free_form_answer"].strip())
            answer_types.append("free_form")

    if not answer_texts:
        return "Unanswerable", "unanswerable", []

    # Pick majority type
    type_counts = Counter(answer_types)
    majority_type = type_counts.most_common(1)[0][0]

    # Among answers of the majority type, pick the longest
    candidates = [
        (text, atype) for text, atype in zip(answer_texts, answer_types)
        if atype == majority_type
    ]
    best_answer = max(candidates, key=lambda x: len(x[0]))[0]

    return best_answer, majority_type, answer_texts


def main():
    parser = argparse.ArgumentParser(description="Convert QASPER test to generic JSONL")
    parser.add_argument("--input", required=True,
                        help="Path to qasper-test-v0.3.json (or a directory containing it).")
    parser.add_argument("--output_dir", default="/tmp/qasper_data", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_qasper_test(args.input)
    print(f"Number of papers: {len(data)}")

    # Process papers
    all_rows = []
    documents = {}  # doc_id -> text
    type_counts = Counter()

    for paper_id, paper in data.items():
        full_text = paper_full_text(paper)
        doc_id = f"qasper_{paper_id}"
        documents[doc_id] = full_text

        for qa in paper.get("qas", []):
            question = qa.get("question", "").strip()
            question_id = qa.get("question_id", "")
            answers = qa.get("answers", [])

            best_answer, answer_type, all_answers = get_best_answer(answers)
            type_counts[answer_type] += 1

            qid = f"qasper_{paper_id}_{question_id}"

            row = {
                "qid": qid,
                "question": question,
                "answer": best_answer,
                "context": full_text,
                "metadata": {
                    "context_id": doc_id,
                    "split": "test",
                    "paper_id": paper_id,
                    "title": paper.get("title", ""),
                    "answer_type": answer_type,
                    "all_reference_answers": all_answers,
                    "question_id": question_id,
                },
            }
            all_rows.append(row)

    # Write test.jsonl
    test_path = out_dir / "test.jsonl"
    with open(test_path, "w") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Written {len(all_rows)} questions to {test_path}")

    # Write all.jsonl
    all_path = out_dir / "all.jsonl"
    with open(all_path, "w") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Written {len(all_rows)} questions to {all_path}")

    # Write test.doc_to_text.jsonl
    doc_path = out_dir / "test.doc_to_text.jsonl"
    with open(doc_path, "w") as f:
        for doc_id, text in documents.items():
            doc = {"doc_id": doc_id, "text": text}
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"Written {len(documents)} documents to {doc_path}")

    # Summary
    print("\n--- Summary ---")
    print(f"Papers: {len(documents)}")
    print(f"Questions: {len(all_rows)}")
    print(f"Answer types: {dict(type_counts)}")
    print(f"Questions per paper: {len(all_rows)/len(documents):.1f}")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    main()
