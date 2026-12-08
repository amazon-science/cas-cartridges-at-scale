#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Convert LongHealth benchmark to generic JSONL format for cartridge evaluation.

Produces:
  - test.jsonl: Evaluation file (qid, question, answer, context, metadata)
  - test.doc_to_text.jsonl: Document contexts for synthesis (doc_id, text)

Each question gets ONLY its own patient's notes as context (not all 20 patients).
The question includes the 5 options (A-E) formatted for the MC scorer.
The answer is the full correct option text (for fuzzy matching via scoring_variant=longhealth).

Input: the LongHealth benchmark (benchmark_v5.json). It is fetched from the public
LongHealth GitHub repository by cartridges.data.longhealth.utils.load_longhealth_dataset;
no local file is needed.

Usage:
    python scripts/data_prep/convert_longhealth_to_generic_jsonl.py --output_dir /tmp/longhealth_data
"""

import argparse
import json
import sys
from pathlib import Path

# Make the `cartridges` package importable when run from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))



def build_notes_context(patient) -> str:
    """Build raw notes context for a patient (no prompt, just the notes)."""
    parts = []
    for note_id, note_text in patient.texts.items():
        parts.append(f"<{note_id}>\n{note_text}\n</{note_id}>")
    return "\n\n".join(parts)


def format_question_with_options(question) -> str:
    """Format question with 5 options (A-E)."""
    lines = [
        question.question,
        "",
        f"A. {question.answer_a}",
        f"B. {question.answer_b}",
        f"C. {question.answer_c}",
        f"D. {question.answer_d}",
        f"E. {question.answer_e}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Convert LongHealth to generic JSONL")
    parser.add_argument("--output_dir", default="/tmp/longhealth_data", help="Output directory")
    parser.add_argument("--first_patient", type=int, default=1)
    parser.add_argument("--num_patients", type=int, default=20)
    args = parser.parse_args()

    # Imported after argument parsing so that --help works without the cartridges dependencies.
    from cartridges.data.longhealth.utils import load_longhealth_dataset

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patient_ids = [f"patient_{i:02d}" for i in range(args.first_patient, args.first_patient + args.num_patients)]
    print(f"Loading {len(patient_ids)} patients: {patient_ids[0]} to {patient_ids[-1]}")
    patients = load_longhealth_dataset(patient_ids)
    print(f"Loaded {len(patients)} patients")

    all_rows = []
    documents = {}

    for patient in patients:
        pid = patient.patient_id
        context = build_notes_context(patient)
        documents[pid] = context

        for q in patient.questions:
            formatted_q = format_question_with_options(q)
            options = [
                question.answer_a,
                question.answer_b,
                question.answer_c,
                question.answer_d,
                question.answer_e,
            ] if (question := q) else []

            row = {
                "qid": q.question_id,
                "question": formatted_q,
                "answer": q.correct,
                "context": context,
                "metadata": {
                    "context_id": pid,
                    "split": "test",
                    "patient_id": pid,
                    "patient_name": patient.name,
                    "options": options,
                },
            }
            all_rows.append(row)

    # Write test.jsonl
    test_path = out_dir / "test.jsonl"
    with open(test_path, "w") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Written {len(all_rows)} questions to {test_path}")

    # Write test.doc_to_text.jsonl
    doc_path = out_dir / "test.doc_to_text.jsonl"
    with open(doc_path, "w") as f:
        for doc_id, text in documents.items():
            f.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=False) + "\n")
    print(f"Written {len(documents)} documents to {doc_path}")

    # Summary
    print("\n--- Summary ---")
    print(f"Patients: {len(documents)}")
    print(f"Questions: {len(all_rows)}")
    print(f"Questions per patient: {len(all_rows)/len(documents):.1f}")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    main()
