#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Convert nvidia/TechQA-RAG-Eval into the generic JSONL format used by cartridges.

Input (--input): a JSON file holding a list of rows from nvidia/TechQA-RAG-Eval
(the "train" split, 910 questions). Each row has at least:
  - "id"            : question id, prefixed TRAIN_ / DEV_ / VAL_
  - "question"      : question text
  - "answer"        : reference answer
  - "is_impossible" : bool; unanswerable questions are dropped
  - "contexts"      : list of {"text": str, "filename": str}; the first entry is used

Output (--output_dir), written as JSONL:
  - train.jsonl            : TRAIN_* questions
  - dev.jsonl              : DEV_* questions
  - test.jsonl             : same as dev.jsonl (the dataset has no separate test split with answers)
  - all.jsonl              : every answerable question
  - test.doc_to_text.jsonl : one {"doc_id", "text"} row per context used by the test split

Each record is {"qid", "question", "answer", "context", "table", "metadata"}.

Usage:
    python scripts/data_prep/convert_nvidia_techqa_to_generic_json.py \\
        --input /path/to/nvidia_techqa_rag_eval.json --output_dir /tmp/techqa_data
"""

import argparse
import json
import os
from collections import defaultdict


def convert_row(row):
    """Convert a single nvidia TechQA row to the generic record format."""
    qid = row["id"]

    # Determine split from the ID prefix
    if qid.startswith("TRAIN_"):
        split = "train"
    elif qid.startswith("DEV_"):
        split = "dev"
    elif qid.startswith("VAL_"):
        split = "val"
    else:
        split = "unknown"

    # Context
    contexts = row.get("contexts", [])
    if contexts:
        ctx = contexts[0]
        context_text = ctx["text"]
        context_id = f"techqa_ctx_{ctx['filename']}"
        doc_filename = ctx["filename"]
    else:
        # Unanswerable — no context provided
        context_text = ""
        context_id = f"techqa_ctx_none_{qid}"
        doc_filename = None

    record = {
        "qid": f"techqa_{qid}",
        "question": row["question"],
        "answer": row["answer"],
        "context": context_text,
        "table": "",  # TechQA has no tables
        "metadata": {
            "context_id": context_id,
            "split": split,
            "original_id": qid,
            "is_impossible": row["is_impossible"],
            "doc_filename": doc_filename,
        },
    }

    return record, split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert nvidia/TechQA-RAG-Eval to generic JSONL (train/dev/test/all)."
    )
    parser.add_argument("--input", required=True,
                        help="Path to the nvidia TechQA-RAG-Eval JSON file (a list of rows).")
    parser.add_argument("--output_dir", default="/tmp/techqa_data",
                        help="Directory to write the JSONL files into.")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input) as f:
        data = json.load(f)

    print(f"Loaded {len(data)} rows from {args.input}")

    # Convert all rows
    split_records = defaultdict(list)
    all_records = []
    context_map = {}  # context_id -> text (for doc_to_text)

    skipped = 0
    for row in data:
        # Filter out unanswerable questions (no context)
        if row["is_impossible"]:
            skipped += 1
            continue

        record, split = convert_row(row)
        split_records[split].append(record)
        all_records.append(record)

        # Track unique contexts for doc_to_text
        ctx_id = record["metadata"]["context_id"]
        if record["context"] and ctx_id not in context_map:
            context_map[ctx_id] = record["context"]

    print(f"  Filtered out {skipped} unanswerable questions")

    for split, records in sorted(split_records.items()):
        print(f"  {split}: {len(records)} questions")
    print(f"  Total: {len(all_records)} questions")
    print(f"  Unique contexts: {len(context_map)}")

    def write_jsonl(path, records):
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  Written {len(records)} records to {path}")

    out = args.output_dir
    write_jsonl(os.path.join(out, "train.jsonl"), split_records.get("train", []))
    write_jsonl(os.path.join(out, "dev.jsonl"), split_records.get("dev", []))
    # Use dev as test too (nvidia doesn't have a separate test split with answers)
    write_jsonl(os.path.join(out, "test.jsonl"), split_records.get("dev", []))
    write_jsonl(os.path.join(out, "all.jsonl"), all_records)

    # Write doc_to_text for test split
    test_ctx_ids = set()
    for r in split_records.get("dev", []):
        cid = r["metadata"]["context_id"]
        if cid in context_map:
            test_ctx_ids.add(cid)

    doc_to_text_path = os.path.join(out, "test.doc_to_text.jsonl")
    with open(doc_to_text_path, "w") as f:
        for ctx_id in sorted(test_ctx_ids):
            f.write(json.dumps({"doc_id": ctx_id, "text": context_map[ctx_id]}, ensure_ascii=False) + "\n")
    print(f"  Written {len(test_ctx_ids)} doc_to_text entries to {doc_to_text_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
