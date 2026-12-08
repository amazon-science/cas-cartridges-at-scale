#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Convert FinQA (Chen et al., 2021) into the generic JSONL format used by cartridges.

Input (--input): one official FinQA split file, e.g. ``test.json``, ``train.json`` or
``dev.json`` from the FinQA release. It is a JSON list of examples; each example has:
  - "id"        : e.g. "Single_ETR/2016/page_23.pdf-1"; the filing is the id without the
                  "Single_"/"Double_" prefix and the "-N" question suffix
  - "pre_text"  : list of strings (text before the table)
  - "post_text" : list of strings (text after the table)
  - "table"     : list of rows; the first row is the header (first cell is blank)
  - "qa"        : {"question", "answer", "exe_ans", ...}. "exe_ans" is the numeric result
                  of the gold program and is used as the reference answer when present;
                  "answer" is the raw gold string and is kept in metadata.

Output (--output_dir), written as JSONL for the given split name (default: the input
file's stem):
  - <split>.jsonl            : one record per question
  - <split>.doc_to_text.jsonl: one {"doc_id", "text"} row per filing (synthesis corpus)

Each question record is {"qid", "question", "answer", "context", "table", "metadata"}.
  - context = pre_text + "_" + table_markdown + "_" + post_text, the same layout as the
    released cartridges FinQA files.
  - table   = the table as a pipe-format markdown table (index column first).
  - qid     = "finqa_<split>_<question index>".

Deviations from the released cartridges FinQA files (which were built by a script that is
not in this repository): context_id numbering ("finqa_<split>_ctx_<n>", n counts filings in
file order), the markdown table padding, and the company metadata fields, which are not in
the FinQA release and are omitted. Questions, answers and contexts follow the same rules.

Usage:
    python scripts/data_prep/convert_finqa_to_generic_jsonl.py \\
        --input /path/to/FinQA/dataset/test.json --output_dir /tmp/finqa_data
"""

import argparse
import json
import os
from collections import OrderedDict


def _cell(value) -> str:
    return "" if value is None else str(value).strip()


def table_to_markdown(table: list[list]) -> str:
    """Render a FinQA table (header row first) as a pipe-format markdown table with an index column."""
    if not table:
        return ""
    header = [_cell(c) for c in table[0]]
    body = [[_cell(c) for c in row] for row in table[1:]]
    ncols = max([len(header)] + [len(r) for r in body])
    header += [""] * (ncols - len(header))
    body = [r + [""] * (ncols - len(r)) for r in body]

    # Index column first, then the data columns, mirroring a pandas DataFrame with an index.
    head_cells = [""] + header
    rows = [[str(i)] + r for i, r in enumerate(body)]
    widths = [max(len(head_cells[c]), *(len(r[c]) for r in rows)) if rows else len(head_cells[c])
              for c in range(len(head_cells))]

    def fmt_row(cells):
        return "|" + "|".join(f" {cell.ljust(w)} " for cell, w in zip(cells, widths)) + "|"

    sep = "|" + "|".join(
        ("-" * (w + 1) + ":") if c == 0 else (":" + "-" * (w + 1)) for c, w in enumerate(widths)
    ) + "|"
    lines = [fmt_row(head_cells), sep] + [fmt_row(r) for r in rows]
    return "\n".join(lines)


def filing_key(example_id: str) -> str:
    """Filing identifier: strip the Single_/Double_ prefix and the trailing question suffix."""
    key = example_id
    for prefix in ("Single_", "Double_"):
        if key.startswith(prefix):
            key = key[len(prefix):]
    return key.rsplit("-", 1)[0] if "-" in key else key


def _join(lines) -> str:
    if isinstance(lines, str):
        return lines
    return "\n".join(str(x) for x in (lines or []))


def reference_answer(qa: dict) -> str:
    exe = qa.get("exe_ans")
    if exe is not None and not isinstance(exe, bool):
        return str(exe)
    if isinstance(exe, bool):
        return "1" if exe else "0"
    return _cell(qa.get("answer"))


def convert(examples: list[dict], split: str):
    filings: "OrderedDict[str, dict]" = OrderedDict()
    records = []
    for idx, ex in enumerate(examples):
        key = filing_key(ex["id"])
        if key not in filings:
            table_md = table_to_markdown(ex.get("table") or [])
            pre, post = _join(ex.get("pre_text")), _join(ex.get("post_text"))
            filings[key] = {
                "context_id": f"finqa_{split}_ctx_{len(filings)}",
                "context": f"{pre}_{table_md}_{post}",
                "table": table_md,
                "filing": key,
            }
        filing = filings[key]
        qa = ex["qa"]
        records.append({
            "qid": f"finqa_{split}_{idx}",
            "question": qa["question"],
            "answer": reference_answer(qa),
            "context": filing["context"],
            "table": filing["table"],
            "metadata": {
                "context_id": filing["context_id"],
                "split": split,
                "original_answer": _cell(qa.get("answer")),
                "filing": filing["filing"],
                "source_id": ex["id"],
            },
        })
    doc_rows = [{"doc_id": f["context_id"], "text": f["context"]} for f in filings.values()]
    return records, doc_rows


def _write_jsonl(path: str, rows) -> None:
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Written {len(rows)} rows to {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a FinQA split to generic JSONL.")
    parser.add_argument("--input", required=True, help="Official FinQA split JSON (list of examples).")
    parser.add_argument("--output_dir", default="/tmp/finqa_data", help="Output directory.")
    parser.add_argument("--split", default=None,
                        help="Split name used in ids and file names (default: input file stem).")
    return parser.parse_args()


def main():
    args = parse_args()
    split = args.split or os.path.splitext(os.path.basename(args.input))[0]
    with open(args.input) as f:
        examples = json.load(f)
    print(f"Loaded {len(examples)} questions from {args.input} (split={split})")

    os.makedirs(args.output_dir, exist_ok=True)
    records, doc_rows = convert(examples, split)
    print(f"Unique filings: {len(doc_rows)}")
    _write_jsonl(os.path.join(args.output_dir, f"{split}.jsonl"), records)
    _write_jsonl(os.path.join(args.output_dir, f"{split}.doc_to_text.jsonl"), doc_rows)


if __name__ == "__main__":
    main()
