# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
import json
from pathlib import Path

from cartridges.utils.training_utils import CartridgeConfig


def _resolve_context_ids(
    doc_texts_jsonl: Path | str | None = None,
    docid_parquet: Path | str | None = None,
) -> list[str]:
    """Extract sorted unique context_ids from doc_texts_jsonl or parquet.

    Prefers ``doc_texts_jsonl`` (reads ``doc_id`` field from each JSON line).
    Falls back to reading ``metadata.context_id`` from the parquet using
    ``iter_batches`` to avoid pyarrow nested struct chunking bugs on large files.

    Returns a sorted list of unique context_ids.
    """
    if doc_texts_jsonl is not None:
        context_ids: list[str] = []
        with open(doc_texts_jsonl) as f:
            for line in f:
                row = json.loads(line)
                context_ids.append(row["doc_id"])
        return sorted(set(context_ids))

    if docid_parquet is None:
        raise ValueError("Either doc_texts_jsonl or docid_parquet must be provided")

    import pyarrow.parquet as pq
    import pyarrow.compute as pc

    pf = pq.ParquetFile(docid_parquet)
    all_context_ids: set[str] = set()
    for batch in pf.iter_batches(batch_size=5000, columns=["metadata"]):
        cids = pc.struct_field(batch.column("metadata"), "context_id").to_pylist()
        all_context_ids.update(cids)
    return sorted(all_context_ids)


def generic_jsonl_cartridges_proportional(
    docid_parquet: Path | str, num_cartridges: int, doc_texts_jsonl: Path | str,
    target_compression: float = 2.0, min_cartridge_size: int = 16, max_cartridge_size: int | None = None,
    page_size: int = 16, tokenizer_name: str | None = None, system_size: int = 0,
    max_contexts: int | None = None, seed: int = 42,
) -> CartridgeConfig:
    """Creates cartridges with sizes proportional to their source document length.

    Each cartridge gets ``ceil(doc_tokens / target_compression)`` tokens, rounded
    up to the nearest ``page_size`` multiple and clamped to
    ``[min_cartridge_size, max_cartridge_size]``.  This ensures every document
    faces roughly the same compression ratio.

    Args:
        docid_parquet: Parquet with metadata.context_id to discover documents.
        num_cartridges: Number of cartridges (documents are bucketed into bins).
        doc_texts_jsonl: JSONL file with {"doc_id": ..., "text": ...} per document.
        target_compression: Desired ctx_tokens / cartridge_size ratio.
        min_cartridge_size: Floor for cartridge size in tokens.
        max_cartridge_size: Ceiling for cartridge size in tokens (None = no cap).
        page_size: Cartridge sizes are rounded up to multiples of this value
            (use 1 to disable rounding).
        tokenizer_name: Hugging Face tokenizer used to count document tokens (the trained model's;
            scripts/run_training.py passes it automatically).
        system_size: Optional system cartridge size.
        max_contexts: Limit number of contexts (after shuffling).
        seed: Random seed for shuffling.
    """
    import math
    import numpy as np
    from transformers import AutoTokenizer

    if tokenizer_name is None:
        raise ValueError("tokenizer_name is required: the tokenizer of the model being trained")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Load doc texts for token counting
    doc_tokens = {}
    with open(doc_texts_jsonl) as f:
        for line in f:
            row = json.loads(line)
            doc_tokens[row["doc_id"]] = len(tokenizer.encode(row["text"]))

    context_ids = _resolve_context_ids(doc_texts_jsonl=doc_texts_jsonl)

    rng = np.random.default_rng(seed=seed)
    rng.shuffle(context_ids)

    if max_contexts is not None:
        context_ids = context_ids[:max_contexts]

    doc_to_cartridge_id = {}
    cartridge_definitions = {}

    if system_size > 0:
        doc_to_cartridge_id["system"] = "system"
        cartridge_definitions["system"] = system_size

    for cart_idx, bucket in enumerate(np.array_split(context_ids, num_cartridges)):
        cid = f"doc_{cart_idx}"
        # Size based on the longest document in the bucket
        max_doc_tokens = max((doc_tokens.get(ctx_id, 512) for ctx_id in bucket), default=512)
        size = math.ceil(max_doc_tokens / target_compression)
        size = max(min_cartridge_size, size)
        if max_cartridge_size is not None:
            size = min(max_cartridge_size, size)
        # Round up to nearest page_size multiple for paged KV-cache compatibility
        size = math.ceil(size / page_size) * page_size
        for context_id in bucket:
            doc_to_cartridge_id[context_id] = cid
        cartridge_definitions[cid] = size

    return CartridgeConfig(doc_to_cartridge_id=doc_to_cartridge_id, cartridge_definitions=cartridge_definitions)

