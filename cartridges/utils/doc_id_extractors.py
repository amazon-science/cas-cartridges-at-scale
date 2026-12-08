# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Document ID extraction utilities used at training time.

The extractors operate on ``Conversation`` objects and are used by
``run_training.py`` to map each training example to its cartridge.
"""

import re
from typing import Callable

from cartridges.structs import Conversation

# ---------------------------------------------------------------------------
# Training-time extractors  (Conversation -> document_id str)
# ---------------------------------------------------------------------------

def extract_document_id_longhealth(row: Conversation) -> str:
    """Extract patient_id from LongHealth data."""
    patient_match = re.search(r"ID:\s*(patient_\d+)", row.metadata["initial_system_prompt"], flags=re.DOTALL)
    if not patient_match:
        raise ValueError(
            f"Could not extract patient ID from initial_system_prompt: {row.metadata['initial_system_prompt']}"
        )
    return patient_match.group(1)


def extract_document_id_generic_jsonl(row: Conversation) -> str:
    """Extract context_id from generic JSONL data."""
    return row.metadata["context_id"]


DOCUMENT_ID_EXTRACTORS: dict[str, Callable[[Conversation], str]] = {
    "longhealth": extract_document_id_longhealth,
    "generic_jsonl": extract_document_id_generic_jsonl,
}
