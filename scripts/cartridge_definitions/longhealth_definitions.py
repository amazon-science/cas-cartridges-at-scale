# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
import math
from typing import Literal

from cartridges.utils.training_utils import CartridgeConfig


# Full patient record token lengths (Qwen3 tokenizer, all notes concatenated)
# Measured from the LongHealth benchmark_v5.json dataset
LONGHEALTH_PATIENT_DOC_TOKENS: dict[str, int] = {
    "patient_01": 12327,
    "patient_02": 12663,
    "patient_03": 12897,
    "patient_04": 11581,
    "patient_05": 10141,
    "patient_06": 11352,
    "patient_07": 11043,
    "patient_08": 10065,
    "patient_09": 10403,
    "patient_10": 11154,
    "patient_11": 13048,
    "patient_12": 13260,
    "patient_13": 12687,
    "patient_14": 11634,
    "patient_15": 11467,
    "patient_16": 10992,
    "patient_17": 11588,
    "patient_18": 10440,
    "patient_19": 13139,
    "patient_20": 12156,
}


def longhealth_proportional(
    first_patient: int,
    num_patients: int,
    target_compression: float = 20.0,
    min_cartridge_size: int = 16,
    max_cartridge_size: int | None = None,
    page_size: int = 16,
    mode: Literal["ratio", "fixed"] = "ratio",
    fixed_size: int = 512,
    tokenizer_name: str | None = None,
) -> CartridgeConfig:
    """Creates one cartridge per patient with size proportional to their document length.

    In "ratio" mode (default), each cartridge gets ceil(doc_tokens / target_compression)
    tokens, rounded up to the nearest page_size multiple and clamped to
    [min_cartridge_size, max_cartridge_size].

    In "fixed" mode, all cartridges get the same fixed_size (for comparison baselines).

    Args:
        first_patient: First patient index (1-based).
        num_patients: Number of patients to include.
        target_compression: Desired doc_tokens / cartridge_size ratio (e.g., 20 = 5% compression).
        min_cartridge_size: Floor for cartridge size in tokens.
        max_cartridge_size: Ceiling for cartridge size in tokens (None = no cap).
        page_size: Cartridge sizes are rounded up to multiples of this value
            (use 1 to disable rounding).
        mode: "ratio" for proportional sizing, "fixed" for uniform sizing.
        fixed_size: Cartridge size when mode="fixed".
        tokenizer_name: Unused (kept for interface compatibility with generic_jsonl_cartridges_proportional).
    """
    doc_to_cartridge_id = {}
    cartridge_definitions = {}

    for idx in range(first_patient, first_patient + num_patients):
        patient_id = f"patient_{idx:02d}"
        cid = f"p{idx}"
        doc_to_cartridge_id[patient_id] = cid

        if mode == "fixed":
            size = fixed_size
        else:
            doc_tokens = LONGHEALTH_PATIENT_DOC_TOKENS.get(patient_id, 11000)
            size = math.ceil(doc_tokens / target_compression)
            size = max(min_cartridge_size, size if max_cartridge_size is None else min(max_cartridge_size, size))

        # Round up to nearest page_size multiple
        size = math.ceil(size / page_size) * page_size
        cartridge_definitions[cid] = size

    return CartridgeConfig(doc_to_cartridge_id=doc_to_cartridge_id, cartridge_definitions=cartridge_definitions)
