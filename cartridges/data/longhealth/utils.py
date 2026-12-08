# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
import os
from typing import Dict, List, Optional
import json
from pydantic import BaseModel
import requests


class LongHealthAnswerLocation(BaseModel):
    start: List[float]
    end: List[float]


# dict_keys(['No', 'question', 'answer_a', 'answer_b', 'answer_c', 'answer_d', 'answer_e', 'correct', 'answer_location'])
class LongHealthQuestion(BaseModel):
    question_id: str
    question: str
    correct: str

    answer_a: str
    answer_b: str
    answer_c: str
    answer_d: str
    answer_e: str

    # text_id -> answer_location in that text
    answer_location: Optional[Dict[str, LongHealthAnswerLocation]]

class LongHealthPatient(BaseModel):
    patient_id: str
    texts: Dict[str, str]
    name: str 
    birthday: str
    diagnosis: str
    questions: List[LongHealthQuestion]


    
DATASET_PATH = "https://raw.githubusercontent.com/kbressem/LongHealth/refs/heads/main/data/benchmark_v5.json"


def load_longhealth_dataset(patient_ids: Optional[List[str]] = None) -> List[LongHealthPatient]:
    """Load LongHealth patients (benchmark_v5.json).

    Reads the file at $LONGHEALTH_DATA_PATH if set (for machines without internet access), otherwise
    downloads it from the public GitHub release.
    """
    local_path = os.environ.get("LONGHEALTH_DATA_PATH")
    if local_path:
        with open(local_path) as f:
            data = json.load(f)
    else:
        response = requests.get(DATASET_PATH)
        response.raise_for_status()
        data = json.loads(response.text)
    # rename no to idx
    for patient_id, row in data.items():
        for question in row["questions"]:
            question["question_id"] = patient_id + "_" + str(question["No"])

    patients = [
        LongHealthPatient(
            patient_id=patient_id,
            **row
        )
        for patient_id, row in data.items()
        if patient_ids is None or patient_id in patient_ids
    ]
    print("Num patients:", len(patients))
    return patients
