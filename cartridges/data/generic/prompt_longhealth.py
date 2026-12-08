# Adapted from the question template of LongHealth (https://github.com/kbressem/LongHealth),
# licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# Modified by Amazon.com, Inc. or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""System prompt for LongHealth (multiple choice over a patient's record)."""

LONGHEALTH_SYSTEM_PROMPT = """\
Please reference the patient medical records to answer the user's questions.
Choose the single best option and provide your answer exactly as it appears in the options.

Wrap your answer in answer tags like:
<answer>
The correct option text here
</answer>"""
