# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
from pathlib import Path


def setup_output_env(output_dir):
    """Create the output directory."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
