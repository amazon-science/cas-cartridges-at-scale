# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from typing import Optional
import logging



def seed_everything(seed: Optional[int] = None) -> Optional[int]:
    """Seed Python's, NumPy's and PyTorch's (CPU and all GPUs) random number generators."""
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


def get_logger(name: str, **kwargs) -> logging.Logger:
    import sys
    import os

    # Only add handler if we're on rank 0 or LOCAL_RANK is not set
    local_rank = os.environ.get("LOCAL_RANK", "0")
    
    logger = logging.getLogger(f"{name} [rank={local_rank}]", **kwargs)
    logger.setLevel(logging.INFO)

    if local_rank == "0":
        handler = logging.StreamHandler(sys.stdout)  # Send logs to stdout
        handler.setLevel(logging.INFO)  # Set the log level for this handler
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')  # Customize format
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger
