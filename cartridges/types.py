# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Literal

"""Strategy for handling sequences in datasets and model initialization.

Controls both dataset sequence packing and model forward pass behavior:

Dataset behavior:
- TRUNCATE: Pack sequences, allow truncation when batch exceeds max length.
  If adding an element to the current batch would exceed the seq_length,
  the element is added to a new batch instead. If an individual element's sequence
  length exceeds seq_length, it is forced to be truncated and added to a new batch on its own.
- PAD: Pack sequences, pad final batch to consistent size.
  Elements are added to the current batch until adding another would exceed seq_length.
  The current batch is then finalized, and a new batch is started. The final batch is padded
  to ensure consistent batch sizes.
- DISABLED: No sequence packing, handle batching externally.
  Sequence packing is disabled. This is useful for cases where batching is handled outside
  of this class (e.g. models that do not support sequence packing).

Model initialization behavior:
- TRUNCATE/PAD: Use sequence packing mode (with seq_ids, position_ids)
- DISABLED: Use standard mode (batch dimension, no packing metadata)
"""
if TYPE_CHECKING:
    SequenceStrategy = Literal["truncate", "pad", "disabled"]
else:
    SequenceStrategy = str
SEQUENCE_STRATEGY_TRUNCATE = "truncate"
SEQUENCE_STRATEGY_PAD = "pad"
SEQUENCE_STRATEGY_DISABLED = "disabled"

"""Strategy for compressing a full document's KV cache into a fixed-size cartridge.

- TRUNCATE: Keep only the first max_tokens tokens (default).
- MEAN_POOL: Adaptive average pooling of the full KV cache along the token dimension.
- MAX_POOL: Adaptive max pooling of the full KV cache along the token dimension.
- TOPK_NORM: Keep the tokens with the highest mean KV L2 norm across layers.
- SLIDING_WINDOW: Average overlapping sliding windows over the full cache.
"""
if TYPE_CHECKING:
    CompressionStrategy = Literal["truncate", "mean_pool", "max_pool", "topk_norm", "sliding_window"]
else:
    CompressionStrategy = str
COMPRESSION_TRUNCATE = "truncate"
COMPRESSION_MEAN_POOL = "mean_pool"
COMPRESSION_MAX_POOL = "max_pool"
COMPRESSION_TOPK_NORM = "topk_norm"
COMPRESSION_SLIDING_WINDOW = "sliding_window"
