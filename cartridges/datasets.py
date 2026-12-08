# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import asyncio
import datasets
import os
import random
from typing import Dict, List, Literal, Optional, Any, Callable, Tuple, TYPE_CHECKING
from abc import abstractmethod
from collections import deque, Counter, defaultdict
from dataclasses import dataclass


from torch.utils.data import Dataset
import torch
from transformers import PreTrainedTokenizerFast
from pydrantic import ObjectConfig, BaseConfig
import numpy as np

from cartridges.structs import Conversation, MessageDict, read_conversations
from cartridges.initialization.tokenization_utils import MODEL_TO_CHAT_TEMPLATE, MODELS_WITH_THINKING, lookup_model, model_in
from cartridges.types import SequenceStrategy, SEQUENCE_STRATEGY_PAD, SEQUENCE_STRATEGY_DISABLED, SEQUENCE_STRATEGY_TRUNCATE
from cartridges.utils import get_logger

if TYPE_CHECKING:
    from cartridges.budget_manager import BudgetManager

# SE(04/02): required to silence tokenizer warnings when using dataloders with
# multiple worker processes
os.environ["TOKENIZERS_PARALLELISM"] = "true"

logger = get_logger(__name__)

@dataclass
class TokenCounts:
    num_system_and_user_tokens: int = 0
    num_assistant_tokens: int = 0

    @property
    def num_tokens(self):
        return self.num_system_and_user_tokens + self.num_assistant_tokens

    def __add__(self, other: "TokenCounts"):
        return TokenCounts(
            num_system_and_user_tokens=self.num_system_and_user_tokens
            + other.num_system_and_user_tokens,
            num_assistant_tokens=self.num_assistant_tokens + other.num_assistant_tokens,
        )

def _base_convert_messages_to_element_retokenize(
    messages: List[Conversation.Message],
    tokenizer: PreTrainedTokenizerFast,
    message_start_tokens: dict[str, list[int]],
    message_end_tokens: dict[str, list[int]],
    message_extra_end_tokens: dict[str, list[int]],
) -> DatasetElement:
    input_ids, topk_token_ids, topk_logprobs, topk_token_idxs = [], [], [], []
    token_counts = TokenCounts()

    for i, message in enumerate(messages):
        token_ids = tokenizer.encode(message.content, add_special_tokens=False)
        token_ids += message_end_tokens[message.role] + message_extra_end_tokens[message.role]
        msg_input_ids = message_start_tokens[message.role] + token_ids

        if message.role == "assistant":
            topk_token_ids.append(token_ids)
            topk_logprobs.append(np.zeros(len(token_ids), dtype=np.float16))
            topk_token_idxs.append(np.arange(len(token_ids), dtype=np.int32) + len(input_ids) + len(message_start_tokens[message.role]))

        input_ids.extend(msg_input_ids)
    
        # FIXME: this is broken in the case that we truncate the input ids
        token_counts += TokenCounts(
            num_system_and_user_tokens=len(input_ids) if message.role == "user" else 0,
            num_assistant_tokens=len(input_ids) if message.role == "assistant" else 0,
        )

    return DatasetElement(
        input_ids=torch.tensor(input_ids, dtype=torch.long),
        topk_token_ids=torch.from_numpy(np.concatenate(topk_token_ids)),
        topk_logprobs=torch.from_numpy(np.concatenate(topk_logprobs)),
        topk_token_idxs=torch.from_numpy(np.concatenate(topk_token_idxs)),
        metadata=[],
        token_counts=token_counts,
    )



def _base_convert_messages_to_element(
    messages: List[Conversation.Message],
    message_start_tokens: dict[str, list[int]],
    message_end_tokens: dict[str, list[int]],
    message_extra_end_tokens: dict[str, list[int]],
    tokenizer: PreTrainedTokenizerFast,
) -> DatasetElement:
    input_ids, topk_token_ids, topk_logprobs, topk_token_idxs = [], [], [], []
    token_counts = TokenCounts()

    for i, message in enumerate(messages):
        if message.token_ids is None:
            # Some synthesizers may not return token ids for some messages, in which case
            # we actually need to do the retokenization. 
            msg_token_ids = tokenizer.encode(message.content, add_special_tokens=False)
        else:
            msg_token_ids = list(message.token_ids)
        msg_input_ids = message_start_tokens[message.role] + msg_token_ids
        
        end_tokens = message_end_tokens[message.role]
        # usually, messages will end with some tokenizer-specific "end" token(s) (e.g. <|endoftext|>)
        ends_with_eot = len(msg_input_ids) >= len(end_tokens) and msg_input_ids[-len(end_tokens):] == end_tokens
        if (not ends_with_eot and i < len(messages) - 1):
            # (1) if it does not, this means that the generation hit the max token limit. In 
            # this case, if we're not the last message in the conversation, we add the end 
            # tokens in, so that the next message starts with the correct tokens.
            # Otherwise, we can just leave it as is.
            msg_input_ids += end_tokens + message_extra_end_tokens[message.role]
        elif ends_with_eot and i < len(messages) - 1:
            # (2) if it does end with the eot tokens, then we need to add the extra end 
            # then we just need to add any extra end tokens that come after the 
            # eot tokens and before the next message starts.
            msg_input_ids += message_extra_end_tokens[message.role]
        elif ends_with_eot and i == len(messages) - 1:
            # (3) if we're the last message in the 
            # conversation, then we don't need to add anything.
            pass

        if message.top_logprobs is not None:
            topk_token_ids.append(message.top_logprobs.token_id)
            topk_logprobs.append(message.top_logprobs.logprobs)
            topk_token_idxs.append(message.top_logprobs.token_idx + len(input_ids) + len(message_start_tokens[message.role]))

        input_ids.extend(msg_input_ids)
    
        # FIXME: this is broken in the case that we truncate the input ids
        token_counts += TokenCounts(
            num_system_and_user_tokens=len(input_ids) if message.role == "user" else 0,
            num_assistant_tokens=len(input_ids) if message.role == "assistant" else 0,
        )

    return DatasetElement(
        input_ids=torch.tensor(input_ids, dtype=torch.long),
        topk_token_ids=torch.from_numpy(np.concatenate(topk_token_ids)),
        topk_logprobs=torch.from_numpy(np.concatenate(topk_logprobs)),
        topk_token_idxs=torch.from_numpy(np.concatenate(topk_token_idxs)),
        metadata=[],
        token_counts=token_counts,
    )

def qwen_messages_to_element(
    messages: List[Conversation.Message],
    retokenize: bool = False,
    tokenizer: PreTrainedTokenizerFast | None = None,
) -> DatasetElement:
    fn = _base_convert_messages_to_element_retokenize if retokenize else _base_convert_messages_to_element

    return fn(
        messages,
        tokenizer=tokenizer,
        message_start_tokens={
            "user": [151644, 872,198],
            "assistant": [151644, 77091,198],
            "system": [151644, 8948, 198],
        },
        message_end_tokens={
            "user": [151645],
            "assistant": [151645],
            "system": [151645],
        },
        message_extra_end_tokens={
            "user": [198],
            "assistant": [198],
            "system": [198],
        },
    )

def llama3_messages_to_element(
    messages: List[Conversation.Message],
    retokenize: bool = False,
    tokenizer: PreTrainedTokenizerFast | None = None,
) -> DatasetElement:
    fn = _base_convert_messages_to_element_retokenize if retokenize else _base_convert_messages_to_element

    return fn(
        messages,
        tokenizer=tokenizer,
        message_start_tokens={
            # "<|start_header_id|>", "user", "<|end_header_id|>", "\n\n"
            "user": [128006, 882, 128007, 271],
            # "<|start_header_id|>", "assistant", "<|end_header_id|>", "\n\n"
            "assistant": [128006, 78191, 128007, 271],
            # "<|start_header_id|>", "system", "<|end_header_id|>", "\n\n"
            "system": [128006, 9125, 128007, 271],
        },
        message_end_tokens={
            # "<|eot_id|>"
            "user": [128009],
            "assistant": [128009],
            "system": [128009],
        },
        message_extra_end_tokens={
            "user": [],
            "assistant": [],
            "system": [],
        },
    )


MODEL_TO_MESSAGE_CONVERTER = {
    "Qwen/Qwen3-0.6b": qwen_messages_to_element,
    "Qwen/Qwen3-1.7b": qwen_messages_to_element,
    "Qwen/Qwen3-4b": qwen_messages_to_element,
    "Qwen/Qwen3-8b": qwen_messages_to_element,
    "Qwen/Qwen3-14b": qwen_messages_to_element,
    "Qwen/Qwen3-32b": qwen_messages_to_element,
    "meta-llama/Llama-3.1-8B-Instruct": llama3_messages_to_element,
    "meta-llama/Llama-3.2-3B-Instruct": llama3_messages_to_element,
    "meta-llama/Llama-3.2-1B-Instruct": llama3_messages_to_element,
}
MODEL_TO_MESSAGE_CONVERTER = {k.lower(): v for k, v in MODEL_TO_MESSAGE_CONVERTER.items()}


@dataclass
class DatasetElement:
    input_ids: torch.Tensor

    metadata: list[dict[str, Any]]
    token_counts: TokenCounts

    topk_logprobs: Optional[torch.Tensor] = None
    topk_token_ids: Optional[torch.Tensor] = None
    topk_token_idxs: Optional[torch.Tensor] = None

@dataclass
class DatasetBatch:
    input_ids: torch.Tensor
    element_ids: torch.Tensor
    position_ids: torch.Tensor

    metadata: list[dict[str, Any]]
    token_counts: TokenCounts

    topk_logprobs: Optional[torch.Tensor] = None
    topk_token_ids: Optional[torch.Tensor] = None
    topk_token_idxs: Optional[torch.Tensor] = None


def msg(content, role: Literal["user"] | Literal["assistant"] | Literal["system"]):
    return {"content": content, "role": role}


class DataSource(BaseConfig):
    path: str
    # "local": a .pkl / .parquet file of conversations.
    # "local_hf": a Hugging Face `datasets` dataset saved with `save_to_disk`.
    type: Literal["local", "local_hf"]


def _prepare_data_source(source: str | DataSource) -> list[Conversation]:
    if isinstance(source, str):
        is_local = source.endswith((".pkl", ".parquet"))
        if not is_local:
            raise ValueError(
                f"Unsupported data source {source!r}: expected a local .pkl or .parquet file of conversations"
            )
        source = DataSource(path=source, type="local")

    if source.type == "local":
        data = read_conversations(source.path)
    elif source.type == "local_hf":
        data = [Conversation.from_dict(row) for row in datasets.load_from_disk(source.path).to_pandas().to_dict(orient="records")]
    else:
        raise ValueError(f"Unsupported data source type: {source.type}")

    return data


class TrainDataset(Dataset):
    """ This dataset 

    - In "truncate" mode, if adding an element to the current batch would exceed the `seq_length`, the element 
    is added to a new batch instead. However, if an individual element's sequence length exceeds `seq_length`, 
    it is forced to be truncated and added to a new batch on its own.
    
    - In "pad" mode, elements are added to the current batch until adding another would exceed `seq_length`. 
    The current batch is then finalized, and a new batch is started. The final batch is padded to ensure 
    consistent batch sizes.

    - In "disabled" mode, packing is disabled. This is useful for cases where batching is handled outside
      of this class, e.g. for models where sequence packing is not supported.

    Args:
        packing_mode (Literal["truncate", "pad"]): The mode of operation for batching, either "truncate" or "pad".
        packed_seq_length (int): The maximum allowed sequence length for each batch.
        shuffle (bool): Whether to shuffle the batches. Currently, only shuffling is supported.
    """

    class Config(ObjectConfig):
        _pass_as_config = True
        data_sources: list[str | DataSource]
        targets: Literal["logits", "tokens"] = "logits"

        sequence_strategy: SequenceStrategy = SEQUENCE_STRATEGY_PAD
        packed_seq_length: int = 2048

        # Dynamic cartridge mapping: maps document_id -> cartridge_id
        doc_to_cartridge_id: Optional[dict[str, str]] = None
        # All possible cartridge IDs for random selection
        all_cartridge_ids: Optional[list[str]] = None
        # Function to extract document_id from row
        extract_document_id: Optional[Callable[[Conversation], str]] = None
        # When True, silently skip data points whose document_id has no cartridge mapping
        skip_unmapped_documents: bool = False


    def __init__(self, config: Config, tokenizer: PreTrainedTokenizerFast, seed: int):

        self.config = config
        self.tokenizer = tokenizer
        self.seed = seed

        self.is_packing_enabled = config.sequence_strategy != SEQUENCE_STRATEGY_DISABLED
        
        self.elements: List[DatasetElement] = self._prepare_elements()
        # If packing is used, each batch is a list of element indices
        self.batches: List[List[int]] = self._prepare_batches(seed=seed) if self.is_packing_enabled else None

    def _prepare_elements(self) -> list[DatasetElement]:
        data = []
        for source in self.config.data_sources:
            data.extend(_prepare_data_source(source))

        elements = []
        cartridge_id_counts = Counter()
        skipped = 0
        for row in data:
            element = lookup_model(MODEL_TO_MESSAGE_CONVERTER, self.tokenizer.name_or_path)(
                row.messages,
                retokenize=self.config.targets == "tokens",
                tokenizer=self.tokenizer,
            )
            
            # Add cartridge_ids if mapping is configured
            if self.config.doc_to_cartridge_id and self.config.all_cartridge_ids:
                if not self.config.extract_document_id:
                    raise ValueError("extract_document_id function must be provided when using doc_to_cartridge_id")
                
                document_id = self.config.extract_document_id(row)

                # Get mapped cartridge ID
                cartridge_id = self.config.doc_to_cartridge_id.get(document_id)
                if not cartridge_id:
                    if self.config.skip_unmapped_documents:
                        skipped += 1
                        continue
                    raise ValueError(f"Could not match {document_id} to a cartridge ID ({self.config.doc_to_cartridge_id.keys()})")

                # Store the trainable cartridge ID (the mapped one)
                element.metadata.append({"trainable_cartridge_id": cartridge_id})
                cartridge_id_counts[cartridge_id] += 1
            
            elements.append(element)
        if skipped:
            logger.info(f"Skipped {skipped} samples with unmapped document IDs")
        if cartridge_id_counts:
            logger.info(f"Cartridge ID distribution: {dict(cartridge_id_counts)}")
            logger.info(f"Total unique cartridge IDs: {len(cartridge_id_counts)}")
            logger.info(f"Total samples with cartridge IDs: {sum(cartridge_id_counts.values())}")
        return elements

    def _prepare_batches(self, seed: int) -> List[List[int]]:
        """
        This function attempts to create batches of dataset elements such that the total sequence length of each batch 
        does not exceed a specified limit (`seq_length`). The batching process can operate in two modes: "truncate" 
        and "pad". 

        Note that this function does not actually handle the truncation or padding, this is left to the collate function.
        Which is applied the fly in the dataloader worker. 
        """
        batches = [] 
        elem_idxs = random.Random(seed).sample(range(len(self.elements)), len(self.elements))
        queue = deque(elem_idxs)

        curr_batch, curr_seq_len = [], 0
        while queue:
            idx = queue[0]
            elem: DatasetElement = self._get_element(idx)
            
            if curr_seq_len == 0 and len(elem.input_ids) > self.config.packed_seq_length:
                # if the current element is by itself longer than the sequence length,
                # then the only option is to truncate it. So we just add it to the batch
                # and start a new batch.
                curr_batch.append(queue.popleft())
                batches.append(curr_batch)
                curr_batch, curr_seq_len = [], 0
            elif curr_seq_len + len(elem.input_ids) > self.config.packed_seq_length:
                # when the current batch would be too long if we add the current element,
                # if we are in truncate mode, then we just add the current element to the batch
                # and start a new batch. Otherwise, we just start a new batch.
                if self.config.sequence_strategy == SEQUENCE_STRATEGY_TRUNCATE:
                    curr_batch.append(queue.popleft())
                batches.append(curr_batch)
                curr_batch, curr_seq_len = [], 0
            else:
                # otherwise, we just add the current element to the batch and continue
                curr_batch.append(queue.popleft())
                curr_seq_len += len(elem.input_ids)
        
        if curr_batch:
            # need to add the last batch
            batches.append(curr_batch)
        
        return batches

    def __len__(self):
        return len(self.batches) if self.is_packing_enabled else len(self.elements)

    def _get_element(self, elem_idx: int) -> DatasetElement:
        return self.elements[elem_idx]

    def _get_batch(self, batch_idx: int):
        elem_idxs = self.batches[batch_idx]
        elements = [self._get_element(elem_idx) for elem_idx in elem_idxs]
        return self.collate(elements)

    def __getitem__(self, index: int) -> DatasetBatch | DatasetElement:
        return self._get_batch(index) if self.is_packing_enabled else self.elements[index]

    def collate(
        self,
        batch: list[DatasetElement]
    ) -> DatasetBatch:
        """
        Collate a list of dataset elements into a single sequence of length `self.config.packed_seq_length`.
        The elements are packed into a single sequence 
        """
        if not batch:
            raise ValueError("Empty batch provided to collate function")

        input_ids, element_ids, position_ids = [], [], []
        topk_token_ids, topk_logprobs, topk_token_idxs = [], [], []
        metadatas = []
        token_counts = TokenCounts()
        curr_token_idx = 0
        for element_id, element in enumerate(batch):
            elem_input_ids = element.input_ids
            input_ids.append(elem_input_ids)
            element_ids.append(torch.full_like(elem_input_ids, element_id, dtype=torch.long))
            position_ids.append(torch.arange(len(elem_input_ids), dtype=torch.long))
            topk_token_ids.append(element.topk_token_ids)
            topk_logprobs.append(element.topk_logprobs)
            topk_token_idxs.append(element.topk_token_idxs + curr_token_idx)
            metadatas.append(element.metadata)
            token_counts += element.token_counts
            curr_token_idx += len(elem_input_ids)
        
        input_ids = torch.cat(input_ids, dim=0)
        element_ids = torch.cat(element_ids, dim=0)
        position_ids = torch.cat(position_ids, dim=0)
        topk_token_ids = torch.cat(topk_token_ids, dim=0)
        topk_logprobs = torch.cat(topk_logprobs, dim=0)
        topk_token_idxs = torch.cat(topk_token_idxs, dim=0)

        if len(input_ids) > self.config.packed_seq_length:
            # if the input ids are longer than the sequence length, 
            # we need to truncate them
            input_ids = input_ids[:self.config.packed_seq_length]
            element_ids = element_ids[:self.config.packed_seq_length]
            position_ids = position_ids[:self.config.packed_seq_length]

            # we also need to filter out any targets that are from the truncated part of
            # the input ids
            mask = topk_token_idxs < self.config.packed_seq_length
            topk_token_ids = topk_token_ids[mask]
            topk_logprobs = topk_logprobs[mask]
            topk_token_idxs = topk_token_idxs[mask]

        elif len(input_ids) < self.config.packed_seq_length:
            # if the input ids are shorter than the sequence length, we need to pad them
            # it is critical that the sequence length stays constant to avoid 
            # flex attention recompiles.
            padding = torch.full((self.config.packed_seq_length - len(input_ids),), 0, dtype=torch.long)
            input_ids = torch.cat([input_ids, padding])
            element_ids = torch.cat([element_ids, padding])
            position_ids = torch.cat([position_ids, padding])

        return DatasetBatch(
            input_ids=input_ids,
            element_ids=element_ids,
            position_ids=position_ids,
            topk_token_ids=topk_token_ids,
            topk_logprobs=topk_logprobs,
            topk_token_idxs=topk_token_idxs,
            metadata=metadatas,
            token_counts=token_counts,
        )

    def collate_batch(self, batch: List[DatasetElement]):
        """
        Collate individual dataset elements with left padding for batching.
        Used when sequence_strategy is DISABLED.

        TODO: Add support for right padding mode as an alternative to left padding.

        Returns a dictionary with padded tensors.
        """
        if not batch:
            raise ValueError("Empty batch provided to collate_batch function")

        input_ids = [element.input_ids for element in batch]

        # Pad sequences to the same length
        max_len = max(len(seq) for seq in input_ids)
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        padded_input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
        adjusted_topk_token_idxs = []
        seq_lengths = []  # Track number of tokens per sequence

        for i, inp in enumerate(input_ids):
            seq_len = len(inp)
            padding_length = max_len - seq_len

            # Left padding: place sequence at the end
            padded_input_ids[i, -seq_len:] = inp

            # Adjust token indices for left padding
            original_idxs = batch[i].topk_token_idxs
            adjusted_idxs = original_idxs + padding_length
            adjusted_topk_token_idxs.append(adjusted_idxs)

            # Track how many topk tokens this sequence contributes
            seq_lengths.append(len(original_idxs))

        return {
            "input_ids": padded_input_ids,
            "topk_token_idxs": torch.cat(adjusted_topk_token_idxs),
            "topk_token_ids": torch.cat([e.topk_token_ids for e in batch]),
            "topk_logprobs": torch.cat([e.topk_logprobs for e in batch]),
            "seq_lengths": seq_lengths  # Add sequence length tracking
        }

class LossEvalDataset(TrainDataset):
    class Config(ObjectConfig):
        _pass_as_config = True
        
        # path to a file containing conversations 
        # accepted formats are: *.parquet or *.pkl (see DataSource for the other types)
        data_source: str | DataSource

        targets: Literal["tokens"] = "tokens"

        sequence_strategy: SequenceStrategy = SEQUENCE_STRATEGY_PAD
        packed_seq_length: int = 2048

        system_prompt: str | None = None


    def _prepare_elements(self) -> list[Conversation]:
        data: list[Conversation] = []
        data = _prepare_data_source(self.config.data_source)

        elements = []
        for row in data:
            if self.config.system_prompt is not None:
                messages = [
                    Conversation.Message(role="system", content=self.config.system_prompt, token_ids=None),
                    *row.messages,
                ]
            else:
                messages = row.messages

            elements.append(lookup_model(MODEL_TO_MESSAGE_CONVERTER, self.tokenizer.name_or_path)(
                messages,
                retokenize=self.config.targets == "tokens",
                tokenizer=self.tokenizer,
            ))
        
        return elements
    

class BudgetAwareBatchIterator:
    """Yields packed batches from the currently active cartridges.

    At each optimizer-step boundary the caller swaps in a fresh set of N
    cartridges via ``BudgetManager``.  This iterator then samples examples
    **only** from those N cartridges, packs them into batches respecting
    ``packed_seq_length``, and yields ``accumulate_grad_steps`` batches
    before signalling the caller to swap again.

    This guarantees:
    - Zero swaps within an accumulation window.
    - All gradients land on GPU-resident cartridges.
    - Each cartridge is sampled uniformly across the training run.
    """

    def __init__(
        self,
        dataset: TrainDataset,
        budget_manager: "BudgetManager",
        accumulate_grad_steps: int,
        global_batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.budget_manager = budget_manager
        self.accumulate_grad_steps = accumulate_grad_steps
        self.global_batch_size = global_batch_size
        self.world_size = world_size
        self.rank = rank
        self.rng = random.Random(seed + rank)

        # Build full index: cartridge_id -> list of element indices.
        full_cid_to_idxs: dict[str, list[int]] = defaultdict(list)
        for idx, elem in enumerate(dataset.elements):
            for m in elem.metadata:
                if "trainable_cartridge_id" in m:
                    full_cid_to_idxs[m["trainable_cartridge_id"]].append(idx)
                    break

        total_full_examples = sum(len(v) for v in full_cid_to_idxs.values())

        # Every rank sees the full dataset; different seed per rank
        # ensures different sampling order. Gradients are averaged
        # via all_reduce so each example effectively contributes
        # 1/world_size of a gradient step.
        self._cid_to_idxs = dict(full_cid_to_idxs)

        # All ranks must iterate the same number of steps to avoid
        # deadlocks at all_reduce barriers.  The epoch length is based on
        # the full dataset divided by world_size so that one epoch = one
        # pass over the data globally.
        self._canonical_shard_size = (
            (total_full_examples + world_size - 1) // world_size
        )

        # All cartridge IDs (GPU + CPU).
        self._all_cids = list(self._cid_to_idxs.keys())

        # Precompute element lengths for fast packing (avoids accessing
        # full elements during batch generation).
        self._elem_lengths: list[int] = [
            len(elem.input_ids) for elem in dataset.elements
        ]

        # Compute packing ratio from exact element lengths (not a sample).
        self._avg_tokens_per_elem = sum(self._elem_lengths) / max(1, len(self._elem_lengths))
        self._packed_seq_length = dataset.config.packed_seq_length
        self._avg_elem_per_batch = max(1, int(self._packed_seq_length / self._avg_tokens_per_elem))

        # Track how many examples each cartridge has yielded for uniform coverage.
        self._cid_cursors: dict[str, int] = {cid: 0 for cid in self._all_cids}
        # Shuffled index arrays per cartridge — shuffled in-place, never copied.
        self._cid_shuffled: dict[str, list[int]] = {
            cid: list(idxs) for cid, idxs in self._cid_to_idxs.items()
        }
        self._reshuffle_all()

        shard_examples = sum(len(v) for v in self._cid_to_idxs.values())
        logger.info(
            f"BudgetAwareBatchIterator: {len(self._all_cids)} cartridges, "
            f"{shard_examples} examples/rank "
            f"(rank {rank}/{world_size}, canonical={self._canonical_shard_size}), "
            f"avg_tokens_per_elem={self._avg_tokens_per_elem:.0f}, "
            f"avg_elem_per_batch={self._avg_elem_per_batch}, "
            f"steps_per_epoch={len(self)}, "
            f"accumulate_grad_steps={accumulate_grad_steps}"
        )

    def _reshuffle_all(self):
        """Shuffle element indices within each cartridge bucket (in-place)."""
        for cid in self._all_cids:
            self.rng.shuffle(self._cid_shuffled[cid])
            self._cid_cursors[cid] = 0

    def generate_step_batches(
        self, active_cids: list[str],
    ) -> list[DatasetBatch]:
        """Generate ``accumulate_grad_steps`` batches from the active cartridges.

        Samples cartridges proportionally to their example count, then draws
        the next example from that cartridge's shuffled cursor. Packs examples
        into batches respecting ``packed_seq_length``.
        """
        target_batches = self.accumulate_grad_steps
        seq_length = self.dataset.config.packed_seq_length

        active_weights = [len(self._cid_to_idxs.get(cid, [])) for cid in active_cids]
        if not any(active_weights):
            return []

        batches: list[list[int]] = []
        curr_batch: list[int] = []
        curr_len = 0

        while len(batches) < target_batches:
            cid = self.rng.choices(active_cids, weights=active_weights, k=1)[0]
            cursor = self._cid_cursors[cid]
            bucket = self._cid_shuffled[cid]
            if cursor >= len(bucket):
                self.rng.shuffle(bucket)
                cursor = 0
            idx = bucket[cursor]
            self._cid_cursors[cid] = cursor + 1

            elem_len = self._elem_lengths[idx]
            if curr_len + elem_len > seq_length and curr_batch:
                batches.append(curr_batch)
                curr_batch, curr_len = [], 0
                if len(batches) >= target_batches:
                    break
            curr_batch.append(idx)
            curr_len += elem_len

        result = []
        for batch_idxs in batches:
            elements = [self.dataset.elements[i] for i in batch_idxs]
            result.append(self.dataset.collate(elements))

        return result

    def __len__(self) -> int:
        """Number of batches (forward passes) per epoch *for this rank*.

        Uses the canonical shard size (ceil(total / world_size)) so that
        all ranks return the same value, preventing all_reduce deadlocks.
        Rounds up so every rank sees at least 100% of its shard (with
        minor duplication from cursor wrap-around on smaller shards).
        """
        examples_per_step = self._avg_elem_per_batch * self.accumulate_grad_steps
        opt_steps = max(1, (self._canonical_shard_size + examples_per_step - 1) // examples_per_step)
        return opt_steps * self.accumulate_grad_steps


@dataclass
class GenerateEvalDatasetElement:
    input_ids: Optional[torch.Tensor]

    # messages to be used as the prompt
    prompt: List[MessageDict] | str

    answer: Optional[str]
    metadata: dict[str, Any]
    convo_id: Optional[str] = None

class ScoringMixin:
    """Mixin for GenerateEvalDataset subclasses that support scoring."""

    @abstractmethod
    async def score_one(self, pred: str, answer: str, convo_id: str) -> Tuple[str, bool, Dict[str, Any]]:
        """Score a single prediction. Returns (convo_id, score, extras)."""
        ...

    async def resolve_scores(
        self, rows: List[Dict[str, Any]], score_tasks: List[asyncio.Task],
    ) -> None:
        """Await pre-fired score tasks and backfill score/extras into rows."""
        assert len(score_tasks) == len(rows), (
            f"Mismatch: {len(score_tasks)} tasks vs {len(rows)} rows"
        )
        resolved = await asyncio.gather(*score_tasks)
        for ri, (convo_id, score, extras) in enumerate(resolved):
            assert rows[ri]["convo_id"] == convo_id, (
                f"Row/score order mismatch at index {ri}: "
                f"row convo_id={rows[ri]['convo_id']!r} vs resolved convo_id={convo_id!r}"
            )
            rows[ri]["score"] = score
            rows[ri].update(extras)


class GenerateEvalDataset(Dataset):
    class Config(ObjectConfig):
        _pass_as_config = True

        data_source: Optional[str | DataSource] = None
        cot: bool = False
    
    def __init__(self, config: Config, tokenizer: PreTrainedTokenizerFast, seed: int):
        self.config = config
        self.tokenizer = tokenizer
        self.seed = seed

        assert self.config.data_source is not None, "data_source is required for GenerateEvalDataset"
        self.data: list[Conversation] = _prepare_data_source(self.config.data_source)

    @abstractmethod
    def __getitem__(self, index: int) -> GenerateEvalDatasetElement:
        convo: Conversation = self.data[index]
        assert len(convo.messages) > 1, "Conversation must have at least 2 messages"
        assert convo.messages[-1].role == "assistant", "Last message must be assistant"

        kwargs = {}
        if model_in(MODELS_WITH_THINKING, self.tokenizer.name_or_path):
            kwargs["enable_thinking"] = self.config.cot

        input_ids = self.tokenizer.apply_chat_template(
            [
                {"role": msg.role, "content": msg.content}
                for msg in convo.messages[:-1]
            ],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=False,
            chat_template=lookup_model(MODEL_TO_CHAT_TEMPLATE, self.tokenizer.name_or_path, None),
            **kwargs,
        )

        # FSDP, aborted
        # return {
        #     'input_ids': input_ids,
        #     'prompt': [
        #         {"role": msg.role, "content": msg.content}
        #         for msg in convo.messages[:-1]
        #     ],
        #     'answer': convo.messages[-1].content,
        #     'convo_id': str(index),
        #     'metadata': {"idx": index}
        # }

        return GenerateEvalDatasetElement(
            input_ids=input_ids,    
            prompt=[
                {"role": msg.role, "content": msg.content}
                for msg in convo.messages[:-1]
            ],
            answer=convo.messages[-1].content,
            convo_id=str(index),
            metadata={"idx": index}
        )
    
    def __len__(self):
        return len(self.data)
