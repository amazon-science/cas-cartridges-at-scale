# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
import abc
from dataclasses import dataclass
import itertools
from typing import Optional

from pydrantic import ObjectConfig
import torch
import torch.nn as nn

from cartridges.utils import get_logger
from cartridges.utils.cart_io import load_cart  # .safetensors or legacy .pt

logger = get_logger(__name__)


@dataclass
class AttnConfig:
    n_layers: int
    n_heads: int
    head_dim: int


CARTRIDGE_SEQ_ID = -1


class TrainableCache(nn.Module):
    """A trainable packed cache for generation with FlexAttention.

    The cache must do two things, which a standard Hugging Face cache does not:

    - Keep track of sequence membership of the cache and expose it to the model via
    the seq_ids method. The model will use this once per forward pass to construct
    the appropriate block mask.
    - Keep track of keys and values and expose them to the model in a packed manner via
    the update method.

    Args:
        config: The attention configuration.
        init_keys (list[torch.Tensor], optional): A `config.n_layers` length list of
            trainable keys for the cache, should be of shape (1, n_heads, num_tokens, head_dim).
        init_values (list[torch.Tensor]): A `config.n_layers` length list of
            trainable values for the cache, should be of shape (1, n_heads, num_tokens, head_dim).
        num_frozen_tokens (int): The number of tokens at the beginning of the cache that
            are frozen (never trained).
    """

    _KV_AXES = ("both", "keys", "values")

    def __init__(
        self,
        config: AttnConfig,
        init_keys: list[torch.Tensor] = None,
        init_values: list[torch.Tensor] = None,
        num_frozen_tokens: int = 0,
    ):
        super().__init__()
        self.config = config
        self._keys = [None] * config.n_layers  # runtime keys, one tensor per layer
        self._values = [None] * config.n_layers  # runtime values, one tensor per layer
        self._num_tokens = 0

        assert (init_keys is None) == (init_values is None)
        if init_keys is None:
            self._initialize_empty()
        else:
            self._initialize_with_tensors(init_keys, init_values, num_frozen_tokens)

    def _initialize_empty(self):
        """Initialize an empty cache."""
        self._num_trainable_tokens, self._num_frozen_tokens = 0, 0
        self.frozen_keys, self.frozen_values = None, None
        self.trainable_keys, self.trainable_values = None, None
        self._seq_ids = None
        self._init_seq_ids = None

    def _initialize_with_tensors(self, init_keys, init_values, num_frozen_tokens):
        """Initialize cache with provided tensors."""
        self._num_init_tokens = init_keys[0].shape[2]
        self._num_frozen_tokens = num_frozen_tokens
        self._num_trainable_tokens = self._num_init_tokens - num_frozen_tokens
        assert len(init_keys) == self.config.n_layers == len(init_values)

        self._validate_init_tensors(init_keys, init_values)
        self._initialize_seq_ids()
        self._create_parameter_lists(init_keys, init_values, num_frozen_tokens)
        self._log_initialization_info()

    def _validate_init_tensors(self, init_keys, init_values):
        """Validate initialization tensors."""
        for vec in itertools.chain(init_keys, init_values):
            assert vec.shape == (1, self.config.n_heads, self._num_init_tokens, self.config.head_dim)

    def _initialize_seq_ids(self):
        """Initialize sequence ID tracking.

        The first `num_frozen_tokens + num_trainable_tokens` tokens are part of the cartridge
        and are attended to by all tokens, so they get CARTRIDGE_SEQ_ID.
        """
        _seq_ids = torch.full(
            (self._num_init_tokens,),
            fill_value=CARTRIDGE_SEQ_ID,
            dtype=torch.long,
        )
        self.register_buffer("_init_seq_ids", _seq_ids)
        self.register_buffer("_seq_ids", _seq_ids)  # .to moves the tensor to the correct device

    def _create_parameter_lists(self, init_keys, init_values, num_frozen_tokens):
        """Create parameter lists for frozen and trainable parameters."""
        if num_frozen_tokens > 0:
            self.frozen_keys = nn.ParameterList(
                [nn.Parameter(k[:, :, :num_frozen_tokens].contiguous()) for k in init_keys]
            )
            self.frozen_values = nn.ParameterList(
                [nn.Parameter(v[:, :, :num_frozen_tokens].contiguous()) for v in init_values]
            )
        else:
            self.frozen_keys = []
            self.frozen_values = []

        # Set frozen parameters to not require gradients
        for param in itertools.chain(self.frozen_keys, self.frozen_values):
            if param is not None:
                param.requires_grad = False

        self.trainable_keys = nn.ParameterList(
            [nn.Parameter(k[:, :, num_frozen_tokens:].contiguous()) for k in init_keys]
        )
        self.trainable_values = nn.ParameterList(
            [nn.Parameter(v[:, :, num_frozen_tokens:].contiguous()) for v in init_values]
        )

    # ── KV-axis freeze: train the keys but not the values, or the other way round ──
    #
    # Keys and values are already separate ParameterLists, so the freeze is `requires_grad = False`
    # on one side. The geometry of the cache does not change, and the written cartridge has the
    # same format either way.
    #
    # In attention, the KEYS decide how a cartridge is addressed and the VALUES decide what it
    # delivers once addressed. Freezing one side asks which of the two a trained cartridge needs
    # to change.

    def freeze_kv_axis(self, trainable: str):
        """Train only one side of the (keys, values) pair. Call once, after construction.

        `trainable` is "keys" (values are frozen), "values" (keys are frozen), or "both".
        The freeze is structural: no gradient is produced for a frozen tensor, so the optimizer
        allocates no moments for it.
        """
        if trainable not in self._KV_AXES:
            raise ValueError(f"trainable_kv must be one of {self._KV_AXES}, got {trainable!r}")

        self._kv_axis_trainable = trainable
        if trainable == "both":
            return

        frozen = list(self._kv_frozen_tensors())
        for _label, p in frozen:
            p.requires_grad = False

        # Reference copy of the held side, so `assert_kv_axis_unchanged` can prove the freeze held.
        # Kept on CPU so it does not inflate GPU memory.
        self._kv_axis_backup = [p.detach().cpu().clone() for _label, p in frozen]

        n_trainable = sum(
            1
            for plist in (self.trainable_keys, self.trainable_values)
            for p in (plist or [])
            if p is not None and p.requires_grad
        )
        logger.info(
            f"kv axis freeze: training {trainable}; froze {len(frozen)} tensors, "
            f"{n_trainable} still trainable ({self._num_trainable_tokens} columns each, "
            f"geometry unchanged)"
        )

    @property
    def kv_axis_trainable(self) -> str:
        return getattr(self, "_kv_axis_trainable", "both")

    def _kv_frozen_tensors(self):
        """Every trainable tensor the current freeze should be holding, re-derived from the live lists.

        Recomputed on each call rather than cached as references, so `assert_kv_axis_unchanged`
        notices if a parameter list was rebuilt after the freeze.
        """
        trainable = self.kv_axis_trainable
        if trainable == "both":
            return
        frozen_side = {"keys": "values", "values": "keys"}[trainable]
        plist = self.trainable_values if frozen_side == "values" else self.trainable_keys
        for i, p in enumerate(plist or []):
            if p is not None:
                yield f"trainable_{frozen_side}[{i}]", p

    @torch.no_grad()
    def assert_kv_axis_unchanged(self, atol: float = 0.0):
        """Raise if the held side of the KV pair moved. An acceptance check, not a debug aid."""
        backup = getattr(self, "_kv_axis_backup", None)
        if backup is None:
            return

        live = list(self._kv_frozen_tensors())
        if len(live) != len(backup):
            raise AssertionError(
                f"kv axis freeze: {len(live)} tensors should be frozen but the reference copy has "
                f"{len(backup)}; the parameter lists were rebuilt after the freeze"
            )
        for (label, cur), ref in zip(live, backup):
            if cur is None or ref is None:
                continue
            if cur.requires_grad:
                raise AssertionError(
                    f"frozen {label} has requires_grad=True; it is being trained. Check nothing "
                    f"reassigned requires_grad by parameter index."
                )
            delta = (cur.data - ref.to(cur.device)).abs().max().item()
            if delta > atol:
                raise AssertionError(
                    f"frozen {label} moved by {delta:.3e}; the kv axis freeze is not holding "
                    f"(trainable={self.kv_axis_trainable})"
                )

    def _log_initialization_info(self):
        """Log initialization information."""
        logger.debug(f"num_trainable_tokens: {self._num_trainable_tokens}, num_frozen_tokens: {self._num_frozen_tokens}")

    @property
    def cart_width(self) -> int:
        """Trainable width of this cartridge."""
        return self._num_trainable_tokens

    def num_effective_trainable_params(self) -> int:
        """Number of parameters that currently require gradients."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def iter_kv_tensors(self):
        """Every trainable KV tensor (keys and values), for diagnostics."""
        if self.trainable_keys is None:
            return
        for k, v in zip(self.trainable_keys, self.trainable_values):
            if k is not None:
                yield k
            if v is not None:
                yield v

    @torch.no_grad()
    def load_cart_kv_(self, loaded_keys: list, loaded_values: list):
        """Copy checkpoint KV back into the trainable parameters, in place."""
        for k, lk in zip(self.trainable_keys, loaded_keys):
            if k is not None and lk is not None:
                k.data.copy_(lk.data)
        for v, lv in zip(self.trainable_values, loaded_values):
            if v is not None and lv is not None:
                v.data.copy_(lv.data)

    @torch.compiler.disable
    def update(
        self,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
        new_seq_ids: torch.Tensor,
        layer_idx: int,
        skip_append: bool = False,
    ):
        """Update the cache with new keys and values while maintaining sequence contiguity.

        Args:
            new_keys: (1, num_heads, seq_len, head_dim) tensor of new keys
            new_values: (1, num_heads, seq_len, head_dim) tensor of new values
            new_seq_ids: (seq_len,) tensor of sequence ids for the new tokens
            layer_idx: index of the layer in the model.
            skip_append: if True, do not append the new keys and values to the cache,
                just return the concatenation of the new_keys and values.
        """
        assert new_seq_ids.shape[0] == new_keys.shape[2]
        assert new_seq_ids.shape[0] == new_values.shape[2]

        if layer_idx == 0 and not skip_append:
            # we assume the same seq ids at every layer. This allows us to create
            # a single block mask for the entire model.
            if self._seq_ids is None:
                self._seq_ids = new_seq_ids
            else:
                self._seq_ids = torch.cat([self._seq_ids, new_seq_ids], dim=0)
            self._num_tokens += new_keys.shape[2]

        keys = [new_keys]
        values = [new_values]

        if self._keys[layer_idx] is not None:
            # Concatenate along sequence dimension while maintaining contiguous sequences
            keys = [self._keys[layer_idx]] + keys
            values = [self._values[layer_idx]] + values

        if not skip_append:
            self._keys[layer_idx] = torch.cat(keys, dim=2)
            self._values[layer_idx] = torch.cat(values, dim=2)

        if self._num_trainable_tokens > 0 and self.trainable_keys[layer_idx] is not None:
            keys = [self.trainable_keys[layer_idx]] + keys
            values = [self.trainable_values[layer_idx]] + values

        if self._num_frozen_tokens > 0 and len(self.frozen_keys) > 0 and self.frozen_keys[layer_idx] is not None:
            keys = [self.frozen_keys[layer_idx]] + keys
            values = [self.frozen_values[layer_idx]] + values

        if self._num_trainable_tokens == 0 and self._num_frozen_tokens == 0:
            return self._keys[layer_idx], self._values[layer_idx]

        return torch.cat(keys, dim=2), torch.cat(values, dim=2)

    def num_tokens(self) -> int:
        """Get the sequence length of the cache."""
        return self._num_frozen_tokens + self._num_trainable_tokens + self._num_tokens

    def num_cartridge_tokens(self) -> int:
        """Get the number of tokens in the cartridge."""
        return self._num_frozen_tokens + self._num_trainable_tokens

    def num_real_cartridge_tokens(self) -> int:
        """Get the real (unpadded) number of cartridge tokens for correct RoPE position offset."""
        if hasattr(self, '_num_real_tokens') and self._num_real_tokens is not None:
            return self._num_real_tokens
        return self.num_cartridge_tokens()

    def seq_ids(self) -> torch.Tensor:
        """Returns the sequence ids of the cache."""
        return self._seq_ids

    def clear(self):
        self._keys = [None] * self.config.n_layers
        self._values = [None] * self.config.n_layers
        self._num_tokens = 0
        self._seq_ids = self._init_seq_ids

    def save(self, path: str, page_size: int = 16):
        """Saves the keys and values to the specified path."""
        total = self.num_cartridge_tokens()
        if total % page_size != 0:
            logger.warning(f"Total number of physical tokens ({total}) is not divisible by page size ({page_size})!")
        data = {
            "trainable_keys": self.trainable_keys,
            "trainable_values": self.trainable_values,
            "frozen_keys": self.frozen_keys,
            "frozen_values": self.frozen_values,
        }
        if hasattr(self, '_num_real_tokens') and self._num_real_tokens is not None:
            data["rope_offset"] = self._num_real_tokens
        torch.save(data, path)

    @classmethod
    def _load_and_validate_checkpoint(cls, path: str, device: Optional[str] = None):
        """Shared checkpoint loading and validation logic."""
        if not isinstance(path, str):
            raise TypeError(f"path must be a string, got {type(path)}")
        checkpoint = load_cart(path, map_location=device)

        # Ensure necessary keys are in the checkpoint
        for key in ["trainable_keys", "trainable_values", "frozen_keys", "frozen_values"]:
            if key not in checkpoint:
                raise KeyError(f"Key '{key}' not found in checkpoint")

        return checkpoint

    @classmethod
    def _extract_dimensions(cls, checkpoint):
        """Extract n_layers, n_heads, head_dim, and num_frozen_tokens from checkpoint."""
        n_layers = len(checkpoint["trainable_keys"])
        reference_tensor = checkpoint["trainable_keys"][0]

        n_heads = reference_tensor.size(1)
        head_dim = reference_tensor.size(3)

        if len(checkpoint["frozen_keys"]) != n_layers:
            raise AssertionError("Mismatch in number of layers between trainable and fixed keys")

        if checkpoint["frozen_keys"]:
            if (
                checkpoint["frozen_keys"][0].size(1) != n_heads
                or checkpoint["frozen_keys"][0].size(3) != head_dim
            ):
                raise AssertionError("Mismatch in head configuration between trainable and fixed keys")

        num_frozen_tokens = checkpoint["frozen_keys"][0].size(2) if checkpoint["frozen_keys"] else 0
        return n_layers, n_heads, head_dim, num_frozen_tokens

    @classmethod
    def _reconstruct_init_tensors(cls, checkpoint):
        """Reconstruct init_keys and init_values (frozen | trainable) from a checkpoint."""
        def _reconstruct_tensor_list(frozen_list, trainable_list):
            result = []
            for frozen, trainable in zip(frozen_list, trainable_list):
                if frozen is not None and trainable is not None:
                    result.append(torch.cat([frozen, trainable], dim=2).contiguous())
                elif trainable is not None:
                    result.append(trainable)
                else:
                    raise ValueError("Both frozen and trainable tensors are None")
            return result

        init_keys = _reconstruct_tensor_list(checkpoint["frozen_keys"], checkpoint["trainable_keys"])
        init_values = _reconstruct_tensor_list(checkpoint["frozen_values"], checkpoint["trainable_values"])
        return init_keys, init_values

    @classmethod
    def from_pretrained(cls, path: str, device: Optional[str] = None):
        checkpoint = cls._load_and_validate_checkpoint(path, device)
        n_layers, n_heads, head_dim, num_frozen_tokens = cls._extract_dimensions(checkpoint)

        config = AttnConfig(n_layers=n_layers, n_heads=n_heads, head_dim=head_dim)
        init_keys, init_values = cls._reconstruct_init_tensors(checkpoint)

        return cls(
            config=config,
            init_keys=init_keys,
            init_values=init_values,
            num_frozen_tokens=num_frozen_tokens,
        )


def create_trainable_cache(
    config: AttnConfig,
    init_keys: list[torch.Tensor] = None,
    init_values: list[torch.Tensor] = None,
    num_frozen_tokens: int = 0,
) -> TrainableCache:
    """Create a TrainableCache from per-layer key/value tensors."""
    return TrainableCache(config, init_keys, init_values, num_frozen_tokens)


class KVCacheFactory(abc.ABC):
    class Config(ObjectConfig):
        _pass_as_config = True

        # SE (03/26): we freeze the first token to prevent forgetting
        num_frozen_tokens: int = 1

    def __init__(self, config: Config):
        self.config = config

    @abc.abstractmethod
    def initialize_kv_cache(
        self, tokenizer, model, attn_config: AttnConfig
    ) -> TrainableCache:
        raise NotImplementedError()
