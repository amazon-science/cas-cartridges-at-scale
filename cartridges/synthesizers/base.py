# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
import abc
from pydrantic import ObjectConfig

from cartridges.structs import Conversation


class AsyncConvoSynthesizer(abc.ABC):

    class Config(ObjectConfig):
        _pass_as_config: bool = True

    def __init__(self, config: Config):
        self.config = config


    @abc.abstractmethod
    async def sample_convos(
        self,
        batch_idx: int,
        num_convos: int,
        total_batches: int,
    ) -> list[Conversation]:
        raise NotImplementedError()

    async def fast_forward(self, batch_sizes: list[int]) -> None:
        """Advance sampling state as if these batches had been generated, without calling any model.

        Needed by resumed runs. Resources may carry stateful samplers -- round-robin document
        cursors, note cursors, proportional pools -- whose position determines *which* documents and
        records the next batch sees. A resumed run that skipped the completed batches but left those
        cursors at zero would re-sample the beginning of the corpus and leave the tail uncovered,
        which is exactly the coverage guarantee resuming must not break.

        Only the *count* of advances matters, not their order: the concurrent producers already
        advance the cursors in a nondeterministic order within a run.

        Default is a no-op for stateless synthesizers.
        """
        return None
