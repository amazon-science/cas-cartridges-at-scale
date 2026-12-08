# Derived from HazyResearch Cartridges (https://github.com/HazyResearch/cartridges),
# Copyright 2021 The Meerkat Team, licensed under the Apache License, Version 2.0 (see THIRD-PARTY-LICENSES).
# This file was modified by Amazon.com, Inc. or its affiliates; the modified file remains under Apache-2.0.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import asyncio
import json
import os
from pathlib import Path
import math

import time
from typing import Optional

from pydrantic import RunConfig
from pydantic import Field
import tqdm

from cartridges.synthesizers.base import AsyncConvoSynthesizer
from cartridges.structs import Conversation, read_conversations, write_conversations
from cartridges.utils import get_logger


logger = get_logger(__name__)


class SynthesizeConfig(RunConfig):

    # the configuration for the synthesizer to use for the dataset
    # if you're not sure what to use, you should use `cartridges.synthesizers.SelfStudySynthesizer`.
    # however, you can also use your own synthesizer by subclassing `AsyncConvoSynthesizer`
    # and implementing the `sample_convos` method.
    # See scripts/synthesize.py for a driver.
    synthesizer: AsyncConvoSynthesizer.Config
    
    # total number of conversation to synthesize 
    num_samples: int

    # ─── Batching & parallelism ──────────────────────────────────────────────
    # A "batch" is a set of conversations conditioned on the same context chunk.
    #
    # question_batch_size : number of seed prompts (sharing one context) per model-A call.
    # answer_batch_size   : number of questions model-B answers per call.
    # max_question_parallel : number of concurrent model-A (producer) workers.
    # max_answer_parallel   : number of concurrent model-B (consumer) workers.
    #
    # In coupled mode (decouple_a_b=False) only question_batch_size and
    # max_question_parallel are used (A and B run together per batch).
    question_batch_size: int = 4
    answer_batch_size: int = 4
    max_question_parallel: int = 128
    max_answer_parallel: int = 1024

    worker_timeout: int = 6 * 60  # only allow six minutes between completed batches

    # Producer-consumer decoupling: when enabled (and the synthesizer supports it),
    # model-A (question generation) and model-B (answer generation) run in separate
    # worker pools connected by a queue. This prevents model-B (fast, local GPUs)
    # from idling while model-A (slow, often remote) generates questions.
    decouple_a_b: bool = True
    producer_queue_maxsize: int = 2048

    # --- BEGIN CONFIGURATIONS FOR LOGGING AND SAVING  ---

    # name of the run, will be used to name the run directory where the generated dataset
    # is saved
    name: Optional[str] = "synthesize"

    # this is the root directory for outputs, a subdirectory will be created for the run
    # based on "name"
    output_dir: Optional[str] = Field(default=os.environ.get("CARTRIDGES_OUTPUT_DIR", "."))

    # --- END CONFIGURATIONS FOR LOGGING AND SAVING  ---

    # ─── Resumability ────────────────────────────────────────────────────────
    # Checkpoint completed question-batches so an interrupted run picks up where it left off
    # instead of starting from zero (otherwise rows accumulate in memory and `dataset.parquet`
    # is written only after the last batch).
    resume: bool = True

    # Flush every N completed question-batches. This bounds the work lost to a preemption
    # (N batches) against the number of shard files produced (total_batches / N).
    checkpoint_every_n_batches: int = 8

    def _checkpoint_dir(self) -> Path:
        """Where partial results live.

        Deliberately under `output_dir`, NOT `run_dir`: pydrantic derives
        `run_dir = output_dir/launch_id/run_id` with a timestamped launch_id, so run_dir is
        DIFFERENT on every restart and a checkpoint written there could never be found again.
        `output_dir` is identical across restarts of the same job.

        The subdirectory is keyed by a hash of the settings that determine what gets generated,
        so a job that reuses an output_dir with different settings starts clean instead of
        silently mixing incompatible rows.
        """
        return Path(self.output_dir) / "_checkpoints" / self._checkpoint_key()

    def _checkpoint_key(self) -> str:
        import hashlib

        # Only the fields that change WHAT is generated. Deliberately excludes parallelism,
        # logging and `checkpoint_every_n_batches` -- changing those must not invalidate work
        # already done.
        identity = {
            "num_samples": self.num_samples,
            "question_batch_size": self.question_batch_size,
            "answer_batch_size": self.answer_batch_size,
            "decouple_a_b": self.decouple_a_b,
            "synthesizer": self.synthesizer.to_dict(),
        }
        blob = json.dumps(identity, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def _load_checkpoint(self) -> tuple[list[Conversation], set[int]]:
        """Return (rows, completed batch indices) from a previous attempt.

        A shard is only trusted if its sibling entry in `progress.jsonl` is present AND the shard
        file reads back cleanly -- a run killed mid-flush can leave a truncated parquet. A shard
        that fails to read is dropped along with its batch indices, so those batches are simply
        regenerated. That is the whole point of the manifest ordering in `_flush_checkpoint`:
        the shard is written and fsynced BEFORE its batches are recorded as done.
        """
        ckpt_dir = self._checkpoint_dir()
        progress_path = ckpt_dir / "progress.jsonl"
        if not progress_path.exists():
            return [], set()

        rows: list[Conversation] = []
        done: set[int] = set()
        n_dropped = 0
        with progress_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    # Last line can be a partial write if the process died mid-append.
                    n_dropped += 1
                    continue
                shard = ckpt_dir / entry["shard"]
                try:
                    shard_rows = read_conversations(str(shard))
                # Deliberately NARROW. A truncated parquet surfaces as OSError or
                # pyarrow.lib.ArrowInvalid (a ValueError subclass); a bare `except Exception` also
                # ate a NameError from a missing import and reported every shard as corrupt, which
                # turned resume into a silent no-op that still looked like it was working.
                except (OSError, ValueError) as e:
                    logger.warning(
                        "Checkpoint shard %s unreadable (%s: %s) — dropping its %d batches, "
                        "they will be regenerated",
                        entry["shard"], type(e).__name__, e, len(entry["batches"]),
                    )
                    n_dropped += 1
                    continue
                rows.extend(shard_rows)
                done.update(entry["batches"])

        logger.info(
            "Resuming from %s: %d batches already done, %d rows recovered%s",
            ckpt_dir, len(done), len(rows),
            f", {n_dropped} shard(s) dropped as incomplete" if n_dropped else "",
        )
        return rows, done

    def _flush_checkpoint(
        self, ckpt_dir: Path, shard_idx: int, rows: list[Conversation], batches: list[int]
    ) -> None:
        """Write one shard of rows, then record its batches as done.

        ORDER MATTERS. The shard is written and fsynced first, and only then is the manifest line
        appended. If we die between the two, `_load_checkpoint` sees no manifest entry and those
        batches are redone -- wasteful but correct. The reverse order would mark batches complete
        whose rows were never durably stored, silently shrinking the dataset.
        """
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        shard_name = f"shard_{shard_idx:05d}.parquet"
        write_conversations(rows, ckpt_dir / shard_name)

        entry = {"shard": shard_name, "batches": sorted(batches), "n_rows": len(rows)}
        with (ckpt_dir / "progress.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
            f.flush()
            os.fsync(f.fileno())
        logger.info(
            "Checkpointed %d rows from %d batches to %s", len(rows), len(batches), shard_name
        )


    def _warn_unused_args(self, synthesizer, use_decoupled: bool):
        """Emit warnings when configured args are inert for the active path.

        Different combinations of coupling and client types use different
        subsets of the config. This surfaces silently-ignored settings.
        """
        # --- Coupled mode: answer-side knobs are ignored ---
        if not use_decoupled:
            # In coupled mode, A and B run together per batch using
            # question_batch_size + max_question_parallel. The answer-side
            # parallelism/batch settings have no effect.
            if self.answer_batch_size != self.question_batch_size:
                logger.warning(
                    "answer_batch_size=%d is ignored in coupled mode "
                    "(decouple_a_b=False); model-B reuses the question batch. "
                    "Set decouple_a_b=True to control answer batching separately.",
                    self.answer_batch_size,
                )
            if self.max_answer_parallel != self.max_question_parallel:
                logger.warning(
                    "max_answer_parallel=%d is ignored in coupled mode "
                    "(decouple_a_b=False); only max_question_parallel=%d controls "
                    "worker count. Set decouple_a_b=True to control answer parallelism.",
                    self.max_answer_parallel, self.max_question_parallel,
                )
            if self.producer_queue_maxsize != 256:
                logger.warning(
                    "producer_queue_maxsize=%d is ignored in coupled mode "
                    "(no producer-consumer queue).",
                    self.producer_queue_maxsize,
                )

        # --- Client-type specific warnings ---
        # The OpenAI-compatible client dispatches each chat as an independent HTTP request
        # (no server-side prefix-sharing). batch_size still groups dispatch but
        # gives no prefix-share speedup.
        def _client_type(client) -> Optional[str]:
            return getattr(getattr(client, "config", None), "type", None) or getattr(client, "type", None)

        client_b = getattr(synthesizer, "client", None)
        client_a = getattr(synthesizer, "client_a", None)

        b_type = _client_type(client_b)
        a_type = _client_type(client_a)

        if b_type == "openai" and self.answer_batch_size > 1:
            logger.warning(
                "Model-B uses the openai client: answer_batch_size=%d chats are "
                "sent as independent requests (no prefix-sharing). The batch size "
                "still bounds per-call dispatch but yields no shared-context speedup.",
                self.answer_batch_size,
            )
        if a_type == "openai" and self.question_batch_size > 1:
            logger.warning(
                "Model-A uses the openai client: question_batch_size=%d contexts are "
                "sent as independent requests (no prefix-sharing).",
                self.question_batch_size,
            )

    def run(self):
        assert self.name is not None

        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        assert self.run_dir is not None
        self.run_dir = Path(self.run_dir)
        logger.info(f"Generating dataset with run dir: {self.run_dir}")

        total_batches = math.ceil(self.num_samples / self.question_batch_size)

        synthesizer = self.synthesizer.instantiate()
        use_decoupled = (
            self.decouple_a_b
            and hasattr(synthesizer, "_supports_decoupled")
            and synthesizer._supports_decoupled()
        )
        if self.decouple_a_b and not use_decoupled:
            logger.warning(
                "decouple_a_b=True but synthesizer does not support decoupling "
                "(requires no tools + max_rounds=1). Falling back to coupled mode."
            )

        self._warn_unused_args(synthesizer, use_decoupled)

        # ── Resume ────────────────────────────────────────────────────────
        # Only the decoupled path is checkpointed: it is the one used for long jobs (and the only
        # one with a per-batch completion boundary to key a checkpoint on). Say so rather than
        # letting `resume=True` imply protection the coupled path does not have.
        resumed_rows: list[Conversation] = []
        done_batches: set[int] = set()
        if self.resume:
            if use_decoupled:
                resumed_rows, done_batches = self._load_checkpoint()
            else:
                logger.warning(
                    "resume=True but the coupled path is not checkpointed — this run is "
                    "all-or-nothing."
                )

        if use_decoupled:
            logger.info("Running in decoupled producer-consumer mode")
            new_rows: list[Conversation] = asyncio.run(
                self._run_decoupled_batches(
                    total_batches=total_batches,
                    synthesizer=synthesizer,
                    done_batches=done_batches,
                ),
            )
            all_rows = resumed_rows + new_rows
        else:
            all_rows = asyncio.run(
                self._run_async_batches_with_queue(total_batches=total_batches),
            )

        logger.info(f"Generation done, starting to save {len(all_rows)} rows to artifact")
        if not all_rows:
            raise RuntimeError(
                "Synthesis produced no conversations: every batch failed (see the errors logged above)."
            )

        output_dir = self.run_dir / "artifact"
        # exist_ok: a bare mkdir() raised FileExistsError on any re-entry into the save step.
        output_dir.mkdir(exist_ok=True)
        final_output_path = output_dir / "dataset.parquet"
        write_conversations(all_rows, final_output_path)

        logger.info(f"Final output saved to {final_output_path}")

        # Also save per-seed-type splits (avoids pyarrow nested struct issues with large single files)
        seed_type_groups: dict[str, list[Conversation]] = {}
        for row in all_rows:
            st = (row.metadata or {}).get("seed_type", "unknown")
            seed_type_groups.setdefault(st, []).append(row)
        for seed_type, rows in seed_type_groups.items():
            split_path = output_dir / f"dataset_{seed_type}.parquet"
            write_conversations(rows, split_path)
            logger.info(f"  Saved {len(rows)} rows to {split_path.name}")

        stats = self._synthesis_stats(all_rows, seed_type_groups)
        stats_path = output_dir / "synthesis_stats.json"
        stats_path.write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
        logger.info(f"Synthesis stats saved to {stats_path}")

    def _synthesis_stats(
        self,
        all_rows: list[Conversation],
        seed_type_groups: dict[str, list[Conversation]],
    ) -> dict[str, float]:
        """Compute post-synthesis statistics (written to synthesis_stats.json).

        Aggregated keys:
          - overall_summary/total_examples, .../num_docs_with_examples, .../docs_without_examples
          - overall_summary/examples_per_doc_{min,max,avg,std}
          - overall_summary/output_length_avg

        Per seed_type keys:
          - seed_type_{name}/count
          - seed_type_{name}/examples_per_doc_{min,max,avg,std}
          - seed_type_{name}/output_length_avg
          - seed_type_{name}/docs_without_examples
        """
        import statistics
        from collections import Counter

        # ── Aggregated stats ──────────────────────────────────────────────
        doc_counts: Counter = Counter()
        output_lengths: list[int] = []
        input_lengths: list[int] = []
        empty_outputs: int = 0

        for row in all_rows:
            meta = row.metadata or {}
            context_id = meta.get("context_id", "unknown")
            doc_counts[context_id] += 1

            # Input length = system prompt length (the context fed to model-B)
            input_lengths.append(len(row.system_prompt))

            assistant_msgs = [m for m in row.messages if m.role == "assistant"]
            if assistant_msgs:
                content = assistant_msgs[-1].content
                if not content or not content.strip():
                    empty_outputs += 1
                else:
                    output_lengths.append(len(content))
            else:
                empty_outputs += 1

        counts = list(doc_counts.values())
        metrics: dict[str, float] = {
            "overall_summary/total_examples": len(all_rows),
            "overall_summary/num_docs_with_examples": len(doc_counts),
        }
        if counts:
            metrics["overall_summary/examples_per_doc_min"] = min(counts)
            metrics["overall_summary/examples_per_doc_max"] = max(counts)
            metrics["overall_summary/examples_per_doc_avg"] = statistics.mean(counts)
            metrics["overall_summary/examples_per_doc_std"] = statistics.stdev(counts) if len(counts) > 1 else 0.0
        if output_lengths:
            metrics["overall_summary/output_length_avg"] = statistics.mean(output_lengths)
        if input_lengths:
            metrics["overall_summary/input_length_avg"] = statistics.mean(input_lengths)
        metrics["overall_summary/empty_outputs"] = empty_outputs

        # Docs with zero representation
        input_doc_ids = self._get_input_doc_ids()
        if input_doc_ids:
            missing_docs = input_doc_ids - set(doc_counts.keys())
            metrics["overall_summary/num_input_docs"] = len(input_doc_ids)
            metrics["overall_summary/docs_without_examples"] = len(missing_docs)

        # ── Per seed_type stats ───────────────────────────────────────────
        for seed_type, rows in seed_type_groups.items():
            safe_name = seed_type.replace(" ", "_")
            st_doc_counts: Counter = Counter()
            st_output_lengths: list[int] = []

            for row in rows:
                meta = row.metadata or {}
                context_id = meta.get("context_id", "unknown")
                st_doc_counts[context_id] += 1
                assistant_msgs = [m for m in row.messages if m.role == "assistant"]
                if assistant_msgs:
                    content = assistant_msgs[-1].content
                    if content:
                        st_output_lengths.append(len(content))

            metrics[f"seed_type_{safe_name}/count"] = len(rows)

            st_counts = list(st_doc_counts.values())
            if st_counts:
                metrics[f"seed_type_{safe_name}/examples_per_doc_min"] = min(st_counts)
                metrics[f"seed_type_{safe_name}/examples_per_doc_max"] = max(st_counts)
                metrics[f"seed_type_{safe_name}/examples_per_doc_avg"] = statistics.mean(st_counts)
                metrics[f"seed_type_{safe_name}/examples_per_doc_std"] = statistics.stdev(st_counts) if len(st_counts) > 1 else 0.0

            if st_output_lengths:
                metrics[f"seed_type_{safe_name}/output_length_avg"] = statistics.mean(st_output_lengths)

            if input_doc_ids:
                st_missing = input_doc_ids - set(st_doc_counts.keys())
                metrics[f"seed_type_{safe_name}/docs_without_examples"] = len(st_missing)

        logger.info("Synthesis stats: %d metrics", len(metrics))
        return metrics

    def _get_input_doc_ids(self) -> set[str]:
        """Try to read input doc_ids from the resource's input file."""
        try:
            resource_config = self.synthesizer
            if hasattr(resource_config, 'resources') and resource_config.resources:
                for res_cfg in resource_config.resources:
                    if hasattr(res_cfg, 'input_jsonl') and res_cfg.input_jsonl:
                        input_doc_ids = set()
                        with open(res_cfg.input_jsonl, encoding="utf-8") as f:
                            for line in f:
                                row_data = json.loads(line.strip())
                                did = row_data.get("doc_id") or row_data.get("metadata", {}).get("context_id")
                                if did:
                                    input_doc_ids.add(did)
                        return input_doc_ids
        except Exception as e:
            logger.warning("Could not read input doc ids: %s", e)
        return set()

    async def _run_decoupled_batches(
        self,
        total_batches: int,
        synthesizer: "AsyncConvoSynthesizer",
        done_batches: Optional[set[int]] = None,
    ) -> list[Conversation]:
        """Producer-consumer pipeline: model-A producers feed a queue of
        answer-sized sub-batches that model-B consumers drain one at a time.

        Producers split each model-A output into ``answer_batch_size`` chunks
        and push them individually, so a free consumer immediately picks up the
        next available sub-batch rather than waiting for a whole producer batch.

        - Producers call ``sample_questions`` (context sampling + model-A).
        - Each producer batch is split into answer-sized sub-batches.
        - Consumers pull a single sub-batch, call ``answer_questions``, emit rows.

        Per-step timing and counts are emitted in the periodic "[synth]" heartbeat.
        """
        await synthesizer.setup()

        n_producers = self.max_question_parallel
        n_consumers = self.max_answer_parallel
        logger.info(
            f"Decoupled mode: {n_producers} producers (model-A, qbatch={self.question_batch_size}), "
            f"{n_consumers} consumers (model-B, abatch={self.answer_batch_size}), "
            f"queue_maxsize={self.producer_queue_maxsize}"
        )

        def _batch_size_of(batch_idx: int) -> int:
            return min(
                self.question_batch_size,
                self.num_samples - batch_idx * self.question_batch_size,
            )

        # ── Resume: skip completed batches, then realign the samplers ─────────
        done_batches = set(done_batches or ())
        todo = [i for i in range(total_batches) if i not in done_batches]
        if done_batches:
            # MUST happen before any producer starts. Resources hold document/note cursors and
            # proportional pools whose position decides which records the next batch sees; leaving
            # them at zero would re-cover the head of the corpus and never reach the tail.
            await synthesizer.fast_forward(
                [_batch_size_of(i) for i in sorted(done_batches)]
            )
            logger.info(
                "Resume: skipping %d/%d completed batches, %d remaining",
                len(done_batches), total_batches, len(todo),
            )

        batch_queue: asyncio.Queue = asyncio.Queue()
        for batch_idx in todo:
            batch_queue.put_nowait(batch_idx)

        # Answer-sized sub-batches produced by model-A, waiting for model-B.
        # Bounded for backpressure so producers don't run arbitrarily ahead.
        subbatch_queue: asyncio.Queue = asyncio.Queue(maxsize=self.producer_queue_maxsize)

        producers_done = asyncio.Event()
        # Total sub-batches pushed by producers. Only stable once producers_done.
        subbatches_produced = 0

        # ── Counters (accumulated in hot path, reported by monitor) ──
        _producer_step = 0
        _consumer_step = 0
        _cumulative_qa_pairs = 0
        _cumulative_questions = 0
        # Running sums for averaging between monitor intervals
        _sum_model_a_time = 0.0
        _sum_model_b_time = 0.0
        _count_model_a = 0
        _count_model_b = 0

        def _split_questions(questions: dict, parent_batch_idx: int) -> list[dict]:
            convos = questions["convos"]
            contexts = questions["contexts"]
            metas = questions["metas"]
            batch_id = questions["batch_id"]
            abs_ = self.answer_batch_size
            return [
                {
                    "batch_id": f"{batch_id}.{i // abs_}",
                    # Carried explicitly so the consumer can tell when every sub-batch of a
                    # producer batch is answered -- that is the boundary a checkpoint is keyed on.
                    # An explicit field beats re-parsing it out of batch_id.
                    "parent_batch_idx": parent_batch_idx,
                    "convos": convos[i : i + abs_],
                    "contexts": contexts[i : i + abs_],
                    "metas": metas[i : i + abs_],
                }
                for i in range(0, len(convos), abs_)
            ]

        async def producer(worker_id: int):
            nonlocal subbatches_produced, _producer_step, _cumulative_questions, _sum_model_a_time, _count_model_a
            while True:
                try:
                    batch_idx = batch_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                batch_size = _batch_size_of(batch_idx)
                try:
                    questions = await synthesizer.sample_questions(
                        batch_idx, batch_size, total_batches
                    )
                    stats = questions.get("stats", {}) if questions else {}
                    subs = _split_questions(questions, batch_idx) if questions else []
                    # Record the expected sub-batch count BEFORE pushing any of them, otherwise a
                    # fast consumer could finish sub-batch 1 of 3 while `expected` is still unset
                    # and declare the batch complete.
                    if subs:
                        subbatches_expected[batch_idx] = len(subs)
                    else:
                        # Model-A produced nothing parseable. Mark the batch done with zero rows so
                        # a resumed run does not retry it forever.
                        _complete_batch(batch_idx, [])
                    for sub in subs:
                        subbatches_produced += 1
                        await subbatch_queue.put(sub)  # blocks when queue is full
                    apbar.total = subbatches_produced
                    apbar.refresh()
                    # Surface queue depth so an apparently "stalled" question bar
                    # is recognizable as backpressure (queue full) vs a real hang.
                    pbar.set_postfix(
                        queued=subbatch_queue.qsize(),
                        produced=subbatches_produced,
                        refresh=False,
                    )

                    # ── Track model-A stats (reported by monitor, not per-step) ──
                    _producer_step += 1
                    _cumulative_questions += stats.get("num_questions_parsed", 0)
                    _sum_model_a_time += stats.get("model_a_time", 0.0)
                    _count_model_a += 1
                except Exception as e:
                    logger.error(
                        f"Producer {worker_id}: model-A failed for batch {batch_idx}: "
                        f"{type(e).__name__}: {e}",
                        exc_info=True,
                    )
                finally:
                    batch_queue.task_done()
                    pbar.update(1)

        # Track in-flight model-B calls for diagnostics
        _inflight_consumers = 0
        _max_inflight = 0

        async def consumer(worker_id: int):
            nonlocal _consumer_step, _cumulative_qa_pairs, _inflight_consumers, _max_inflight, _sum_model_b_time, _count_model_b
            while True:
                # Stop only when producers are done AND the queue is drained
                if producers_done.is_set() and subbatch_queue.empty():
                    break
                try:
                    sub = await asyncio.wait_for(subbatch_queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                batch_id = sub.get("batch_id", "?")
                _inflight_consumers += 1
                _max_inflight = max(_max_inflight, _inflight_consumers)
                logger.debug(
                    "[consumer %d] start sub-batch %s (in-flight=%d, qsize=%d)",
                    worker_id, batch_id, _inflight_consumers, subbatch_queue.qsize(),
                )
                try:
                    rows, stats = await synthesizer.answer_questions(sub)
                    all_rows.extend(rows)
                    _record_subbatch(sub["parent_batch_idx"], rows)

                    # ── Track model-B stats (reported by monitor, not per-step) ──
                    _consumer_step += 1
                    _cumulative_qa_pairs += stats.get("num_qa_pairs", 0)
                    _sum_model_b_time += stats.get("model_b_time", 0.0)
                    _count_model_b += 1
                except Exception as e:
                    logger.error(
                        f"Consumer {worker_id}: model-B failed for sub-batch {batch_id}: "
                        f"{type(e).__name__}: {e}",
                        exc_info=True,
                    )
                finally:
                    _inflight_consumers -= 1
                    subbatch_queue.task_done()
                    apbar.update(1)
                    apbar.set_postfix(
                        qa_pairs=_cumulative_qa_pairs,
                        queued=subbatch_queue.qsize(),
                        inflight=_inflight_consumers,
                        refresh=False,
                    )

        all_rows: list[Conversation] = []

        # ── Checkpoint bookkeeping ────────────────────────────────────────────
        # A producer batch is only "done" once EVERY sub-batch it fanned out has been answered,
        # so rows are held per parent batch until that is true. All of the helpers below are
        # SYNCHRONOUS on purpose: asyncio gives them atomicity against the other consumers for
        # free, which is what makes the shard write safe without a lock.
        ckpt_dir = self._checkpoint_dir()
        subbatches_expected: dict[int, int] = {}
        subbatches_seen: dict[int, int] = {}
        pending_rows: dict[int, list[Conversation]] = {}
        flush_rows: list[Conversation] = []
        flush_batches: list[int] = []
        # Continue shard numbering after any recovered shards so a resumed run cannot clobber them.
        shard_counter = len(list(ckpt_dir.glob("shard_*.parquet"))) if ckpt_dir.exists() else 0

        def _flush(force: bool = False) -> None:
            nonlocal shard_counter, flush_rows, flush_batches
            if not flush_batches:
                return
            if not force and len(flush_batches) < self.checkpoint_every_n_batches:
                return
            self._flush_checkpoint(ckpt_dir, shard_counter, flush_rows, flush_batches)
            shard_counter += 1
            flush_rows = []
            flush_batches = []

        def _complete_batch(batch_idx: int, rows: list[Conversation]) -> None:
            flush_rows.extend(rows)
            flush_batches.append(batch_idx)
            _flush()

        def _record_subbatch(batch_idx: int, rows: list[Conversation]) -> None:
            pending_rows.setdefault(batch_idx, []).extend(rows)
            subbatches_seen[batch_idx] = subbatches_seen.get(batch_idx, 0) + 1
            expected = subbatches_expected.get(batch_idx)
            if expected is not None and subbatches_seen[batch_idx] >= expected:
                _complete_batch(batch_idx, pending_rows.pop(batch_idx, []))
                subbatches_seen.pop(batch_idx, None)
                subbatches_expected.pop(batch_idx, None)

        # Progress bars count only the work THIS attempt has to do, so a resumed run does not
        # look stalled at 40% forever.
        pbar = tqdm.tqdm(total=len(todo), desc="Question batches", unit="qbatch", position=0)
        # Answer-batch (consumer) progress. total is unknown up front because the
        # number of sub-batches depends on how many questions model-A parses, so
        # we grow the total as producers push and track completions separately.
        apbar = tqdm.tqdm(total=0, desc="Answer batches  ", unit="abatch", position=1)

        producer_tasks = [asyncio.create_task(producer(i)) for i in range(n_producers)]
        consumer_tasks = [asyncio.create_task(consumer(i)) for i in range(n_consumers)]

        async def mark_producers_done():
            await asyncio.gather(*producer_tasks, return_exceptions=True)
            producers_done.set()

        # Periodic INFO heartbeat. tqdm bars do not render into non-interactive log
        # files, so without this a backpressured run looks frozen. Logs queue
        # depth, in-flight consumers, cumulative throughput and mean model latencies.
        async def monitor(interval: float = 15.0):
            nonlocal _sum_model_a_time, _count_model_a, _sum_model_b_time, _count_model_b
            _prev_qa_pairs = 0
            _prev_questions = 0
            _prev_time = time.time()
            while not (producers_done.is_set() and subbatch_queue.empty()):
                now = time.time()
                dt = now - _prev_time
                qa_per_s = (_cumulative_qa_pairs - _prev_qa_pairs) / dt if dt > 0 else 0
                q_per_s = (_cumulative_questions - _prev_questions) / dt if dt > 0 else 0
                _prev_qa_pairs = _cumulative_qa_pairs
                _prev_questions = _cumulative_questions
                _prev_time = now

                # Mean model latencies since the last heartbeat, then reset
                avg_a = (_sum_model_a_time / _count_model_a) if _count_model_a > 0 else 0.0
                avg_b = (_sum_model_b_time / _count_model_b) if _count_model_b > 0 else 0.0
                _sum_model_a_time = 0.0
                _count_model_a = 0
                _sum_model_b_time = 0.0
                _count_model_b = 0
                logger.info(
                    "[synth] qbatches=%d/%d | subbatches: produced=%d done=%d queued=%d inflight=%d "
                    "| questions=%d qa_pairs=%d | throughput: %.1f qa/s, %.1f q/s "
                    "| avg latency: model-A %.2fs, model-B %.2fs",
                    pbar.n, total_batches, subbatches_produced, apbar.n,
                    subbatch_queue.qsize(), _inflight_consumers,
                    _cumulative_questions, _cumulative_qa_pairs,
                    qa_per_s, q_per_s, avg_a, avg_b,
                )
                await asyncio.sleep(interval)

        producers_monitor = asyncio.create_task(mark_producers_done())
        heartbeat = asyncio.create_task(monitor())

        # Wait for all producers to finish, then for consumers to drain the queue.
        await producers_monitor
        await asyncio.gather(*consumer_tasks, return_exceptions=True)
        heartbeat.cancel()
        pbar.close()
        apbar.close()

        # Flush the tail so the last (< checkpoint_every_n_batches) batches are recorded too.
        # Batches still in `pending_rows` are ones whose model-B call failed for at least one
        # sub-batch; they are deliberately NOT marked done, so a resumed run retries them.
        _flush(force=True)
        if pending_rows:
            logger.warning(
                "%d batch(es) had failed sub-batches and were not checkpointed (%s...) — a "
                "resumed run will regenerate them",
                len(pending_rows), sorted(pending_rows)[:5],
            )

        await synthesizer.cleanup()
        logger.info(
            "Decoupled synthesis complete: %d sub-batches produced, %d rows generated, "
            "%d cumulative QA pairs (max consumers in-flight=%d). Checkpoints: %s",
            subbatches_produced, len(all_rows), _cumulative_qa_pairs, _max_inflight, ckpt_dir,
        )
        return all_rows

    async def _run_async_batches_with_queue(
        self, 
        total_batches: int
    ) -> list[Conversation]:
        """Run batches using a queue for better control."""
        all_rows: list[Conversation] = []
        
        # Create queue of batch indices
        batch_queue = asyncio.Queue()
        for batch_idx in range(total_batches):
            batch_queue.put_nowait(batch_idx)
        
        # Results queue
        results_queue = asyncio.Queue()
        
        logger.info("Instantiating convo generator...")
        synthesizer = self.synthesizer.instantiate()
        await synthesizer.setup()  # this is needed to run async steps like starting MCP clients
        
        async def worker(worker_id: int):
            """Worker that processes batches from the queue.""" 
            
            while True:
                try:
                    # Get batch with timeout
                    batch_idx = await asyncio.wait_for(
                        batch_queue.get(), 
                        timeout=1.0
                    )
                except asyncio.TimeoutError:
                    break
                
                logger.debug(f"Processing batch {batch_idx}")
                batch_rows = await _process_batch_async(
                    batch_idx=batch_idx,
                    total_batches=total_batches,
                    synthesizer=synthesizer,
                    config=self,
                )
                await results_queue.put((batch_idx, batch_rows))
                logger.debug(f"Batch {batch_idx} completed")
                batch_queue.task_done()
        
        
        # Start workers
        workers = [
            asyncio.create_task(worker(i))
            for i in range(self.max_question_parallel)
        ]
        
        # Collect results with progress tracking
        completed_batches = 0
        with tqdm.tqdm(total=total_batches, desc="Processing batches") as pbar:
            while completed_batches < total_batches:
                batch_idx, batch_rows = await asyncio.wait_for(
                    results_queue.get(),
                    timeout=self.worker_timeout
                )
                all_rows.extend(batch_rows)
                completed_batches += 1
                pbar.update(1)

        
        # Wait for all workers to finish
        await asyncio.gather(*workers, return_exceptions=True)
                    
        # Clean up synthesizer and its tools
        await synthesizer.cleanup()
        logger.info("Synthesizer cleanup completed successfully")

        return all_rows

async def _process_batch_async(
    batch_idx: int,
    total_batches: int,
    synthesizer: AsyncConvoSynthesizer,
    config: SynthesizeConfig,
) -> list[Conversation]:
    batch_size = min(
        config.question_batch_size,
        config.num_samples - batch_idx * config.question_batch_size,
    )

    try:
        convos = await synthesizer.sample_convos(batch_idx, batch_size, total_batches)
    except Exception as e:
        logger.error(
            f"\n{'='*60}\n"
            f"Error processing batch {batch_idx + 1}/{total_batches}\n"
            f"Exception Type: {type(e).__name__}\n"
            f"Exception Message: {e}\n"
            f"{'-'*60}\n"
            f"Full Traceback:\n",
            exc_info=True
        )
        return []

    return convos
