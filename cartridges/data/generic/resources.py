# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Resource for generic JSONL datasets.

Each line in the JSONL file must have at minimum:
  - ``context`` – the document text (str) OR a list of note dicts (list[dict])
  - ``qid``     – unique identifier (used as metadata)

When ``context`` is a string, it is formatted via ``system_prompt_template``
with ``{context}`` as the only variable. Fully backward compatible.

When ``context`` is a list of dicts, a ``context_formatter`` function is called.
The formatter receives all notes, the row metadata, and any extra kwargs from
``context_formatter_kwargs``. It returns a dict of template variables that are
then passed to ``system_prompt_template.format(**variables)``.

Built-in formatters (registered in ``CONTEXT_FORMATTERS``):
  - "default": samples N notes, optionally chunks them, returns {"context": joined_text}
  - "longhealth": samples N notes, returns {"context": ..., "name": ..., "patient_id": ...,
    "birthday": ..., "diagnosis": ..., "num_notes": ..., "notes": ...}

System prompt template shortcuts (use as ``system_prompt_template`` value):
  - "<LONGHEALTH>": expands to the longhealth patient record template
  - "<DEFAULT>": expands to "Below is a document excerpt:\\n\\n{context}"

Optional fields (``question``, ``answer``, etc.) are stored in metadata but
not used during synthesis.
"""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from cartridges.data.resources import Resource, sample_seed_prompts, SEED_TYPES
from cartridges.utils import get_logger

logger = get_logger(__name__)


# ─── System prompt template shortcuts ────────────────────────────────────────
# Keywords that auto-expand to recommended templates for each task.

SYSTEM_PROMPT_TEMPLATE_SHORTCUTS: Dict[str, str] = {
    "<LONGHEALTH>": (
        "Below is a section of {name}'s medical record (ID: {patient_id}). \n"
        "They were born on {birthday} and have the following diagnosis: {diagnosis}.\n"
        "The patients medical record consists of {num_notes} notes.\n"
        "{notes}"
    ),
    "<FINQA>": "Below is a financial document excerpt:\n\n{context}",
    "<DEFAULT>": "Below is a document excerpt:\n\n{context}",
}


def resolve_system_prompt_template(template: str) -> str:
    """Resolve template shortcuts (e.g. '<LONGHEALTH>') to their full template string."""
    upper = template.strip().upper()
    if upper in SYSTEM_PROMPT_TEMPLATE_SHORTCUTS:
        return SYSTEM_PROMPT_TEMPLATE_SHORTCUTS[upper]
    return template


# ─── Context formatters ──────────────────────────────────────────────────────
#
# Each formatter receives:
#   notes: list[dict]       – all notes for this document (the full list)
#   metadata: dict          – row-level metadata from the JSONL
#   **kwargs                – all context_formatter_kwargs from config
#
# It must return: (template_vars: dict[str, Any], extra_metadata: dict[str, Any])
#
# template_vars are passed to system_prompt_template.format(**template_vars).
# At minimum, template_vars should contain "context" for backward compat.
# The formatter is responsible for sampling, chunking, and formatting.

ContextFormatter = Callable[..., tuple[Dict[str, Any], Dict[str, Any]]]


def _chunk_note_text(text: str, max_chars: Optional[int]) -> str:
    """Truncate text to a random window of max_chars if needed."""
    if max_chars is None or len(text) <= max_chars:
        return text
    start_idx = random.randint(0, len(text) - max_chars)
    return f"... {text[start_idx:start_idx + max_chars]} ..."


def default_formatter(
    notes: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    *,
    note_text_field: str = "text",
    min_notes_per_prompt: int = 1,
    max_notes_per_prompt: int = 1,
    max_chars_per_note: Optional[int] = None,
    **kwargs: Any,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Default formatter: sample N notes, optionally chunk, join with newlines.

    Returns template_vars with key "context" (the joined text).
    """
    num_notes = random.randint(
        min_notes_per_prompt,
        min(max_notes_per_prompt, len(notes)),
    )
    sampled = random.sample(notes, num_notes)

    parts = []
    sampled_note_ids = []
    for note in sampled:
        text = _chunk_note_text(note.get(note_text_field, ""), max_chars_per_note)
        parts.append(text)
        if "note_id" in note:
            sampled_note_ids.append(note["note_id"])

    template_vars = {"context": "\n\n".join(parts)}
    extra_metadata = {"sampled_note_ids": sampled_note_ids, "num_notes_sampled": num_notes}
    return template_vars, extra_metadata


def longhealth_formatter(
    notes: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    *,
    note_text_field: str = "text",
    min_notes_per_prompt: int = 1,
    max_notes_per_prompt: int = 1,
    max_chars_per_note: Optional[int] = None,
    **kwargs: Any,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Format notes with patient metadata, returning template variables.

    Returns template_vars with keys: context, name, patient_id, birthday,
    diagnosis, num_notes, notes. This allows system_prompt_template to use
    any combination of these fields.
    """
    num_notes = random.randint(
        min_notes_per_prompt,
        min(max_notes_per_prompt, len(notes)),
    )
    sampled = random.sample(notes, num_notes)

    note_parts = []
    sampled_note_ids = []
    for note in sampled:
        note_id = note.get("note_id", "unknown")
        text = _chunk_note_text(note.get(note_text_field, ""), max_chars_per_note)
        note_parts.append(f"<{note_id}>\n{text}\n</{note_id}>")
        sampled_note_ids.append(note_id)

    notes_str = "\n".join(note_parts)

    # Build the full context string as well (for simple {context} templates)
    name = metadata.get("name", "Unknown")
    patient_id = metadata.get("patient_id", "unknown")
    birthday = metadata.get("birthday", "unknown")
    diagnosis = metadata.get("diagnosis", "unknown")

    full_context = (
        f"Below is a section of {name}'s medical record "
        f"(ID: {patient_id}). \n"
        f"They were born on {birthday} and have the following "
        f"diagnosis: {diagnosis}.\n"
        f"The patients medical record consists of {num_notes} notes.\n"
        f"{notes_str}"
    )

    template_vars = {
        "context": full_context,
        "name": name,
        "patient_id": patient_id,
        "birthday": birthday,
        "diagnosis": diagnosis,
        "num_notes": num_notes,
        "notes": notes_str,
    }
    extra_metadata = {"sampled_note_ids": sampled_note_ids, "num_notes_sampled": num_notes}
    return template_vars, extra_metadata


CONTEXT_FORMATTERS: Dict[str, ContextFormatter] = {
    "default": default_formatter,
    "longhealth": longhealth_formatter,
}


# ─── Resource ────────────────────────────────────────────────────────────────


class GenericJsonlResource(Resource):
    class Config(Resource.Config):
        input_jsonl: str
        seed_prompts: List[SEED_TYPES] = ["question", "summarization", "use_case"]
        context_field: str = "context"
        system_prompt_template: str = "Below is a document excerpt:\n\n{context}"
        # "proportional_to_notes" weights each document by its RECORD COUNT, which makes per-record
        # coverage exactly uniform. "proportional_to_length" weights by `max(1, round(chars/min_chars))`,
        # which is coarse for short documents.
        sampling_strategy: Literal[
            "random", "uniform", "proportional_to_length", "proportional_to_notes"
        ] = "random"
        sampling_seed: int = 42
        # Split a STRING context into records ("notes") on this separator, so record-structured
        # views (a list of facts / preferences) get the multi-note treatment instead of being
        # dumped whole into every prompt. `None` keeps the legacy behaviour.
        #
        # As a single string the generator sees every record in every prompt and picks on its own
        # which to ask about; split + round-robin makes per-record coverage controllable.
        context_field_split: Optional[str] = None
        # Drop split records shorter than this (strips separator artefacts / stray whitespace).
        context_split_min_chars: int = 1
        # How notes are chosen WITHIN a document. "random" is the legacy `random.sample`, which
        # gives coupon-collector coverage; "uniform" rotates a per-document cursor so every record
        # is used before any is reused — i.e. K passes over R records is exactly K*R/n prompts.
        note_sampling_strategy: Literal["random", "uniform"] = "random"

        # Multi-note context settings (only used when context is list[dict])
        context_formatter: str = "default"
        context_formatter_kwargs: Dict[str, Any] = {}

    def __init__(self, config: Config):
        self.config = config
        self._is_multi_note = False

        # Resolve template shortcuts
        self.config.system_prompt_template = resolve_system_prompt_template(
            self.config.system_prompt_template
        )

        if config.context_formatter not in CONTEXT_FORMATTERS:
            raise ValueError(
                f"Unknown context_formatter '{config.context_formatter}'. "
                f"Available: {list(CONTEXT_FORMATTERS.keys())}"
            )
        self._formatter = CONTEXT_FORMATTERS[config.context_formatter]

        grouped: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"context": None, "context_id": "", "qids": [], "metadata": {}}
        )
        with Path(config.input_jsonl).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line.strip())
                if config.context_field not in row:
                    raise ValueError(
                        f"Row missing field '{config.context_field}': {list(row.keys())}"
                    )
                context_id = row.get("doc_id")
                if not context_id:
                    context_id = row.get("metadata", {}).get("context_id")
                if not context_id:
                    raise ValueError(
                        f"Row missing 'doc_id' and 'metadata.context_id'. "
                        f"Available keys: {list(row.keys())}. "
                        f"Input file must have a 'doc_id' field for each document."
                    )
                raw_context = row[config.context_field]

                # Optional: turn a record-structured string into notes so the note machinery
                # (formatter sampling, round-robin, per-note coverage) applies.
                if config.context_field_split and isinstance(raw_context, str):
                    pieces = [
                        s.strip() for s in raw_context.split(config.context_field_split)
                    ]
                    pieces = [
                        s for s in pieces if len(s) >= config.context_split_min_chars
                    ]
                    raw_context = [
                        {"note_id": f"{context_id}::rec{i}", "text": s}
                        for i, s in enumerate(pieces)
                    ]

                if isinstance(raw_context, list):
                    self._is_multi_note = True

                grouped[context_id]["context"] = raw_context
                grouped[context_id]["context_id"] = context_id
                grouped[context_id]["metadata"] = row.get("metadata", {})
                if qid := row.get("qid"):
                    grouped[context_id]["qids"].append(qid)

        self.docs = list(grouped.values())
        logger.info(
            f"Loaded {len(self.docs)} unique documents from {config.input_jsonl} "
            f"(multi_note={self._is_multi_note})"
        )

        self._rng = random.Random(config.sampling_seed)

        # Round-robin state
        self._rr_idx: int = 0
        # Per-document note cursor for note_sampling_strategy="uniform". Keyed by context_id so
        # each document rotates through its OWN records independently of the others.
        self._note_rr: Dict[str, int] = {}
        if config.sampling_strategy == "uniform":
            self._rng.shuffle(self.docs)

        # Proportional-to-length state
        if config.sampling_strategy == "proportional_to_notes":
            if not self._is_multi_note:
                raise ValueError(
                    "sampling_strategy='proportional_to_notes' needs a multi-note context: pass "
                    "context_field_split (or a list-valued context_field). Without notes there is "
                    "nothing to weight by."
                )
            n_recs = [max(1, len(d["context"])) for d in self.docs]
            # INTERLEAVED, not blocked: pass p takes one slot from every document that still has
            # records left, so consecutive slots rotate across documents. Each doc still appears
            # exactly n_recs[i] times per cycle, but a run that dies half way through has visited
            # ~half of EVERY document rather than all of the first few and none of the rest.
            # (proportional_to_length shuffles instead, which only spreads on average.)
            self._pool = [
                d
                for p in range(max(n_recs))
                for d, r in zip(self.docs, n_recs)
                if p < r
            ]
            logger.info(
                f"proportional_to_notes: pool={len(self._pool)} entries over {len(self.docs)} docs "
                f"(records/doc min={min(n_recs)}, max={max(n_recs)}), interleaved"
            )
        if config.sampling_strategy == "proportional_to_length":
            lengths = [self._doc_length(doc) for doc in self.docs]
            min_len = max(min(lengths), 1)
            weights = [max(1, round(l / min_len)) for l in lengths]
            self._pl_cycle: List[int] = []
            for i, w in enumerate(weights):
                self._pl_cycle.extend([i] * w)
            self._rng.shuffle(self._pl_cycle)
            self._pl_idx: int = 0
            logger.info(
                f"Proportional-to-length sampling: cycle length={len(self._pl_cycle)}, "
                f"min_repeats=1, max_repeats={max(weights)}, "
                f"docs={len(self.docs)}"
            )

    def _doc_length(self, doc: Dict[str, Any]) -> int:
        """Compute effective length of a document for sampling weights."""
        ctx = doc["context"]
        if isinstance(ctx, list):
            text_field = self.config.context_formatter_kwargs.get("note_text_field", "text")
            return sum(len(note.get(text_field, "")) for note in ctx)
        return len(ctx)

    def _sample_doc(self) -> Dict[str, Any]:
        if self.config.sampling_strategy == "uniform":
            doc = self.docs[self._rr_idx % len(self.docs)]
            self._rr_idx += 1
            return doc
        if self.config.sampling_strategy == "proportional_to_notes":
            doc = self._pool[self._rr_idx % len(self._pool)]
            self._rr_idx += 1
            return doc
        if self.config.sampling_strategy == "proportional_to_length":
            idx = self._pl_cycle[self._pl_idx % len(self._pl_cycle)]
            self._pl_idx += 1
            return self.docs[idx]
        return random.choice(self.docs)

    def _build_context(self, doc: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
        """Build the context string from a document.

        For string context: formats via system_prompt_template with {context}.
        For list context: calls formatter to get template_vars, then formats.
        """
        ctx = doc["context"]
        if not isinstance(ctx, list):
            # String context — backward compatible path
            return self.config.system_prompt_template.format(context=ctx), {}

        # Multi-note mode: call formatter to get template variables.
        #
        # With note_sampling_strategy="uniform" we pre-select the notes here by rotating a
        # per-document cursor and hand the formatter exactly that slice, so coverage is
        # deterministic. The formatter still does the joining/chunking/metadata.
        notes = ctx
        formatter_kwargs = self.config.context_formatter_kwargs
        if self.config.note_sampling_strategy == "uniform" and ctx:
            n = min(int(formatter_kwargs.get("max_notes_per_prompt", 1)), len(ctx))
            cid = doc["context_id"]
            start = self._note_rr.get(cid, 0)
            notes = [ctx[(start + i) % len(ctx)] for i in range(n)]
            self._note_rr[cid] = (start + n) % len(ctx)

            # Pin the formatter to the slice we just chose. `default_formatter` (and the others)
            # do their OWN `random.randint(min_notes, max_notes)` + `random.sample`, so handing
            # them 10 notes with min=1,max=10 would keep a random 1-10 of them -- on average
            # 5.5, chosen randomly. That silently halves and de-randomises nothing: the whole
            # point of the uniform cursor is that the prompt contains EXACTLY these notes.
            formatter_kwargs = {
                **formatter_kwargs,
                "min_notes_per_prompt": len(notes),
                "max_notes_per_prompt": len(notes),
            }

        template_vars, extra_metadata = self._formatter(
            notes,
            doc.get("metadata", {}),
            **formatter_kwargs,
        )

        # Format system_prompt_template with all variables from the formatter
        final_ctx = self.config.system_prompt_template.format(**template_vars)
        return final_ctx, extra_metadata

    async def sample_prompt(
        self, batch_size: int, num_questions_per_batch: int | None = None
    ) -> tuple[str, List[tuple[str, str]], Dict[str, Any]]:
        doc = self._sample_doc()
        ctx, extra_metadata = self._build_context(doc)
        seed_prompts = sample_seed_prompts(
            seed_types=self.config.seed_prompts,
            batch_size=batch_size,
            include_seed_suffix=self.config.include_seed_suffix,
            num_questions_per_batch=num_questions_per_batch,
        )
        metadata = {"context_id": doc["context_id"], "qids": doc["qids"], **extra_metadata}
        return ctx, seed_prompts, metadata
