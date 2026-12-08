# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Self-study synthesis: generate the training conversations for a document corpus.

Per batch a seed prompt is sampled, model A writes questions about a document, and model B answers
them; B's top logprobs are recorded as the distillation targets. Both models are reached through an
OpenAI-compatible server.

Two kinds of corpus (`--dataset`):

* `generic` (default): a JSONL file with one document per line in `--context-field`, e.g. the
  `<split>.doc_to_text.jsonl` written by scripts/data_prep/. Training uses `--document_id_extractor generic_jsonl`.
* `longhealth`: LongHealth patient records, one document per patient (all patients by default). Each
  prompt is one note under a header with the patient's name, ID, birthday and diagnosis; training uses
  `--document_id_extractor longhealth`, which reads the patient ID from that header. Records are
  downloaded unless LONGHEALTH_DATA_PATH points to a local copy of the benchmark JSON.

`--resource-kwargs` passes extra fields, as JSON, to the corpus resource's config
(`GenericJsonlResource.Config` or `LongHealthResource.Config`), e.g. a patient subset:
`--resource-kwargs '{"patient_ids": ["patient_01", "patient_02"]}'`.

Output: `<output-dir>/outputs/<launch>/<name>/artifact/dataset.parquet`, plus one
`dataset_<seed prompt>.parquet` per seed prompt. Interrupted runs resume from shard checkpoints.

    python scripts/synthesize.py \
        --model $MODEL \
        --base-url http://127.0.0.1:8000 \
        --input-file data/finqa/test.doc_to_text.jsonl \
        --context-field text \
        --output-dir outputs/synth/finqa

    python scripts/synthesize.py \
        --model $MODEL \
        --base-url http://127.0.0.1:8000 \
        --dataset longhealth \
        --output-dir outputs/synth/longhealth
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pydrantic
from pydrantic.variables import FormatStringVariable

from cartridges.clients.base import ClientConfig
from cartridges.clients.client_factory import ClientModelType, create_client_config
from cartridges.data.generic.resources import GenericJsonlResource
from cartridges.data.longhealth.resources import LongHealthResource
from cartridges.data.resources import Resource
from cartridges.synthesize import SynthesizeConfig
from cartridges.synthesizers.self_study import SelfStudySynthesizer
from cartridges.utils import get_logger
from cartridges.utils.env import setup_output_env

logger = get_logger(__name__)


def get_synthesize_config(
    client_config: ClientConfig,
    output_dir: str,
    prob_thinking: float,
    temperature_a: float,
    max_completion_tokens_a: int,
    temperature_b: float,
    max_completion_tokens_b: int,
    sampling_params_b: Optional[dict],
    num_samples: int,
    question_batch_size: int,
    answer_batch_size: int,
    max_question_parallel: int,
    max_answer_parallel: int,
    resource: Resource.Config,
    name: str,
    client_config_a: ClientConfig = None,
    num_questions_per_batch: int = None,
    decouple_a_b: bool = True,
    producer_queue_maxsize: int = 2048,
    resume: bool = True,
    checkpoint_every_n_batches: int = 8,
) -> SynthesizeConfig:
    return SynthesizeConfig(
        synthesizer=SelfStudySynthesizer.Config(
            client=client_config,
            client_a=client_config_a,
            max_rounds=1,
            prob_thinking=prob_thinking,
            num_questions_per_batch=num_questions_per_batch,
            temperature_a=temperature_a,
            max_completion_tokens_a=max_completion_tokens_a,
            temperature_b=temperature_b,
            max_completion_tokens_b=max_completion_tokens_b,
            sampling_params_b=sampling_params_b or {},
            resources=[resource],
        ),
        output_dir=output_dir,
        num_samples=num_samples,
        question_batch_size=question_batch_size,
        answer_batch_size=answer_batch_size,
        max_question_parallel=max_question_parallel,
        max_answer_parallel=max_answer_parallel,
        decouple_a_b=decouple_a_b,
        producer_queue_maxsize=producer_queue_maxsize,
        resume=resume,
        checkpoint_every_n_batches=checkpoint_every_n_batches,
        name=FormatStringVariable(name),
        run_id=FormatStringVariable("{name}"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["generic", "longhealth"], default="generic",
                        help="Corpus kind: a generic JSONL file (--input-file) or LongHealth patient records")
    parser.add_argument("--model", required=True,
                        help="Model B (answer model) name as served by the OpenAI-compatible server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000",
                        help="Root URL of an OpenAI-compatible server for model B")
    parser.add_argument("--base-timeout", type=int, default=200)
    parser.add_argument("--model-type", choices=[e.value for e in ClientModelType], default="hf")
    parser.add_argument("--tokenizer-name-or-path", default=None,
                        help="Tokenizer used for logprob token ID mapping (defaults to --model)")
    parser.add_argument("--model-a", default=None, help="Separate model for question generation (bot A)")
    parser.add_argument("--base-url-a", default=None,
                        help="Server URL for --model-a (defaults to --base-url)")
    parser.add_argument("--base-timeout-a", type=int, default=None)
    parser.add_argument("--model-type-a", choices=[e.value for e in ClientModelType], default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--seed-prompts", nargs="+", default=["structuring", "summarization", "question", "use_case", "creative"]
    )
    parser.add_argument("--include-seed-suffix", action="store_true", default=False)
    parser.add_argument("--prob-thinking", type=float, default=1.0)
    parser.add_argument("--temperature-a", type=float, default=0.6)
    parser.add_argument("--max-completion-tokens-a", type=int, default=512)
    parser.add_argument("--num-questions-per-batch", type=int, default=None,
                        help="If set, bot A generates this many questions per inference call (e.g. 10-20)")
    parser.add_argument("--temperature-b", type=float, default=0.0)
    parser.add_argument("--max-completion-tokens-b", type=int, default=2048)
    parser.add_argument(
        "--sampling-params-b", type=json.loads, default=None,
        help=(
            "JSON dict of extra decoding parameters for model B (the ANSWER model), e.g. "
            "'{\"presence_penalty\": 1.5}'. Forwarded verbatim to the client. NOTE these are server-side "
            "logits processors: presence_penalty/top_p/top_k/min_p change the logits before the "
            "top-logprobs are read, so they change the recorded distribution that training "
            "distills from. Keep one setting for a whole corpus."
        ),
    )
    parser.add_argument("--num-samples", type=int, default=20000)
    parser.add_argument("--question-batch-size", type=int, default=4,
                        help="Seed prompts per model-A batch. NOTE these share ONE sampled "
                        "context: sample_questions() calls resource.sample_prompt() once per "
                        "batch, so DOCUMENT VISITS = num_samples / question_batch_size and the "
                        "resource's document/note cursors advance once per batch, not per sample. "
                        "Set to 1 when num_samples is meant to be the number of documents "
                        "sampled (e.g. for per-record coverage targets).")
    parser.add_argument("--answer-batch-size", type=int, default=4,
                        help="Number of questions model-B answers per call (decoupled mode only)")
    parser.add_argument("--max-question-parallel", type=int, default=128,
                        help="Number of concurrent model-A (producer) workers")
    parser.add_argument("--max-answer-parallel", type=int, default=1024,
                        help="Number of concurrent model-B (consumer) workers (decoupled mode only)")

    generic = parser.add_argument_group("generic JSONL corpus (--dataset generic)")
    generic.add_argument("--input-file", default=None,
                        help="Local JSONL file; each line is a JSON object with a context field (required)")
    generic.add_argument("--context-field", default="context",
                        help="JSONL field to use as the document context (default: 'context')")
    generic.add_argument("--system-prompt-template", default="Below is a document excerpt:\n\n{context}",
                        help="System prompt template with {context} placeholder (default: generic)")
    generic.add_argument("--sampling-strategy",
                        choices=["random", "uniform", "proportional_to_length", "proportional_to_notes"],
                        default="random",
                        help="Document sampling strategy: 'random' (with replacement), 'uniform' (cycle through all docs equally before repeating), 'proportional_to_length' (cycle with frequency proportional to document length, ensuring all docs are covered), or 'proportional_to_notes' (as proportional_to_length but weighted by note COUNT — use with --note-sampling-strategy uniform to give every note equal coverage)")
    # Multi-note context options (only used when context is list[dict])
    # unicode_escape so a shell can pass '\n' / '\n\n' as a separator literally
    generic.add_argument("--context-field-split", default=None,
                        type=lambda s: s.encode().decode("unicode_escape"),
                        help="If set, split a STRING context field on this separator and treat each "
                        "piece as a separate note (note_id '<doc>::rec<i>'). Turns a flat record dump "
                        "into a multi-note context so per-note coverage options apply. "
                        "E.g. '\\n' for one record per line.")
    generic.add_argument("--context-split-min-chars", type=int, default=1,
                        help="Drop split pieces shorter than this many characters (default: 1)")
    generic.add_argument("--note-sampling-strategy", choices=["random", "uniform"], default="random",
                        help="Within a document, how to pick which notes go into a prompt: 'random' "
                        "(the formatter's own sampling) or 'uniform' (round-robin over the note list "
                        "so every note is used equally often across visits to that document)")
    generic.add_argument("--context-formatter", default="default",
                        help="Name of the context formatter function for multi-note context. "
                        "Available: default, longhealth")
    generic.add_argument("--context-formatter-kwargs", default=None, type=str,
                        help="JSON string of kwargs to pass to the context formatter function. "
                        "E.g. '{\"note_text_field\": \"text\", \"min_notes_per_prompt\": 1, "
                        "\"max_notes_per_prompt\": 3, \"max_chars_per_note\": 5000}'")

    parser.add_argument("--resource-kwargs", type=json.loads, default=None,
                        help="JSON object of extra fields for the corpus resource's config "
                        "(GenericJsonlResource.Config or LongHealthResource.Config); overrides the flags "
                        "above. E.g. '{\"patient_ids\": [\"patient_01\", \"patient_02\"]}' for --dataset longhealth")

    # Resumability. Completed question-batches are checkpointed under
    # <output-dir>/outputs/_checkpoints/<config-hash>/ so a preempted job restarts from where it stopped.
    # Keyed off --output-dir, NOT the run dir: pydrantic makes run_dir timestamped, so a checkpoint
    # written there could never be found again.
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore any existing checkpoint and regenerate from scratch. "
                        "Checkpoints are still written.")
    parser.add_argument("--checkpoint-every-n-batches", type=int, default=8,
                        help="Flush completed question-batches to a checkpoint shard every N "
                        "batches (default: 8). Lower loses less work to a preemption; higher "
                        "produces fewer shard files.")

    # Producer-consumer decoupling (model-A and model-B run in separate pools)
    parser.add_argument("--decouple-a-b", action=argparse.BooleanOptionalAction, default=True,
                        help="Run model-A (questions) and model-B (answers) as decoupled "
                        "producer-consumer pools to keep model-B busy while model-A generates. "
                        "Uses max-question-parallel producers and max-answer-parallel consumers.")
    parser.add_argument("--producer-queue-maxsize", type=int, default=2048,
                        help="Max size of the questions queue between producers and consumers")

    args = parser.parse_args()
    if args.dataset == "generic" and not args.input_file:
        parser.error("--input-file is required with --dataset generic")

    setup_output_env(args.output_dir)

    client_config = create_client_config(
        model_name=args.model,
        base_url=args.base_url,
        base_timeout=args.base_timeout,
        model_type=ClientModelType(args.model_type),
        tokenizer_name_or_path=args.tokenizer_name_or_path,
    )

    client_config_a = None
    if args.model_a:
        client_config_a = create_client_config(
            model_name=args.model_a,
            base_url=args.base_url_a or args.base_url,
            base_timeout=args.base_timeout_a or args.base_timeout,
            model_type=ClientModelType(args.model_type_a or args.model_type),
        )

    common = dict(seed_prompts=args.seed_prompts, include_seed_suffix=args.include_seed_suffix)
    if args.dataset == "longhealth":
        resource_cls, fields = LongHealthResource, common
        name = f"{Path(__file__).stem}_longhealth_n{args.num_samples}"
    else:
        resource_cls, fields = GenericJsonlResource, dict(
            **common,
            input_jsonl=args.input_file,
            context_field=args.context_field,
            system_prompt_template=args.system_prompt_template,
            sampling_strategy=args.sampling_strategy,
            context_field_split=args.context_field_split,
            context_split_min_chars=args.context_split_min_chars,
            note_sampling_strategy=args.note_sampling_strategy,
            context_formatter=args.context_formatter,
            context_formatter_kwargs=json.loads(args.context_formatter_kwargs) if args.context_formatter_kwargs else {},
        )
        name = f"{Path(__file__).stem}_n{args.num_samples}"
    extra = args.resource_kwargs or {}
    valid = set(resource_cls.Config.model_fields) - {"kwargs", "target"}  # those two are config internals
    unknown = sorted(set(extra) - valid)
    if unknown:
        parser.error(f"--resource-kwargs: unknown field(s) {unknown} for {resource_cls.__name__}.Config; "
                     f"valid: {sorted(valid)}")
    resource = resource_cls.Config(**{**fields, **extra})

    output_dir = f"{args.output_dir}/outputs"
    config = get_synthesize_config(
        client_config=client_config,
        client_config_a=client_config_a,
        output_dir=output_dir,
        prob_thinking=args.prob_thinking,
        temperature_a=args.temperature_a,
        max_completion_tokens_a=args.max_completion_tokens_a,
        num_questions_per_batch=args.num_questions_per_batch,
        temperature_b=args.temperature_b,
        sampling_params_b=args.sampling_params_b,
        max_completion_tokens_b=args.max_completion_tokens_b,
        num_samples=args.num_samples,
        question_batch_size=args.question_batch_size,
        answer_batch_size=args.answer_batch_size,
        max_question_parallel=args.max_question_parallel,
        max_answer_parallel=args.max_answer_parallel,
        resource=resource,
        name=name,
        decouple_a_b=args.decouple_a_b,
        producer_queue_maxsize=args.producer_queue_maxsize,
        resume=not args.no_resume,
        checkpoint_every_n_batches=args.checkpoint_every_n_batches,
    )

    sys.argv = [sys.argv[0]]
    pydrantic.main(config)
