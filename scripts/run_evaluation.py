# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Evaluate trained cartridges on a generic JSONL QA file.

Two backends answer the questions; prompts, routing, scoring and outputs are identical:

* `--backend vllm` (default): requests go to one vLLM server running the cartridge KV connector
  (`cartridges/serve/`; launch command in the README). Each request names its cartridge file in
  `kv_transfer_params`; the server copies its KV in as the request's prefix. With a server started
  with `--data-parallel-size N`, pass the same `--data-parallel-size N` here: all questions of one
  cartridge are pinned to one rank (the `X-data-parallel-rank` header), so each rank reads a
  cartridge from disk once, unless there are fewer cartridges than ranks.
* `--backend inprocess`: the base model is loaded in this process, the cartridge (a KV cache saved by
  training) is attached as the context, and each question is answered with `flex_generate`. Needs a
  GPU and no server; slow (one cartridge per batch), so meant for small runs and debugging.

Predictions are scored with the scorer registered for `--scoring-variant` in
`cartridges/data/generic/evals.py` (the same scorers the generic resource and the LLM-judge path use).

With no `--cartridge`, the script runs the text-in-context baseline instead: the `context` field of each
JSONL line is placed in the prompt.

Corpus mode (`--cartridge-dir`): each document has its own cartridge. Point it at a training output
directory: it holds `cartridges_step<N>.tar` / `cartridges_final.tar` archives (one cartridge per
document) and `training_params.json`, which maps document ids to cartridge names. Every question is
routed to the cartridge of its own document (`metadata.context_id`). `--step` picks the checkpoint
(a step number or `final`; default: `final` if present, else the latest step). Questions whose
document has no cartridge are skipped and counted in the summary.

Eval file format (one JSON object per line):
    {"qid": "...", "question": "...", "answer": "...", "context": "...",
     "metadata": {"context_id": "..."}}   # context only for the baseline; context_id only for --cartridge-dir

Outputs, written to --output-dir:
    results.jsonl   one row per question: qid, answer, pred, extracted_pred, score, token counts
                    (vllm backend also: dp_rank, finish_reason, and error for a failed request)
    summary.json    number of examples, mean score, per-cartridge stats, and the run configuration

With `--backend vllm`, the cartridges a run needs are extracted from the step archive once into
`--cartridge-cache-dir` (default `<output-dir>/_cartridges`), which the server must be able to read.

Example:
    # With a vLLM server running the connector on 8 GPUs (README: --data-parallel-size 8):
    python scripts/run_evaluation.py \\
        --model $MODEL \\
        --server-url http://127.0.0.1:8000 \\
        --data-parallel-size 8 \\
        --cartridge-dir ./outputs/train/<run directory>/finqa_tc10 \\
        --eval-file ./data/finqa/test.jsonl \\
        --scoring-variant finqa \\
        --system-prompt-id finqa \\
        --output-dir ./outputs/eval/finqa_tc10

    # In-process, one cartridge file:
    python scripts/run_evaluation.py \\
        --backend inprocess \\
        --model $MODEL \\
        --cartridge ./outputs/train/cartridge.pt \\
        --eval-file ./data/qa_eval.jsonl \\
        --scoring-variant token_f1 \\
        --output-dir ./outputs/eval
"""
import argparse
import asyncio
import json
import os
import re
import shutil
import statistics
import sys
import tarfile
import time
import zlib
from collections import defaultdict
from pathlib import Path

from cartridges.utils import cart_io  # lightweight: no torch import

# Heavy imports (torch, transformers, cartridges) are deferred until a run actually starts, so that
# `--help` works without the ML stack installed.

# Flex-attention model classes, keyed by --model-type (same classes train.py uses).
MODEL_CLASSES = {
    "qwen": ("cartridges.models.qwen.modeling_qwen3", "FlexQwen3ForCausalLM"),
    "llama": ("cartridges.models.llama.modeling_llama", "FlexLlamaForCausalLM"),
}


def load_model(model_name_or_path: str, model_type: str, device: str):
    import importlib

    import torch

    module_name, class_name = MODEL_CLASSES[model_type]
    model_cls = getattr(importlib.import_module(module_name), class_name)
    model = model_cls.from_pretrained(model_name_or_path)
    return model.to(device).to(torch.bfloat16).eval()


def build_prompt_ids(tokenizer, prompt: str, enable_thinking: bool, system_prompt: str | None = None) -> list[int]:
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages.append({"role": "user", "content": prompt})
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def generate_predictions(
    model,
    tokenizer,
    cache,
    prompt_ids: list[list[int]],
    max_new_tokens: int,
    temperature: float,
    device: str,
) -> list[list[int]]:
    """Generate for a batch of prompts with sequence packing (one flex_generate call)."""
    import torch

    from cartridges.generation import flex_generate

    input_ids = torch.cat([torch.tensor(ids, dtype=torch.long) for ids in prompt_ids]).to(device)
    seq_ids = torch.cat([
        torch.full((len(ids),), idx, dtype=torch.long) for idx, ids in enumerate(prompt_ids)
    ]).to(device)
    position_ids = torch.cat([torch.arange(len(ids), dtype=torch.long) for ids in prompt_ids]).to(device)

    generated = flex_generate(
        model=model,
        tokenizer=tokenizer,
        input_ids=input_ids,
        seq_ids=seq_ids,
        position_ids=position_ids,
        cache=cache,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        show_progress=False,
    )
    return [generated[idx] for idx in range(len(prompt_ids))]


async def score_all(dataset, rows: list[dict]) -> list[tuple[bool | float, str]]:
    """Score every prediction with the dataset's own scorer (LLM judge included, if configured)."""
    results = await asyncio.gather(*[
        dataset.score_one(row["pred"], row["answer"], row["convo_id"]) for row in rows
    ])
    return [(score, extras.get("extracted_pred", "")) for _, score, extras in results]



# Training writes cartridges_step<N>.tar every --save_steps and cartridges_final.tar at the end. Each
# archive holds one <cartridge_name>_<tag>.pt per document; training_params.json, next to the archives,
# maps document ids (metadata.context_id) to cartridge names ("doc_to_cartridge_id").
ARCHIVE_RE = re.compile(r"^cartridges_(?P<tag>step\d+|final)\.tar$")
MEMBER_RE = re.compile(r"^(?P<name>.+)_(?P<tag>step\d+|final)\.(?:pt|safetensors)$")


def _tag_order(tag: str) -> tuple[int, int]:
    """Sort key: step archives by step number, the final archive last."""
    return (1, 0) if tag == "final" else (0, int(tag[len("step"):]))


def build_cartridge_index(cartridge_dir: str, step: str | None) -> tuple[str, dict[str, tuple[str, str]]]:
    """Map each document id to where its cartridge lives at the chosen checkpoint.

    `step` is a step number ("1200") or "final"; None picks the final checkpoint, else the latest step.
    Returns (tag, index) with index[context_id] = (location, member): location is an archive and
    member the file inside it, or location is a loose cartridge file and member is "".
    """
    root = Path(cartridge_dir)
    by_tag: dict[str, list[tuple[Path, str]]] = defaultdict(list)  # tag -> [(location, member)]
    for tar in root.rglob("cartridges_*.tar"):
        m = ARCHIVE_RE.match(tar.name)
        if not m:
            continue
        with tarfile.open(tar, "r") as t:
            for name in t.getnames():
                mm = MEMBER_RE.match(name)
                if mm and mm.group("tag") == m.group("tag"):
                    by_tag[m.group("tag")].append((tar, name))
    for f in cart_io.cart_files(root, "*_*", recursive=True):
        mm = MEMBER_RE.match(f.name)
        # training_state/ holds optimizer state (training_state_step<N>.pt), not cartridges.
        if mm and "training_state" not in f.parts and not f.name.startswith("training_state"):
            by_tag[mm.group("tag")].append((f, ""))

    if not by_tag:
        raise FileNotFoundError(f"No cartridge checkpoints (cartridges_step<N>.tar / cartridges_final.tar) under {root}")
    available = sorted(by_tag, key=_tag_order)
    if step is None:
        tag = available[-1]
    else:
        tag = step if step == "final" else f"step{int(step)}"
    if tag not in by_tag:
        raise FileNotFoundError(f"Checkpoint {tag!r} not found under {root}; available: {available}")

    run_dirs = sorted({str(loc.parent) for loc, _ in by_tag[tag]})
    if len(run_dirs) > 1:
        raise ValueError(
            f"{cartridge_dir} contains checkpoints of {len(run_dirs)} training runs; point --cartridge-dir at "
            f"one of them:\n  " + "\n  ".join(run_dirs)
        )
    index: dict[str, tuple[str, str]] = {}
    for location, member in by_tag[tag]:
        name = MEMBER_RE.match(member or location.name).group("name")
        params = location.parent / "training_params.json"
        doc_to_cart = json.loads(params.read_text()).get("doc_to_cartridge_id", {}) if params.exists() else {}
        # A cartridge can cover SEVERAL documents (the cartridge-definition entrypoints bucket
        # documents when num_cartridges < number of documents), so every one of its documents is
        # indexed; keying by the cartridge name alone would skip the rest of their questions.
        docs = [doc for doc, cart in doc_to_cart.items() if cart == name] or [name]
        for doc in docs:
            index.setdefault(doc, (str(location), member))
    return tag, index


def materialize_cartridge(location: str, member: str, scratch_dir: Path) -> str:
    """Return a local cartridge file path, extracting it from a step archive if needed."""
    if not member:
        return location
    from cartridges.utils.checkpoint_archive import extract_single_cartridge

    return extract_single_cartridge(location, member, scratch_dir)


def cache_cartridge_file(location: str, member: str, tag: str, cache_dir: Path) -> str:
    """Absolute path of a cartridge file a vLLM server can read, extracting it from its archive once.

    Archive members go to `<cache_dir>/<tag>/<archive id>/<member>`, where the archive id is the
    archive's size and modification time: a retrained run writes a new archive, so its cartridges
    land on a new path instead of reusing the previous run's extraction (same byte size) -- which a
    long-running server would also keep serving from its path-keyed GPU cache. An existing file of
    the right size is reused, so later runs on the same checkpoint skip the extraction. Loose files
    are used where they are.
    """
    if not member:
        return str(Path(location).resolve())
    if Path(member).name != member:
        raise ValueError(f"Unexpected archive member {member!r} in {location}: expected a bare file name")
    st = Path(location).stat()
    target = cache_dir / tag / f"{st.st_size}_{st.st_mtime_ns}" / member
    with tarfile.open(location, "r") as t:
        info = t.getmember(member)
        if not (target.exists() and target.stat().st_size == info.size):
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            with t.extractfile(info) as src, partial.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
            os.replace(partial, target)  # atomic: a server never reads a half-written cartridge
    return str(target.resolve())


def assign_ranks(groups: dict[str, list], n_ranks: int) -> dict[str, list[int]]:
    """Data-parallel rank for every question, per cartridge group.

    With at least as many cartridge groups as ranks, each group goes whole to one rank (its tensors are
    then read from disk once and kept in that rank's GPU cache), greedily balancing the number of
    questions per rank (largest groups first, ties broken by a stable hash of the cartridge key). With
    fewer groups (one cartridge, or the baseline) questions are dealt round-robin over all ranks.
    """
    if n_ranks <= 1:
        return {key: [0] * len(group) for key, group in groups.items()}
    if len(groups) < n_ranks:
        out, i = {}, 0
        for key, group in groups.items():
            out[key] = [(i + j) % n_ranks for j in range(len(group))]
            i += len(group)
        return out
    load = [0] * n_ranks
    out = {}
    order = sorted(groups, key=lambda k: (-len(groups[k]), zlib.crc32(k.encode("utf-8"))))
    for key in order:
        start = zlib.crc32(key.encode("utf-8")) % n_ranks
        rank = min(range(n_ranks), key=lambda r: (load[r], (r - start) % n_ranks))
        load[rank] += len(groups[key])
        out[key] = [rank] * len(groups[key])
    return out


def wait_for_server(url: str, timeout_s: float, logger) -> None:
    """Block until the vLLM server answers /health (it does once every rank's engine is up)."""
    import urllib.error
    import urllib.request

    deadline = time.time() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=10) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        if time.time() > deadline:
            raise TimeoutError(f"vLLM server at {url} not ready after {timeout_s:.0f} s")
        logger.info("Waiting for the vLLM server at %s ...", url)
        time.sleep(15)


async def generate_vllm(
    jobs: list[dict],
    server_url: str,
    data_parallel_size: int,
    served_model_name: str,
    max_concurrency: int,
    request_timeout: float,
    max_retries: int,
    logger,
) -> list:
    """Send every job to its data-parallel rank; at most ceil(max_concurrency / ranks) in flight per rank."""
    from cartridges.clients.vllm_cartridge import VLLMCartridgeClient

    client = VLLMCartridgeClient(
        model_name=served_model_name, url=server_url, base_timeout=request_timeout, max_retries=max_retries,
        on_failure="continue",
    )
    per_rank = max(1, -(-max_concurrency // data_parallel_size))
    semaphores = [asyncio.Semaphore(per_rank) for _ in range(data_parallel_size)]
    done = [0]
    t0 = time.time()

    async def _one(job):
        rank = job["rank"]
        async with semaphores[rank]:
            result = await client.generate(
                job["messages"], data_parallel_rank=rank if data_parallel_size > 1 else None, **job["kwargs"])
        done[0] += 1
        if done[0] % 50 == 0 or done[0] == len(jobs):
            logger.info("Generated %d / %d answers (%.1f s)", done[0], len(jobs), time.time() - t0)
        return result

    try:
        return await asyncio.gather(*[_one(job) for job in jobs])
    finally:
        await client.close()


def run_vllm_backend(args, groups, cartridge_index, chosen_step, cache_dir: Path, server_url: str,
                     tokenizer, system_prompt: str | None, logger, seed: int) -> list[dict]:
    """Answer every question on the vLLM server; rows in the same format as the in-process path."""

    # The cartridge file each group is answered with, as an absolute path the server can read.
    cartridge_files: dict[str, str | None] = {}
    for cid in groups:
        if cid == "__baseline__":
            cartridge_files[cid] = None
        elif args.cartridge_dir:
            location, member = cartridge_index[cid]
            cartridge_files[cid] = cache_cartridge_file(location, member, chosen_step, cache_dir)
        else:
            cartridge_files[cid] = str(Path(args.cartridge).resolve())
        if cartridge_files[cid] is not None and not Path(cartridge_files[cid]).is_file():
            raise FileNotFoundError(f"Cartridge file for {cid!r} not found: {cartridge_files[cid]}")
    if "__baseline__" in groups:
        logger.info("No cartridge given: running the text-in-context baseline")
    else:
        logger.info("%d cartridge files ready under %s", len(cartridge_files), cache_dir)

    rank_of = assign_ranks(groups, args.data_parallel_size)
    jobs: list[dict] = []
    for cid, group in groups.items():
        cart = cartridge_files[cid]
        for el, rank in zip(group, rank_of[cid]):
            # Same messages build_prompt_ids renders for the in-process path; the server applies the
            # model's chat template with the same enable_thinking switch.
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            messages.append({"role": "user", "content": el.prompt})
            jobs.append({
                "el": el,
                "cid": cid,
                "rank": rank,
                "messages": messages,
                "num_prompt_tokens": len(build_prompt_ids(tokenizer, el.prompt, args.enable_thinking, system_prompt)),
                "kwargs": {
                    "max_completion_tokens": args.max_new_tokens,
                    "temperature": args.temperature,
                    "enable_thinking": args.enable_thinking,
                    "seed": seed,
                    "return_token_ids": args.save_generated_ids,
                    "cartridges": [{"id": cart, "source": "local"}] if cart else None,
                },
            })
    per_rank = defaultdict(int)
    for job in jobs:
        per_rank[job["rank"]] += 1
    logger.info("Sending %d requests to %s over %d data-parallel rank(s): %s", len(jobs), server_url,
                args.data_parallel_size, dict(sorted(per_rank.items())))

    results = asyncio.run(generate_vllm(
        jobs, server_url, args.data_parallel_size, args.served_model_name or args.model,
        args.max_concurrency, args.request_timeout, args.max_retries, logger,
    ))

    rows: list[dict] = []
    for job, res in zip(jobs, results):
        el = job["el"]
        row = {
            "convo_id": el.convo_id,
            "cartridge": None if job["cid"] == "__baseline__" else job["cid"],
            "answer": el.answer,
            "pred": res.text,
            "num_prompt_tokens": job["num_prompt_tokens"],
            "num_generated_tokens": res.completion_tokens,
            "dp_rank": job["rank"],
            "finish_reason": res.finish_reason,
        }
        if args.save_generated_ids:
            row["generated_ids"] = res.token_ids
        if res.error:
            row["error"] = res.error
        rows.append(row)
    n_failed = sum(1 for r in rows if "error" in r)
    if n_failed:
        logger.warning("%d / %d requests FAILED; they are scored as empty predictions (see 'error' in "
                       "results.jsonl and num_failed_requests in summary.json)", n_failed, len(rows))
    return rows


SCORING_VARIANT_HELP = (
    "Answer extraction and scorer. The names are the keys of SCORING_VARIANTS in "
    "cartridges/data/generic/evals.py (e.g. default, finqa, token_f1, quality). "
    "'llmaaj' is the LLM-judge scorer and needs --judge-base-url and --judge-model."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["vllm", "inprocess"], default="vllm",
                        help="vllm: send requests to a vLLM server running the cartridge connector (default). "
                             "inprocess: load the model in this process (one GPU, slow; small runs)")
    parser.add_argument("--model", required=True,
                        help="Base model: a Hugging Face id or a local directory")
    parser.add_argument("--model-type", choices=sorted(MODEL_CLASSES), default="qwen",
                        help="Architecture family of --model (selects the Flex model class)")
    parser.add_argument("--tokenizer", default=None,
                        help="Tokenizer id or path (defaults to --model)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cartridge", default=None,
                        help="One trained cartridge file (.pt) attached to every question")
    source.add_argument("--cartridge-dir", default=None,
                        help="Directory of per-document cartridges (training step archives or loose "
                             "<context_id>_step<N>.pt files). Each question uses its document's cartridge")
    parser.add_argument("--step", default=None,
                        help="Checkpoint to use with --cartridge-dir: a step number or 'final' "
                             "(default: final if present, else the latest step)")
    parser.add_argument("--eval-file", required=True, help="Generic JSONL QA file (see module docstring)")
    parser.add_argument("--output-dir", default="./outputs/eval", help="Where results.jsonl and summary.json go")
    parser.add_argument("--scoring-variant", default="default", help=SCORING_VARIANT_HELP)
    parser.add_argument("--system-prompt-id", default=None,
                        help="Per-dataset system prompt from cartridges/data/generic/prompts.py "
                             "(default, finqa, techqa, quality, qasper, longhealth). Omit for no system prompt")
    parser.add_argument("--max-questions", type=int, default=None, help="Evaluate only this many questions")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-seq-length", type=int, default=None,
                        help="Truncate text-in-context prompts to fit this window (baseline only)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Questions generated per flex_generate call (inprocess backend)")
    vllm_args = parser.add_argument_group("vllm backend")
    vllm_args.add_argument("--server-url", default="http://127.0.0.1:8000",
                           help="URL of the vLLM server (default: http://127.0.0.1:8000)")
    vllm_args.add_argument("--data-parallel-size", type=int, default=1,
                           help="The server's --data-parallel-size; each cartridge's questions are pinned to "
                                "one rank")
    vllm_args.add_argument("--served-model-name", default=None,
                           help="Model name the server was started with (default: --model)")
    vllm_args.add_argument("--max-concurrency", type=int, default=256,
                           help="Requests in flight in total (split evenly over the data-parallel ranks)")
    vllm_args.add_argument("--wait-for-server", type=float, default=1800.0,
                           help="Seconds to wait for the server to become ready before giving up")
    vllm_args.add_argument("--cartridge-cache-dir", default=None,
                           help="Where cartridges are extracted from step archives for the server to read "
                                "(default: <output-dir>/_cartridges; reused across runs)")
    vllm_args.add_argument("--request-timeout", type=float, default=600.0, help="Seconds per request attempt")
    vllm_args.add_argument("--max-retries", type=int, default=5, help="Attempts per request before it is "
                                                                      "recorded as failed (empty prediction)")
    parser.add_argument("--save-generated-ids", action="store_true",
                        help="Also store the generated token ids in results.jsonl (generated_ids)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action="store_true",
                        help="Enable the chat template's thinking mode (Qwen3-style models)")
    parser.add_argument("--judge-base-url", default=None,
                        help="OpenAI-compatible server for the LLM judge (only with --scoring-variant llmaaj)")
    parser.add_argument("--judge-model", default=None, help="Judge model name on --judge-base-url")
    parser.add_argument("--judge-api-key-env", default="OPENAI_API_KEY",
                        help="Environment variable holding the judge API key")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42,
                        help="Sampling seed (with --runs-count N, run i uses seed + i - 1)")
    parser.add_argument("--runs-count", "--runs_count", type=int, default=1,
                        help="Evaluate N times on the same server, each run into <output-dir>/run<i>/ with its "
                             "own seed; <output-dir>/summary.json then reports the mean and sample std over "
                             "the runs (a run with failed requests is reported but not counted). A rerun "
                             "skips runs that already finished. Default 1: results go to <output-dir> directly")
    args = parser.parse_args()

    # Imported here, not at module level, so that --help does not need the ML stack.
    from transformers import AutoTokenizer

    import torch

    from cartridges.cache import TrainableCache
    from cartridges.data.generic.evals import SCORING_VARIANTS, GenericJsonlGenerateDataset
    from cartridges.data.generic.prompts import SYSTEM_PROMPTS
    from cartridges.utils import get_logger, seed_everything

    logger = get_logger("run_evaluation")

    if args.scoring_variant not in SCORING_VARIANTS:
        parser.error(f"--scoring-variant must be one of {sorted(SCORING_VARIANTS)}")
    if args.scoring_variant == "llmaaj" and not (args.judge_base_url and args.judge_model):
        parser.error("--scoring-variant llmaaj requires --judge-base-url and --judge-model")
    if args.system_prompt_id is not None and args.system_prompt_id not in SYSTEM_PROMPTS:
        parser.error(f"--system-prompt-id must be one of {sorted(SYSTEM_PROMPTS)}")
    system_prompt = SYSTEM_PROMPTS[args.system_prompt_id] if args.system_prompt_id else None
    if args.step is not None and args.cartridge_dir is None:
        parser.error("--step only applies with --cartridge-dir")
    server_url = args.server_url.rstrip("/")
    if args.runs_count < 1:
        parser.error("--runs-count must be at least 1")
    if args.data_parallel_size < 1:
        parser.error("--data-parallel-size must be at least 1")

    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Corpus routing: which cartridge answers each question (by metadata.context_id).
    cartridge_index: dict[str, tuple[str, str]] = {}
    chosen_step = None
    qid_to_context: dict[str, str] = {}
    if args.cartridge_dir:
        chosen_step, cartridge_index = build_cartridge_index(args.cartridge_dir, args.step)
        logger.info("Corpus mode: %d cartridges at %s under %s", len(cartridge_index), chosen_step, args.cartridge_dir)
        with open(args.eval_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    qid_to_context[row["qid"]] = row["metadata"]["context_id"]

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)

    judge_client = None
    if args.scoring_variant == "llmaaj":
        judge_client = {
            "base_url": args.judge_base_url,
            "model_name": args.judge_model,
            "api_key": os.environ.get(args.judge_api_key_env, "empty"),
        }

    dataset = GenericJsonlGenerateDataset(
        config=GenericJsonlGenerateDataset.Config(
            input_jsonl=args.eval_file,
            max_questions=args.max_questions,
            include_context=args.cartridge is None and args.cartridge_dir is None,
            scoring_variant=args.scoring_variant,
            judge_client=judge_client,
            max_completion_tokens=args.max_new_tokens,
            max_seq_length=args.max_seq_length,
        ),
        tokenizer=tokenizer,
        seed=args.seed,
    )
    logger.info("Loaded %d evaluation questions from %s", len(dataset), args.eval_file)

    # Group questions by the cartridge that answers them. Questions with no cartridge are skipped.
    groups: dict[str, list] = defaultdict(list)  # cartridge key -> dataset elements
    skipped: list[str] = []
    for i in range(len(dataset)):
        el = dataset[i]
        if args.cartridge_dir:
            cid = qid_to_context.get(el.convo_id)
            if cid not in cartridge_index:
                skipped.append(el.convo_id)
                continue
            groups[cid].append(el)
        else:
            groups[args.cartridge or "__baseline__"].append(el)
    if skipped:
        logger.warning("%d questions have no cartridge for their document and were skipped", len(skipped))

    model = load_model(args.model, args.model_type, args.device) if args.backend == "inprocess" else None
    if args.backend == "vllm":
        wait_for_server(server_url, args.wait_for_server, logger)
    cache_dir = Path(args.cartridge_cache_dir) if args.cartridge_cache_dir else output_dir / "_cartridges"

    def run_once(seed: int, run_dir: Path) -> dict:
        """Generate, score and write results.jsonl + summary.json for one run; returns the summary."""
        run_dir.mkdir(parents=True, exist_ok=True)
        seed_everything(seed)
        if args.backend == "inprocess":
            # Generation: one cartridge at a time, loaded once per group.
            rows: list[dict] = []
            scratch = run_dir / "_cartridges_tmp"
            for cid, group in groups.items():
                cache = None
                local_path = None
                if cid == "__baseline__":
                    logger.info("No cartridge given: running the text-in-context baseline")
                else:
                    if args.cartridge_dir:
                        location, member = cartridge_index[cid]
                        local_path = materialize_cartridge(location, member, scratch)
                    else:
                        local_path = args.cartridge
                    cache = TrainableCache.from_pretrained(local_path, device=args.device).to(args.device).to(torch.bfloat16)

                for start in range(0, len(group), args.batch_size):
                    batch = group[start:start + args.batch_size]
                    prompt_ids = [build_prompt_ids(tokenizer, el.prompt, args.enable_thinking, system_prompt) for el in batch]
                    generated = generate_predictions(
                        model, tokenizer, cache, prompt_ids, args.max_new_tokens, args.temperature, args.device,
                    )
                    for el, ids, gen in zip(batch, prompt_ids, generated):
                        rows.append({
                            "convo_id": el.convo_id,
                            "cartridge": None if cid == "__baseline__" else cid,
                            "answer": el.answer,
                            "pred": tokenizer.decode(gen, skip_special_tokens=True),
                            "num_prompt_tokens": len(ids),
                            "num_generated_tokens": len(gen),
                            **({"generated_ids": list(gen)} if args.save_generated_ids else {}),
                        })
                logger.info("Generated %d / %d answers", len(rows), len(dataset) - len(skipped))

                del cache
                if local_path and args.cartridge_dir and Path(local_path).parent == scratch:
                    Path(local_path).unlink(missing_ok=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            shutil.rmtree(scratch, ignore_errors=True)
        else:
            rows = run_vllm_backend(args, groups, cartridge_index, chosen_step, cache_dir, server_url,
                                    tokenizer, system_prompt, logger, seed)

        # Scoring
        scored = asyncio.run(score_all(dataset, rows))
        for row, (score, extracted) in zip(rows, scored):
            row["score"] = float(score)
            row["extracted_pred"] = extracted

        with (run_dir / "results.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        n = len(rows)
        per_cartridge = {}
        if args.cartridge_dir:
            by_cid: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                by_cid[r["cartridge"]].append(r)
            for cid, rs in sorted(by_cid.items()):
                stats = {
                    "num_examples": len(rs),
                    "mean_score": sum(r["score"] for r in rs) / len(rs),
                    "mean_generated_tokens": sum(r["num_generated_tokens"] for r in rs) / len(rs),
                }
                if args.backend == "vllm":
                    stats["num_failed_requests"] = sum(1 for r in rs if "error" in r)
                    stats["dp_ranks"] = sorted({r["dp_rank"] for r in rs})
                per_cartridge[cid] = stats
        summary = {
            "num_examples": n,
            "num_skipped_no_cartridge": len(skipped),
            "num_failed_requests": sum(1 for r in rows if "error" in r),
            "mean_score": sum(r["score"] for r in rows) / n if n else float("nan"),
            "mean_prompt_tokens": sum(r["num_prompt_tokens"] for r in rows) / n if n else 0.0,
            "mean_generated_tokens": sum(r["num_generated_tokens"] for r in rows) / n if n else 0.0,
            "per_cartridge": per_cartridge,
            **run_config,
            "seed": seed,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Mean score over %d examples: %.4f (results in %s)", n, summary["mean_score"], run_dir)
        return summary

    run_config = {
        "backend": args.backend,
        "server_url": server_url if args.backend == "vllm" else None,
        "data_parallel_size": args.data_parallel_size if args.backend == "vllm" else None,
        "scoring_variant": args.scoring_variant,
        "system_prompt_id": args.system_prompt_id,
        "model": args.model,
        "cartridge": args.cartridge,
        "cartridge_dir": args.cartridge_dir,
        "step": chosen_step,
        "eval_file": args.eval_file,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "enable_thinking": args.enable_thinking,
    }
    result_keys = ("mean_score", "num_examples", "num_skipped_no_cartridge", "num_failed_requests",
                   "mean_prompt_tokens", "mean_generated_tokens")

    # Optional MLflow run (only if MLFLOW_TRACKING_URI is set): one run per evaluation.
    from cartridges.utils.mlflow_logging import MLflowRun

    mlflow_run = MLflowRun(run_name=f"eval/{output_dir.name}")
    mlflow_run.log_params(vars(args))

    if args.runs_count == 1:
        summary = run_once(args.seed, output_dir)
        mlflow_run.log_metrics({k: summary[k] for k in result_keys})
        mlflow_run.log_artifact(str(output_dir / "summary.json"))
        mlflow_run.log_artifact(str(output_dir / "results.jsonl"))
        mlflow_run.close()
        print(json.dumps({k: v for k, v in summary.items() if k != "per_cartridge"}, indent=2))
        return

    # --runs-count N: run i -> <output-dir>/run<i>/ with seed + i - 1; finished runs are reused.
    runs = []
    for i in range(1, args.runs_count + 1):
        run_dir, seed = output_dir / f"run{i}", args.seed + i - 1
        if (run_dir / "summary.json").exists():
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            logger.info("Run %d/%d already done (%s); reusing it", i, args.runs_count, run_dir)
        else:
            logger.info("Run %d/%d (seed %d) -> %s", i, args.runs_count, seed, run_dir)
            summary = run_once(seed, run_dir)
        runs.append({"run": i, "seed": seed, **{k: summary[k] for k in result_keys}})
        mlflow_run.log_metrics({f"run/{k}": summary[k] for k in result_keys}, step=i)
        mlflow_run.log_artifact(str(run_dir / "summary.json"), artifact_path=f"run{i}")
        mlflow_run.log_artifact(str(run_dir / "results.jsonl"), artifact_path=f"run{i}")

    # A run with failed requests scored them as empty predictions: report it, but keep it out of the mean.
    counted = [r for r in runs if r["num_failed_requests"] == 0]
    if len(counted) < len(runs):
        logger.warning("%d / %d runs had failed requests and are not counted in the mean",
                       len(runs) - len(counted), len(runs))
    aggregate = {}
    for k in ("mean_score", "mean_prompt_tokens", "mean_generated_tokens"):
        values = [r[k] for r in counted]
        aggregate[k] = {
            "mean": statistics.fmean(values) if values else float("nan"),
            # sample std; None for a single counted run (one run has no spread)
            "std": statistics.stdev(values) if len(values) > 1 else None,
            "values": values,
        }
    overall = {
        "runs_count": args.runs_count,
        "runs_counted": len(counted),
        "runs_excluded": [r["run"] for r in runs if r not in counted],
        **aggregate,
        "runs": runs,
        **run_config,
        "seeds": [r["seed"] for r in runs],
    }
    (output_dir / "summary.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
    ms = aggregate["mean_score"]
    logger.info("Mean score over %d counted runs: %.4f%s (%s)", len(counted), ms["mean"],
                f" ± {ms['std']:.4f}" if ms["std"] is not None else "", output_dir / "summary.json")
    mlflow_run.log_metrics({
        "mean_score": ms["mean"],
        **({"mean_score_std": ms["std"]} if ms["std"] is not None else {}),
        "runs_counted": len(counted),
    })
    mlflow_run.log_artifact(str(output_dir / "summary.json"))
    mlflow_run.close()
    print(json.dumps({k: v for k, v in overall.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
