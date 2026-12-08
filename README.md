# Cartridges at Scale (CAS)

Code for **Cartridges at Scale (CAS)**: training cartridges at scale. A cartridge distills a
document into a reusable key-value (KV) cache, so the model answers from the cache instead of
prefilling the document. A single cartridge for a whole collection does not scale, and cartridges
trained in isolation do not compose. CAS trains one cartridge per document, jointly, with dynamic
distractor mixing and a memory-efficient budget manager that rotates hundreds of per-document
cartridges between GPU memory and disk. Each cartridge is trained by *self-study*: the model writes
questions and answers about its document, and the cache is distilled to reproduce the model's answers
with the document in context, at a chosen compression ratio.

The pipeline has four steps, each with one entry point:

| Step | Entry point |
|---|---|
| 1. Convert a dataset to the generic JSONL format | `scripts/data_prep/convert_*.py` |
| 2. Synthesize self-study data on an OpenAI-compatible server | `scripts/synthesize.py` |
| 3. Train cartridges | `scripts/run_training.py` |
| 4. Evaluate cartridges (or the text-in-context baseline) on vLLM | `vllm serve` + `scripts/run_evaluation.py` |

## Layout

```
cartridges/        core library: training loop, KV cache, budget manager, synthesis, scoring, data
cartridges/serve/  vLLM KV connector that serves trained cartridges
scripts/           entry points, plus cartridge_definitions/ (how many cartridges, and how large)
scripts/data_prep/ converters: FinQA, QASPER, QuALITY, LongHealth, TechQA (NVIDIA) -> generic JSONL
```

## Environment

```bash
uv sync --extra serve        # or: pip install -e ".[serve]"
source .venv/bin/activate
```

Or build the same environment as a Docker image from the included `Dockerfile` (it installs from
`uv.lock`; the host needs the NVIDIA Container Toolkit). Building it downloads third-party software
under its own licenses, including NVIDIA's CUDA base image (NVIDIA Deep Learning Container License):

```bash
docker build -t cartridges .
docker run --gpus all --ipc=host -it \
  -v $PWD/data:/workspace/data \
  -v $PWD/outputs:/workspace/outputs \
  cartridges
```

- `uv.lock` pins the tested versions for Linux x86_64 (glibc 2.31+, an NVIDIA driver with CUDA 13
  support). With pip, `pyproject.toml` gives version ranges (tested: transformers 4.57.1 and 5.13.1,
  vLLM 0.24.0). The `serve` extra (vLLM) is needed for evaluation.
- Supported models: the Qwen3 and Llama 3 families. A local model directory must be named after its
  Hugging Face id (e.g. `/models/Qwen/<model>`), because chat formats are looked up by id.
- Run the commands from the repository root; they use `MODEL=<Hugging Face id or local directory>`.
- Optional MLflow tracking: install the extra (`uv sync --extra serve --extra mlflow`) and set
  `MLFLOW_TRACKING_URI` (and optionally `MLFLOW_EXPERIMENT_NAME`, default `cartridges`). Training then
  logs its parameters and metrics (a resumed run continues the same MLflow run), and each evaluation
  logs its arguments, scores, `summary.json` and `results.jsonl`. Without the variable nothing is sent.

## 1. Prepare datasets

Each converter reads the official release of its dataset and writes:

- `<split>.jsonl`: one QA record per question, used for evaluation;
- `<split>.doc_to_text.jsonl`: one `{"doc_id", "text"}` row per document, the synthesis corpus.

```bash
# FinQA: test.json from the FinQA release -> data/finqa/test.jsonl, test.doc_to_text.jsonl
python scripts/data_prep/convert_finqa_to_generic_jsonl.py \
  --input test.json \
  --output_dir data/finqa

# QASPER: the QASPER JSON release
python scripts/data_prep/convert_qasper_to_generic_jsonl.py \
  --input qasper-test.json \
  --output_dir data/qasper

# QuALITY: downloaded through Hugging Face `datasets`
python scripts/data_prep/convert_quality_to_generic_jsonl.py \
  --output_dir data/quality

# LongHealth: downloaded from the LongHealth GitHub repository
python scripts/data_prep/convert_longhealth_to_generic_jsonl.py \
  --output_dir data/longhealth \
  --first_patient 1 \
  --num_patients 20

# TechQA (NVIDIA)
python scripts/data_prep/convert_nvidia_techqa_to_generic_json.py \
  --input <path> \
  --output_dir data/techqa
```

Each converter's `--help` and docstring describe the raw input schema it expects.

## 2. Self-study synthesis

Serve the model behind an OpenAI-compatible endpoint, for example:

```bash
vllm serve $MODEL \
  --host 127.0.0.1 \
  --port 8000 \
  --reasoning-parser qwen3
```

Then generate training conversations from the document corpus:

```bash
python scripts/synthesize.py \
  --model $MODEL \
  --base-url http://127.0.0.1:8000 \
  --input-file data/finqa/test.doc_to_text.jsonl \
  --context-field text \
  --seed-prompts structuring summarization question use_case \
  --num-samples 20000 \
  --max-completion-tokens-a 4096 \
  --max-completion-tokens-b 4096 \
  --output-dir outputs/synth/finqa
```

The output is `outputs/synth/finqa/outputs/<launch>/<name>/artifact/dataset.parquet`, plus one
`dataset_<seed prompt>.parquet` per seed prompt. An interrupted run resumes from its shard
checkpoints.

For LongHealth, replace `--input-file` / `--context-field` with `--dataset longhealth`, which
covers all patients. Each prompt is then one note of a patient's record, under a header carrying
the patient ID; training reads the ID back with `--document_id_extractor longhealth`. Set
`LONGHEALTH_DATA_PATH` to a local copy of the benchmark JSON to skip the download.

`--resource-kwargs` passes extra fields (JSON) to the corpus resource's config, e.g. a patient
subset: `--resource-kwargs '{"patient_ids": ["patient_01", "patient_02"]}'`.

- `--prob-thinking`: use `1.0` for thinking models and `0.0` for non-thinking models.
- `--num-questions-per-batch`: packs several questions into one question-generation call. Raise
  `--max-completion-tokens-a` along with it.

## 3. Train cartridges

Training takes three inputs:
- the synthesized parquet (`--data_sources`; comma-separate several files);
- the document corpus;
- a *cartridge definition* entrypoint, which decides which documents get a cartridge and how many
  tokens each one has.

Launch with `torchrun` for several GPUs or nodes:

```bash
SYNTH=outputs/synth/finqa/outputs/<launch>/<name>/artifact/dataset.parquet
DOCS=data/finqa/test.doc_to_text.jsonl
NDOCS=$(wc -l < $DOCS)
torchrun --nproc_per_node 8 scripts/run_training.py \
  --model_type qwen \
  --pretrained_model_name_or_path $MODEL \
  --data_sources $SYNTH \
  --data_type local \
  --document_id_extractor generic_jsonl \
  --cartridges_entrypoint scripts.cartridge_definitions.generic_definitions.generic_jsonl_cartridges_proportional \
  --cartridges_entrypoint_kwargs "{\"docid_parquet\": \"$SYNTH\", \"doc_texts_jsonl\": \"$DOCS\", \"num_cartridges\": $NDOCS, \"max_contexts\": $NDOCS, \"target_compression\": 10}" \
  --cartridge_init_strategy cart-specific \
  --cart_init_texts_path $DOCS \
  --targets logits \
  --epochs 80 \
  --batch_size 128 \
  --packed_seq_length 8192 \
  --lr 0.05 \
  --cache_padding_strategy repeat \
  --max_active_cartridges 10 \
  --cartridge_budget 40 \
  --budget_cart_tokens 27648 \
  --rotate_every_n_steps 10 \
  --swap_fraction 0.5 \
  --per_cartridge_warmup_steps 20 \
  --prioritize_least_trained true \
  --isolation_probability 0.75 \
  --lr_scheduler_type linear \
  --lr_scheduler_warmup_steps 200 \
  --lr_scheduler_max_steps 12000 \
  --lr_scheduler_alpha_f 0.02 \
  --lr_scheduler_warmup_min_lr 0.001 \
  --empty_cache_interval 5 \
  --gradient_checkpointing false \
  --save_steps 1200 \
  --keep_last_n_states 2 \
  --output_base_dir outputs/train \
  --unique_id finqa_tc10
```

| Flag | Meaning |
|---|---|
| `target_compression` | Cartridge tokens = document tokens / ratio, rounded to `page_size` and clamped by `min/max_cartridge_size`. |
| `num_cartridges`, `max_contexts` | Number of documents that get a cartridge (all documents of the corpus). |
| `cartridge_budget` | Cartridges kept in GPU memory at once; the rest wait on disk and rotate in. Set it to the number of cartridges if they all fit. |
| `max_active_cartridges`, `budget_cart_tokens` | Cartridges and cartridge tokens trained together in one batch. |
| `lr_scheduler_max_steps` | Length of the learning-rate schedule in optimizer steps; set it to the run's length. |
| `cartridge_init_strategy cart-specific` | Initialize each cartridge from its own document's text. |

For LongHealth, use the patient-record builder and extractor:

```bash
  --document_id_extractor longhealth \
  --cartridges_entrypoint scripts.cartridge_definitions.longhealth_definitions.longhealth_proportional \
  --cartridges_entrypoint_kwargs '{"first_patient": 1, "num_patients": 20, "target_compression": 10}' \
```

All flags: `python scripts/run_training.py --help`.

The run directory is `<--output_base_dir>/<model>/<settings>/<unique_id>/training-NNN/`. It holds:

- `cartridges_step<N>.tar` every `--save_steps`, and `cartridges_final.tar` at the end, each with
  one `<cartridge>_<step|final>.pt` per document;
- `training_params.json`, whose `doc_to_cartridge_id` maps document ids to cartridge names;
- `metrics.jsonl` (training metrics, one line per logged step), `params.json` and the run
  configuration.

To resume after an interruption, rerun the same command with the same `--output_base_dir` and
`--unique_id`; it picks up the latest checkpoint. `--resume false` starts a fresh `training-NNN`.

## 4. Evaluate

**Start the server.** One vLLM server with the cartridge KV connector, one data-parallel rank per
GPU (here 8):

```bash
VLLM_USE_V2_MODEL_RUNNER=0 VLLM_KV_CACHE_LAYOUT=NHD vllm serve $MODEL \
  --host 127.0.0.1 \
  --port 8000 \
  --data-parallel-size 8 \
  --block-size 16 \
  --no-enable-prefix-caching \
  --gpu-memory-utilization 0.85 \
  --max-num-batched-tokens 16384 \
  --compilation-config '{"cudagraph_mode": "PIECEWISE"}' \
  --kv-transfer-config '{"kv_connector": "CartridgeKVConnector", "kv_connector_module_path": "cartridges.serve.vllm_cartridge_connector", "kv_role": "kv_both"}'
```

- The two environment variables and the block size, prefix-caching and KV-transfer flags are what the
  connector requires (`cartridges/serve/vllm_cartridge_connector.py`); it refuses to start with
  prefix caching on.
- `--gpu-memory-utilization 0.85` leaves room for the connector's GPU cache of cartridges (up to 8 GB
  per GPU).
- `--max-model-len` must cover the cartridge, prompt and generated tokens.
- Use data parallelism to add GPUs; keep the tensor-parallel size at 1.
- The server log shows `CartridgeKVConnector ... loaded from <path>` for every rank; check that the
  path is this repository's connector.

**Evaluate a training run.** Each question is answered from the cartridge of its own document,
matched through `metadata.context_id` and `training_params.json`:

```bash
python scripts/run_evaluation.py \
  --server-url http://127.0.0.1:8000 \
  --data-parallel-size 8 \
  --model $MODEL \
  --cartridge-dir outputs/train/<run directory>/finqa_tc10 \
  --step final \
  --eval-file data/finqa/test.jsonl \
  --scoring-variant finqa \
  --system-prompt-id finqa \
  --enable-thinking \
  --temperature 0.6 \
  --max-new-tokens 4096 \
  --runs-count 3 \
  --output-dir outputs/eval/finqa_tc10
```

The client waits for the server to come up (`--wait-for-server`, 30 minutes by default). With
`--data-parallel-size` set to the server's, all questions of one cartridge go to the same rank, which
keeps the cartridge in that GPU's cache.

`--system-prompt-id` is the dataset's name (`finqa`, `qasper`, `quality`, `longhealth`, `techqa`).
`--scoring-variant` is also the dataset's name, except for TechQA. TechQA answers are scored by an LLM
judge: use `--scoring-variant llmaaj` and point `--judge-base-url` / `--judge-model` at an
OpenAI-compatible server. The prompts and scorers are in `cartridges/data/generic/`.

Sampling is stochastic, so evaluate several times: `--runs-count 3` runs the evaluation three times
on the same server (run *i* uses seed `--seed` + *i* − 1) into `run1/`…`run3/`, and the top-level
`summary.json` reports the mean and standard deviation over the runs. A run with failed requests is
reported but not counted, and a rerun skips runs that already finished. Report independently trained
runs the same way.

- Each run's `results.jsonl` has one row per question, and its `summary.json` has the mean score,
  per-cartridge stats, and the number of failed requests (check that it is 0).
- `--step` takes a step number or `final` (the default).
- `--cartridge <file.pt>` answers every question from a single cartridge.
- Cartridges are extracted once into `--cartridge-cache-dir` (default `<output-dir>/_cartridges`),
  which the server must be able to read.

**Text-in-context baseline.** Omit `--cartridge-dir` and `--cartridge` to put each question's
`context` in the prompt. It runs on the same server. For baseline-only runs, start `vllm serve`
without `--kv-transfer-config` and `--no-enable-prefix-caching` (prefix caching then speeds up
repeated documents); never send cartridge requests to such a server.

**Without a server.** `--backend inprocess` answers with the training code's model on one GPU.
Arguments and outputs are the same, but it is slow; use it for small checks.

## Known limitations

- **Interrupted training restarts Adam for swapped-out cartridges.** With `cartridge_budget` below
  the number of cartridges, the optimizer state of cartridges held outside GPU memory is kept in
  `--offload_dir` and is not part of a checkpoint, so a resumed run restarts those cartridges'
  Adam moments from zero. Training is otherwise unaffected (parameters and the schedule resume
  normally). Avoid it by setting `cartridge_budget` to the number of cartridges when they fit.
- **A preempted request loses its cartridge.** If vLLM runs out of KV-cache space it can preempt a
  running request and recompute it later; the connector injects a cartridge only when a request is
  first scheduled, so a resumed request would answer without it. Keep the server away from that
  point (lower `--max-concurrency`, or a smaller `--max-model-len`) and check that the KV-cache
  usage the server logs stays well below 100%.

## Contributing

This code is being released solely for academic and scientific reproducibility purposes, in support of the methods and findings described in the associated publication. Pull requests are not being accepted in order to maintain the code exactly as it was used in the paper.

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This project is licensed under the Creative Commons Attribution-NonCommercial 4.0
International License (CC-BY-NC-4.0), except for third-party files that remain under their own
licenses (Apache-2.0, MIT and CC-BY-SA-4.0). The [LICENSE](LICENSE) file lists these files, each
source file carries an `SPDX-License-Identifier` header, and
[THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES) has the full license texts and attributions.

Datasets and models are not part of this repository. You download them from their sources under
their own terms; nothing in this repository grants any rights to them.

## Citation

If you use this code, please cite the paper ([arXiv:2606.04557](https://arxiv.org/abs/2606.04557)):

```bibtex
@inproceedings{hardalov-etal-2027-cartridges,
    title = "Cartridges at Scale: Training Modular {KV} Caches over Large Document Collections",
    author = "Hardalov, Momchil  and
      Iglesias, Gonzalo  and
      de Gispert, Adri{\`a}",
    booktitle = "Findings of the Association for Computational Linguistics: EACL 2027",
    year = "2027",
    address = "Athens, Greece",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/2606.04557",
}
```
