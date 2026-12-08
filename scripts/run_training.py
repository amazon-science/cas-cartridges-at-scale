# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Train a multi-cartridge KV cache from self-study data (local-only CLI).

Example (one cartridge per document of a generic JSONL corpus; see README for the full recipe):
    python scripts/run_training.py \
        --model_type qwen \
        --pretrained_model_name_or_path $MODEL \
        --data_sources <synthesis dir>/artifact/dataset.parquet \
        --data_type local \
        --document_id_extractor generic_jsonl \
        --cartridges_entrypoint scripts.cartridge_definitions.generic_definitions.generic_jsonl_cartridges_proportional \
        --cartridges_entrypoint_kwargs '{"docid_parquet": "<synthesis dir>/artifact/dataset.parquet", "num_cartridges": <N docs>, "doc_texts_jsonl": "data/finqa/test.doc_to_text.jsonl", "target_compression": 10}' \
        --output_base_dir ./outputs/train \
        --unique_id finqa_tc10

Multi-GPU: launch the same command with `torchrun --nproc_per_node <GPUs> scripts/run_training.py ...`
(several nodes: add --nnodes/--node_rank/--master_addr as usual).

Run artifacts are written under
``<output_base_dir>/<model>/<document_id_extractor>_.../<unique_id>/training-NNN/``.
Re-running with the same arguments resumes from the latest local checkpoint in the most recent
``training-NNN`` directory (use ``--resume false`` to start a fresh ``training-NNN``).
"""

import argparse
import importlib
import json
from pathlib import Path
from typing import Literal

from pydrantic.variables import FormatStringVariable

import cartridges.train as _train_module
from cartridges.datasets import DataSource, LossEvalDataset, TrainDataset
from cartridges.initialization import KVFromText
from cartridges.models.config import HFModelConfig, TokenizerConfig
from cartridges.train import TrainConfig, _find_latest_checkpoint
from cartridges.utils import get_logger
from cartridges.utils.doc_id_extractors import DOCUMENT_ID_EXTRACTORS
from cartridges.utils.env import setup_output_env
from cartridges.utils.evaluation_utils import LossEvalConfig
from cartridges.utils.training_utils import CartridgeConfig

logger = get_logger(__name__)


def load_cartridge_definitions(entrypoint: str, **kwargs) -> CartridgeConfig:
    """Import `module.function` and call it with kwargs to get the cartridge definitions."""
    module_path, func_name = entrypoint.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, func_name)(**kwargs)


def create_train_config(
    model_type: str,
    pretrained_model_name_or_path: str,
    tokenizer_name_or_path: str,
    data_sources: str,
    data_type: str,
    batch_size: int,
    packed_seq_length: int,
    lr: float,
    epochs: int,
    cartridges_entrypoint: str,
    cartridges_entrypoint_kwargs: dict,
    output_dir: str = ".",
    document_id_extractor: str = "longhealth",
    sequence_strategy: str = "truncate",
    targets: Literal["logits", "tokens"] = "logits",
    save_steps: int | None = None,
    keep_last_n_states: int | None = None,
    evaluate_before_training: bool = False,
    loss_eval_every_n_steps: int | None = None,
    val_data_sources: str = "",
    val_data_type: str = "local",
    verify_gradient_isolation: bool = False,
    enable_per_cartridge_backward: bool = False,
    log_per_cartridge_loss: bool = False,
    isolation_probability: float = 0.5,
    min_active_cartridges: int = 1,
    max_active_cartridges: int | None = None,
    lr_scheduler_type: str | None = None,
    lr_scheduler_warmup_steps: int | None = None,
    lr_scheduler_max_steps: int | None = None,
    lr_scheduler_alpha_f: float = 0.1,
    lr_scheduler_warmup_min_lr: float | None = None,
    cache_padding_strategy: str = "none",
    cartridge_init_strategy: str = "sequential",
    cart_init_texts_path: str | None = None,
    compression_strategy: str = "truncate",
    skip_unmapped_documents: bool = False,
    num_frozen_tokens: int = 1,
    cartridge_budget: int | None = None,
    budget_cart_tokens: int | None = None,
    rotate_every_n_steps: int = 1,
    swap_fraction: float = 1.0,
    empty_cache_interval: int = 20,
    per_cartridge_warmup_steps: int = 0,
    prioritize_least_trained: bool = False,
    profile_batches: int = 0,
    torch_compile: bool = False,
    sync_buffer_percentile: float = 0.9,
    use_fsdp: bool = False,
    gradient_checkpointing: bool = False,
    fp32_optimizer: bool = True,
    offload_optimizer_state: bool = True,
    offload_dir: str = "/tmp",
    per_cartridge_grad_clip: bool = False,
    resume: bool = False,
    save_step_zero: bool = False,
    skip_training_after_initialization: bool = False,
    fuse_layout: str = "contig",
    trainable_kv: str = "both",
    tensorboard: bool = True,
) -> TrainConfig:
    data_sources_list = data_sources.split(",") if data_sources else []

    if model_type == "llama":
        from cartridges.models.llama.modeling_llama import FlexLlamaForCausalLM
        model_cfg = HFModelConfig(pretrained_model_name_or_path=pretrained_model_name_or_path, model_cls=FlexLlamaForCausalLM)
    elif model_type == "qwen":
        from cartridges.models.qwen.modeling_qwen3 import FlexQwen3ForCausalLM
        model_cfg = HFModelConfig(pretrained_model_name_or_path=pretrained_model_name_or_path, model_cls=FlexQwen3ForCausalLM)
    else:
        raise ValueError(f"Invalid model type: {model_type}")

    if save_steps is None:
        save_steps = 256 * 32 // batch_size

    result = load_cartridge_definitions(cartridges_entrypoint, **cartridges_entrypoint_kwargs)
    if not isinstance(result, CartridgeConfig):
        raise ValueError(f"Entrypoint must return CartridgeConfig, got {type(result)}")

    use_dynamic = len(result.cartridge_definitions) >= 1
    all_cartridge_ids = list(result.cartridge_definitions.keys()) if use_dynamic else None

    extract_document_id_fn = DOCUMENT_ID_EXTRACTORS.get(document_id_extractor)
    if extract_document_id_fn is None:
        raise ValueError(f"Invalid document_id_extractor: {document_id_extractor}. Must be one of {list(DOCUMENT_ID_EXTRACTORS.keys())}")

    dataset_config = TrainDataset.Config(
        data_sources=[DataSource(path=source, type=data_type) for source in data_sources_list],
        packed_seq_length=packed_seq_length,
        sequence_strategy=sequence_strategy,
        targets=targets,
    )

    if use_dynamic:
        dataset_config.doc_to_cartridge_id = result.doc_to_cartridge_id
        dataset_config.all_cartridge_ids = all_cartridge_ids
        dataset_config.extract_document_id = extract_document_id_fn
        dataset_config.skip_unmapped_documents = skip_unmapped_documents

    lr_scheduler_config = None
    if lr_scheduler_type:
        from cartridges.train import CosWithWarmup, LinearWithWarmup
        warmup = lr_scheduler_warmup_steps or 0
        if lr_scheduler_type == "cosine":
            lr_scheduler_config = CosWithWarmup.Config(
                warmup_steps=warmup,
                max_steps=lr_scheduler_max_steps,
                alpha_f=lr_scheduler_alpha_f,
                warmup_min_lr=lr_scheduler_warmup_min_lr,
            )
        elif lr_scheduler_type == "linear":
            lr_scheduler_config = LinearWithWarmup.Config(
                warmup_steps=warmup,
                max_steps=lr_scheduler_max_steps,
                alpha_f=lr_scheduler_alpha_f,
                warmup_min_lr=lr_scheduler_warmup_min_lr,
            )
        else:
            raise ValueError(f"Invalid lr_scheduler_type: {lr_scheduler_type}. Must be 'cosine' or 'linear'")

    if use_dynamic:
        max_cart = max(result.cartridge_definitions.values())
        if cartridge_init_strategy in ("shared", "cart-specific"):
            init_max_tokens = max_cart + num_frozen_tokens
        else:
            init_max_tokens = sum(result.cartridge_definitions.values())
    else:
        init_max_tokens = list(result.cartridge_definitions.values())[0]

    train_config = TrainConfig(
        model_cfg=model_cfg,
        tokenizer_cfg=TokenizerConfig(tokenizer_name_or_path=tokenizer_name_or_path),
        evaluate_before_training=evaluate_before_training,
        kv_cache_initializer=KVFromText.Config(
            max_tokens=init_max_tokens,
            sequence_strategy=sequence_strategy,
            padding_strategy=cache_padding_strategy,
            num_frozen_tokens=num_frozen_tokens,
        ),
        lr=lr,
        lr_scheduler=lr_scheduler_config,
        epochs=epochs,
        global_batch_size=batch_size,
        dataset=dataset_config,
        save_every_n_steps=save_steps,
        keep_last_n_states=keep_last_n_states,
        loss_eval_every_n_steps=loss_eval_every_n_steps,
        loss_evals=[
            LossEvalConfig(
                dataset=LossEvalDataset.Config(
                    data_source=DataSource(path=source, type=val_data_type),
                    sequence_strategy=sequence_strategy,
                    # not needed for NLL; kept for other loss types
                    targets="tokens",
                ),
                name=Path(source).stem,
            )
            for source in val_data_sources.split(",") if val_data_sources
        ],
        distributed_backend="nccl",
        tensorboard=tensorboard,
        output_dir=output_dir,
        name=FormatStringVariable("train_lr{lr}"),
    )

    train_config.resume = resume
    if cartridge_budget is not None:
        train_config.cartridge_budget = cartridge_budget
    if budget_cart_tokens is not None:
        train_config.budget_cart_tokens = budget_cart_tokens
    assert rotate_every_n_steps >= 1, f"rotate_every_n_steps must be >= 1, got {rotate_every_n_steps}"
    train_config.rotate_every_n_steps = rotate_every_n_steps
    train_config.swap_fraction = swap_fraction
    train_config.empty_cache_interval = empty_cache_interval
    train_config.per_cartridge_warmup_steps = per_cartridge_warmup_steps
    train_config.prioritize_least_trained = prioritize_least_trained
    train_config.profile_batches = profile_batches
    train_config.torch_compile = torch_compile
    train_config.sync_buffer_percentile = sync_buffer_percentile
    train_config.use_fsdp = use_fsdp
    train_config.gradient_checkpointing = gradient_checkpointing
    train_config.fp32_optimizer = fp32_optimizer
    train_config.offload_optimizer_state = offload_optimizer_state
    train_config.offload_dir = offload_dir
    train_config.per_cartridge_grad_clip = per_cartridge_grad_clip

    if use_dynamic:
        train_config.cartridge_sizes = result.cartridge_definitions
        train_config.verify_gradient_isolation = verify_gradient_isolation
        train_config.enable_per_cartridge_backward = enable_per_cartridge_backward
        train_config.log_per_cartridge_loss = log_per_cartridge_loss
        train_config.isolation_probability = isolation_probability
        train_config.min_active_cartridges = min_active_cartridges
        train_config.max_active_cartridges = max_active_cartridges
        train_config.cartridge_init_strategy = cartridge_init_strategy
        train_config.compression_strategy = compression_strategy
        if cart_init_texts_path:
            train_config.cart_init_texts_path = cart_init_texts_path

    train_config.save_step_zero = save_step_zero
    train_config.skip_training_after_initialization = skip_training_after_initialization
    train_config.fuse_layout = fuse_layout
    train_config.trainable_kv = trainable_kv
    return train_config


def _training_dirs(output_dir: Path) -> list[Path]:
    """Return sorted list of training-NNN directories under output_dir."""
    if not output_dir.exists():
        return []
    return sorted(d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("training-"))


def _next_training_dir(output_dir: Path) -> Path:
    """Return the next training-NNN directory under output_dir."""
    existing = _training_dirs(output_dir)
    if not existing:
        return output_dir / "training-001"
    num = int(existing[-1].name.split("-")[1]) + 1
    return output_dir / f"training-{num:03d}"


def _find_local_run_dir(output_dir: Path) -> str | None:
    """Return the most recent training-NNN dir under output_dir that holds a checkpoint, or None."""
    for candidate in reversed(_training_dirs(output_dir)):
        if _find_latest_checkpoint(str(candidate)) is not None:
            return str(candidate)
    return None


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a multi-cartridge KV cache (local only).")
    parser.add_argument("--model_type", required=True, choices=["llama", "qwen"])
    parser.add_argument("--pretrained_model_name_or_path", required=True,
        help="HF model id or local path to the model.")
    parser.add_argument("--tokenizer_name_or_path", default=None,
        help="Defaults to --pretrained_model_name_or_path.")
    parser.add_argument("--data_sources", required=True,
        help="Comma-separated local training data paths.")
    parser.add_argument("--data_type", default="local_hf")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--packed_seq_length", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=2e-2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--save_steps", type=int)
    parser.add_argument("--keep_last_n_states", type=int, default=None,
        help="Number of optimizer/training states to keep on disk (for resuming). Cartridge "
             "archives are always kept. None (default) keeps all.")
    parser.add_argument("--evaluate_before_training", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--loss_eval_every_n_steps", type=int, default=None)
    parser.add_argument("--val_data_sources", default="",
        help="Comma-separated local validation data paths (NLL evaluation).")
    parser.add_argument("--val_data_type", default="local_hf")
    parser.add_argument("--verify_gradient_isolation", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--enable_per_cartridge_backward", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--log_per_cartridge_loss", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--isolation_probability", type=float, default=0.5)
    parser.add_argument("--min_active_cartridges", type=int, default=1)
    parser.add_argument("--max_active_cartridges", type=int, default=None)
    parser.add_argument("--fuse_layout", choices=["stack", "contig"], default="contig",
        help="Where the query sits relative to a fused cartridge set during training.")
    parser.add_argument("--trainable_kv", choices=["both", "keys", "values"], default="both",
        help="Which side of the (keys, values) pair trains.")
    parser.add_argument("--sequence_strategy", default="truncate", choices=["truncate", "pad", "disabled"])
    parser.add_argument("--lr_scheduler_type", default=None, choices=[None, "cosine", "linear"],
        help="Learning rate scheduler type. None (default) means no scheduler.")
    parser.add_argument("--lr_scheduler_warmup_steps", type=int, default=None)
    parser.add_argument("--lr_scheduler_max_steps", type=int, default=None,
        help="Steps over which the schedule decays (after this, the final LR is used).")
    parser.add_argument("--lr_scheduler_alpha_f", type=float, default=0.1,
        help="Final learning rate multiplier (final_lr = initial_lr * alpha_f).")
    parser.add_argument("--lr_scheduler_warmup_min_lr", type=float, default=None,
        help="Minimum learning rate during warmup (default: 10%% of initial LR).")
    parser.add_argument("--cartridge_init_strategy", default="sequential",
        choices=["sequential", "shared", "cart-specific"],
        help="How to initialize cartridges from the KV cache. 'sequential' (default) gives each "
             "cartridge a unique slice; 'shared' initializes every cartridge with the same first-K "
             "tokens; 'cart-specific' initializes each cartridge from its own text (requires "
             "--cart_init_texts_path).")
    parser.add_argument("--cart_init_texts_path", default=None,
        help='JSONL mapping doc_id to init text, one {"doc_id": ..., "text": ...} per line '
             "(for the cart-specific init strategy).")
    parser.add_argument("--compression_strategy", default="truncate",
        choices=["truncate", "mean_pool", "max_pool", "topk_norm", "sliding_window"],
        help="How to compress a document's KV cache into the cartridge size (cart-specific init only).")
    parser.add_argument("--cache_padding_strategy", default="none", choices=["none", "zero", "repeat"],
        help="How to pad the KV cache when the initialization text is shorter than required.")
    parser.add_argument("--num_frozen_tokens", type=int, default=1,
        help="Number of frozen leading tokens (e.g. BOS).")
    parser.add_argument("--targets", default="logits", choices=["logits", "tokens"])
    parser.add_argument("--skip_unmapped_documents", type=lambda x: x.lower() == "true", default=False,
        help="Silently skip training samples whose document ID has no cartridge mapping.")
    parser.add_argument("--cartridge_budget", type=int, default=None,
        help="Maximum number of cartridges on GPU at once. Enables budget-aware batching. "
             "Defaults to the total cartridge count (all on GPU).")
    parser.add_argument("--budget_cart_tokens", type=int, default=None,
        help="Fixed token budget for the KV cache; cartridges exceeding it are dropped.")
    parser.add_argument("--rotate_every_n_steps", type=int, default=1,
        help="Optimizer steps between cartridge pool rotations (1 = every step).")
    parser.add_argument("--swap_fraction", type=float, default=1.0,
        help="Fraction of the GPU pool to swap at each rotation (0.0-1.0).")
    parser.add_argument("--empty_cache_interval", type=int, default=20,
        help="Call empty_cache() every N pool rotations. 0 = never.")
    parser.add_argument("--per_cartridge_warmup_steps", type=int, default=0,
        help="Optimizer steps over which a freshly-trained cartridge ramps its LR up to the global LR.")
    parser.add_argument("--prioritize_least_trained", type=lambda x: x.lower() == "true", default=False,
        help="Pool rotation preferentially swaps in the least-trained cartridges.")
    parser.add_argument("--profile_batches", type=int, default=0,
        help="Profile the first N batches with CUDA-synced timing. 0 = disabled.")
    parser.add_argument("--torch_compile", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--sync_buffer_percentile", type=float, default=0.9,
        help="Percentile of cartridge sizes used to size the gradient sync buffer.")
    parser.add_argument("--use_fsdp", type=lambda x: x.lower() == "true", default=False,
        help="Use FSDP2 for base model sharding instead of DDP.")
    parser.add_argument("--gradient_checkpointing", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--fp32_optimizer", type=lambda x: x.lower() == "true", default=True,
        help="Keep cartridge params in fp32 for the optimizer step.")
    parser.add_argument("--offload_optimizer_state", type=lambda x: x.lower() == "true", default=True,
        help="Offload Adam state to disk for CPU-resident cartridges.")
    parser.add_argument("--offload_dir", type=str, default="/tmp",
        help="Directory for Adam state offloading.")
    parser.add_argument("--per_cartridge_grad_clip", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--document_id_extractor", default="longhealth",
        choices=["longhealth", "generic_jsonl"])
    parser.add_argument("--cartridges_entrypoint", required=True,
        help="Dotted path 'package.module.function' returning a CartridgeConfig.")
    parser.add_argument("--cartridges_entrypoint_kwargs", default="{}",
        help="JSON object of keyword arguments passed to the entrypoint.")
    parser.add_argument("--tensorboard", type=lambda x: x.lower() == "true", default=True,
        help="Write tensorboard logs next to the run directory (if tensorboard is installed).")
    parser.add_argument("--resume", type=lambda x: x.lower() == "true", default=True,
        help="Resume from the latest local checkpoint if one exists (default: True).")
    parser.add_argument("--save_step_zero", type=lambda x: x.lower() == "true", default=False,
        help="Save cartridge checkpoints at step 0 (right after initialization).")
    parser.add_argument("--skip_training_after_initialization", type=lambda x: x.lower() == "true", default=False,
        help="Exit after initialization (and step-0 save) without training.")
    parser.add_argument("--output_base_dir", required=True)
    parser.add_argument("--unique_id", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_argparser().parse_args(argv)

    cartridges_entrypoint_kwargs = json.loads(args.cartridges_entrypoint_kwargs)
    tokenizer_name_or_path = args.tokenizer_name_or_path or args.pretrained_model_name_or_path

    # Cartridge sizes are counted with the trained model's tokenizer unless the kwargs name one
    if "tokenizer_name" not in cartridges_entrypoint_kwargs:
        cartridges_entrypoint_kwargs["tokenizer_name"] = tokenizer_name_or_path

    # Load cartridge definitions to get num_cartridges and the sum of sizes for the output path
    result = load_cartridge_definitions(args.cartridges_entrypoint, **cartridges_entrypoint_kwargs)
    num_cartridges = len(result.cartridge_definitions)
    sum_cartridge_sizes = sum(result.cartridge_definitions.values())
    entrypoint_name = args.cartridges_entrypoint.split(".")[-1]

    lr_sched_suffix = ""
    if args.lr_scheduler_type:
        lr_sched_suffix = f"_lrs{args.lr_scheduler_type}"
        if args.lr_scheduler_warmup_steps:
            lr_sched_suffix += f"_warm{args.lr_scheduler_warmup_steps}"
        if args.lr_scheduler_max_steps:
            lr_sched_suffix += f"_max{args.lr_scheduler_max_steps}"
        if args.lr_scheduler_alpha_f != 0.1:
            lr_sched_suffix += f"_alpha{args.lr_scheduler_alpha_f}"

    model_name_for_path = args.pretrained_model_name_or_path.replace("/", "_")
    budget_suffix = ""
    if args.cartridge_budget is not None:
        budget_suffix += f"_bgt{args.cartridge_budget}"
    if args.max_active_cartridges is not None:
        budget_suffix += f"_act{args.max_active_cartridges}"
    if args.rotate_every_n_steps != 1:
        budget_suffix += f"_rot{args.rotate_every_n_steps}"

    output_dir = (
        Path(args.output_base_dir)
        / model_name_for_path
        / f"{args.document_id_extractor}_bs{args.batch_size}_seq{args.packed_seq_length}_cart{sum_cartridge_sizes}_ep{args.epochs}_lr{args.lr}{lr_sched_suffix}_{args.sequence_strategy}_{args.targets}_numcart{num_cartridges}{budget_suffix}_{entrypoint_name}"
        / args.unique_id
    )
    setup_output_env(output_dir)

    config = create_train_config(
        model_type=args.model_type,
        pretrained_model_name_or_path=args.pretrained_model_name_or_path,
        tokenizer_name_or_path=tokenizer_name_or_path,
        data_sources=args.data_sources,
        data_type=args.data_type,
        batch_size=args.batch_size,
        packed_seq_length=args.packed_seq_length,
        lr=args.lr,
        epochs=args.epochs,
        cartridges_entrypoint=args.cartridges_entrypoint,
        cartridges_entrypoint_kwargs=cartridges_entrypoint_kwargs,
        output_dir=str(output_dir),
        document_id_extractor=args.document_id_extractor,
        sequence_strategy=args.sequence_strategy,
        targets=args.targets,
        save_steps=args.save_steps,
        keep_last_n_states=args.keep_last_n_states,
        evaluate_before_training=args.evaluate_before_training,
        loss_eval_every_n_steps=args.loss_eval_every_n_steps,
        val_data_sources=args.val_data_sources,
        val_data_type=args.val_data_type,
        verify_gradient_isolation=args.verify_gradient_isolation,
        enable_per_cartridge_backward=args.enable_per_cartridge_backward,
        log_per_cartridge_loss=args.log_per_cartridge_loss,
        isolation_probability=args.isolation_probability,
        min_active_cartridges=args.min_active_cartridges,
        max_active_cartridges=args.max_active_cartridges,
        fuse_layout=args.fuse_layout,
        trainable_kv=args.trainable_kv,
        lr_scheduler_type=args.lr_scheduler_type,
        lr_scheduler_warmup_steps=args.lr_scheduler_warmup_steps,
        lr_scheduler_max_steps=args.lr_scheduler_max_steps,
        lr_scheduler_alpha_f=args.lr_scheduler_alpha_f,
        lr_scheduler_warmup_min_lr=args.lr_scheduler_warmup_min_lr,
        cache_padding_strategy=args.cache_padding_strategy,
        cartridge_init_strategy=args.cartridge_init_strategy,
        cart_init_texts_path=args.cart_init_texts_path,
        compression_strategy=args.compression_strategy,
        skip_unmapped_documents=args.skip_unmapped_documents,
        num_frozen_tokens=args.num_frozen_tokens,
        cartridge_budget=args.cartridge_budget,
        budget_cart_tokens=args.budget_cart_tokens,
        rotate_every_n_steps=args.rotate_every_n_steps,
        swap_fraction=args.swap_fraction,
        empty_cache_interval=args.empty_cache_interval,
        per_cartridge_warmup_steps=args.per_cartridge_warmup_steps,
        prioritize_least_trained=args.prioritize_least_trained,
        profile_batches=args.profile_batches,
        torch_compile=args.torch_compile,
        sync_buffer_percentile=args.sync_buffer_percentile,
        use_fsdp=args.use_fsdp,
        gradient_checkpointing=args.gradient_checkpointing,
        fp32_optimizer=args.fp32_optimizer,
        offload_optimizer_state=args.offload_optimizer_state,
        offload_dir=args.offload_dir,
        per_cartridge_grad_clip=args.per_cartridge_grad_clip,
        resume=args.resume,
        save_step_zero=args.save_step_zero,
        skip_training_after_initialization=args.skip_training_after_initialization,
        tensorboard=args.tensorboard,
    )

    # Choose the run directory here (rank 0); other ranks receive it via broadcast inside train().
    existing_run_dir = _find_local_run_dir(output_dir) if args.resume else None
    if existing_run_dir is not None:
        config.run_dir = existing_run_dir
        logger.info(f"Resuming into existing run_dir: {config.run_dir}")
    else:
        config.resume = False
        run_dir = _next_training_dir(output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        config.run_dir = str(run_dir)
        config.to_yaml(str(run_dir / "config.yaml"))
        logger.info(f"Starting fresh run_dir: {config.run_dir}")

    _train_module.train(config)


if __name__ == "__main__":
    main()
