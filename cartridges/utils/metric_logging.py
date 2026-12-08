# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Metric logging.

`MetricLogger` writes everything to the local run directory:

- scalar metrics are appended, one JSON object per line, to ``<run_dir>/metrics.jsonl``
  (each line carries ``step`` and a wall-clock ``time``);
- run parameters are merged into ``<run_dir>/params.json``;
- optionally, scalars are also written with TensorBoard. The TensorBoard writer
  is imported lazily and only when ``use_tensorboard=True``;
- optionally, scalars and parameters also go to MLflow when ``mlflow_run_name`` is given and the
  ``MLFLOW_TRACKING_URI`` environment variable is set (see ``cartridges.utils.mlflow_logging``).

Every method is a no-op when ``run_dir`` is None, except that logging still goes through Python
logging. Only rank 0 should create a logger with a ``run_dir``.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False

try:
    import pynvml

    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False

METRICS_FILENAME = "metrics.jsonl"
PARAMS_FILENAME = "params.json"


def _to_scalar(value: Any):
    """Return a JSON-serialisable scalar for ``value``, or None if it is not a scalar."""
    if TORCH_AVAILABLE and isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        return value.item()
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float, str)):
        return value
    return None


class MetricLogger:
    """Local metric logger. See the module docstring for the on-disk layout."""

    def __init__(
        self,
        use_tensorboard: bool = False,
        tensorboard_log_dir: Optional[str] = None,
        run_dir: Optional[str] = None,
        mlflow_run_name: Optional[str] = None,
        mlflow_run_id_file: Optional[str] = None,
    ):
        """
        Args:
            use_tensorboard: Also write scalars/histograms with TensorBoard (lazy import).
            tensorboard_log_dir: TensorBoard log directory. Defaults to ``<run_dir>/tensorboard``.
            run_dir: Directory for ``metrics.jsonl`` and ``params.json``. Defaults to
                ``tensorboard_log_dir`` when only that is given; with neither, nothing is written
                to disk.
            mlflow_run_name: Also log to MLflow under this run name (only if MLFLOW_TRACKING_URI is
                set). Pass it on rank 0 only.
            mlflow_run_id_file: File that keeps the MLflow run id, so a resumed job continues the run.
        """
        self.run_dir = run_dir or tensorboard_log_dir
        self._metrics_file = None
        self._cached_system_metrics: Dict[str, float] = {}
        self.tb_writer = None
        self.mlflow = None
        if mlflow_run_name:
            from cartridges.utils.mlflow_logging import MLflowRun

            self.mlflow = MLflowRun(mlflow_run_name, run_id_file=mlflow_run_id_file)

        if self.run_dir:
            os.makedirs(self.run_dir, exist_ok=True)
            metrics_path = os.path.join(self.run_dir, METRICS_FILENAME)
            self._metrics_file = open(metrics_path, "a", encoding="utf-8")
            logger.info("MetricLogger: writing metrics to %s", metrics_path)
        else:
            logger.info("MetricLogger: no run_dir given, metrics are only sent to the Python logger")

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                logger.warning("TensorBoard requested but torch.utils.tensorboard is not importable; disabled")
            else:
                log_dir = tensorboard_log_dir or (os.path.join(self.run_dir, "tensorboard") if self.run_dir else None)
                if log_dir:
                    self.tb_writer = SummaryWriter(log_dir=log_dir)
                    logger.info("TensorBoard logging enabled: %s", log_dir)
                else:
                    logger.warning("TensorBoard requested without a log directory; disabled")

    # ------------------------------------------------------------------
    # Scalars, parameters
    # ------------------------------------------------------------------

    def log_metrics(
        self,
        metrics: Dict[str, Any],
        step: Optional[int] = None,
        log_system_metrics: bool = False,
    ):
        """Log scalar metrics to the metrics JSONL (and TensorBoard when enabled)."""
        if log_system_metrics:
            metrics = {**metrics, **self.get_system_metrics()}

        scalars = {}
        for key, value in metrics.items():
            scalar = _to_scalar(value)
            if scalar is not None:
                scalars[key] = scalar

        if self._metrics_file is not None:
            record = {"step": step, "time": time.time(), **scalars}
            self._metrics_file.write(json.dumps(record, default=str) + "\n")
            self._metrics_file.flush()

        if self.tb_writer is not None:
            for key, value in scalars.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self.tb_writer.add_scalar(key, value, step)

        if self.mlflow is not None:
            self.mlflow.log_metrics(scalars, step=step)

        logger.debug("metrics step=%s: %s", step, scalars)

    def log_params(self, params: Dict[str, Any]):
        """Merge ``params`` into ``<run_dir>/params.json`` (and log them to MLflow when enabled)."""
        if self.mlflow is not None:
            self.mlflow.log_params(params)
        if self.run_dir is None:
            logger.info("params: %s", params)
            return
        path = os.path.join(self.run_dir, PARAMS_FILENAME)
        existing: Dict[str, Any] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                existing = json.load(f)
        existing.update(params)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, default=str)

    def close(self):
        """Flush and close all resources."""
        if self._metrics_file is not None:
            self._metrics_file.close()
            self._metrics_file = None
        if self.tb_writer is not None:
            self.tb_writer.close()
            self.tb_writer = None
        if self.mlflow is not None:
            self.mlflow.close()
            self.mlflow = None

    @staticmethod
    def flatten_params(
        params: Dict[str, Any],
        prefix: str = "",
        sep: str = "/",
        exclude_flatten: Optional[set] = None,
        exclude_keys: Optional[set] = None,
    ) -> Dict[str, Any]:
        """Flatten a nested dict into a single-level dict with path-like keys.

        Args:
            params: Nested dict to flatten.
            prefix: Prefix prepended to all keys (e.g. "eval").
            sep: Separator between nested keys.
            exclude_flatten: Keys whose dict values should NOT be recursed into
                (stored as-is, typically large mappings like cartridge_sizes).
            exclude_keys: Keys to skip entirely.
        """
        exclude_flatten = exclude_flatten or set()
        exclude_keys = exclude_keys or set()

        def _recurse(d: Dict[str, Any], parent_key: str) -> Dict[str, Any]:
            items: Dict[str, Any] = {}
            for k, v in d.items():
                if k in exclude_keys:
                    continue
                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if k in exclude_flatten:
                    items[new_key] = v
                elif isinstance(v, dict):
                    items.update(_recurse(v, new_key))
                else:
                    items[new_key] = v
            return items

        return _recurse(params, prefix)

    # ------------------------------------------------------------------
    # System metrics (GPU utilisation / memory), sampled locally
    # ------------------------------------------------------------------

    def get_system_metrics(self) -> Dict[str, float]:
        """Return the latest cached system metrics (non-blocking). Empty until a collection has run."""
        return dict(self._cached_system_metrics)

    def kick_system_metrics_collection(self, step: int, every_n_steps: int = 5):
        """Sample GPU metrics if due this step.

        Must be called by ALL ranks every step (it is a no-op when not due). ``_avg`` keys are
        averaged across ranks, ``_min`` keys use MIN and ``_max`` keys use MAX, when a distributed
        group is initialised. The result is cached for ``get_system_metrics``.
        """
        if step % every_n_steps != 0:
            return

        local_metrics = self._collect_local_gpu_metrics()

        is_distributed = TORCH_AVAILABLE and torch.distributed.is_initialized()
        if not is_distributed or torch.distributed.get_world_size() <= 1:
            self._cached_system_metrics = local_metrics
            return

        try:
            world_size = torch.distributed.get_world_size()
            device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"

            reduced: dict[str, float] = {}
            for suffix, op in (
                ("_avg", torch.distributed.ReduceOp.SUM),
                ("_min", torch.distributed.ReduceOp.MIN),
                ("_max", torch.distributed.ReduceOp.MAX),
            ):
                keys = sorted(k for k in local_metrics if k.endswith(suffix))
                if not keys:
                    continue
                t = torch.tensor([local_metrics[k] for k in keys], dtype=torch.float64, device=device)
                torch.distributed.all_reduce(t, op=op)
                if suffix == "_avg":
                    t /= world_size
                for i, k in enumerate(keys):
                    reduced[k] = t[i].item()

            self._cached_system_metrics = reduced
        except Exception as e:
            logger.warning(f"System metrics all_reduce failed: {e}")
            self._cached_system_metrics = local_metrics

    def _collect_local_gpu_metrics(self) -> Dict[str, float]:
        """Sample GPU metrics on this node (pynvml, or torch utilisation as a fallback)."""
        metrics: Dict[str, float] = defaultdict(float)
        if PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                num_gpus = pynvml.nvmlDeviceGetCount()
                util_values = []
                mem_pct_values = []
                for i in range(num_gpus):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    util_rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem_pct = (mem_info.used / mem_info.total) * 100
                    metrics["system/gpu_memory_used_gb_avg"] += (mem_info.used / 1e9) / num_gpus
                    metrics["system/gpu_memory_total_gb_avg"] += (mem_info.total / 1e9) / num_gpus
                    metrics["system/gpu_memory_used_percentage_avg"] += mem_pct / num_gpus
                    metrics["system/gpu_utilization_percentage_avg"] += util_rates.gpu / num_gpus
                    util_values.append(util_rates.gpu)
                    mem_pct_values.append(mem_pct)
                if util_values:
                    metrics["system/gpu_utilization_percentage_min"] = min(util_values)
                    metrics["system/gpu_utilization_percentage_max"] = max(util_values)
                    metrics["system/gpu_memory_used_percentage_min"] = min(mem_pct_values)
                    metrics["system/gpu_memory_used_percentage_max"] = max(mem_pct_values)
            except Exception as e:
                logger.warning(f"Failed to get GPU metrics via pynvml: {e}")
        elif TORCH_AVAILABLE and torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            for i in range(num_gpus):
                metrics["system/gpu_utilization_percentage_avg"] += torch.cuda.utilization(i) / num_gpus
        return dict(metrics)
