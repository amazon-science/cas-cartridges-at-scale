# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Optional MLflow tracking for training and evaluation.

Off unless the standard ``MLFLOW_TRACKING_URI`` environment variable is set and ``mlflow`` is
installed (``pip install -e ".[mlflow]"``). The experiment is ``MLFLOW_EXPERIMENT_NAME``
(default ``cartridges``). Authentication and server settings are left to MLflow's own environment
variables. MLflow errors never stop a run: they are logged as warnings, and logging is switched off
after a few consecutive failures.
"""
from __future__ import annotations

import logging
import math
import os
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENT = "cartridges"
_MAX_PARAM_LEN = 500  # parameter value limit of older MLflow servers
_BATCH = 100  # parameters per request
_MAX_FAILURES = 3
_BAD_KEY_CHARS = re.compile(r"[^0-9A-Za-z_\-. /]")


def _key(key: Any) -> str:
    return _BAD_KEY_CHARS.sub("_", str(key))[:250]


class MLflowRun:
    """One MLflow run. Every method is a no-op when MLflow is off."""

    def __init__(self, run_name: str, run_id_file: Optional[str] = None, tags: Optional[Dict[str, str]] = None):
        """
        Args:
            run_name: Name of a new run.
            run_id_file: If given, the run id is stored in this file, and a later process that passes
                the same file resumes that run instead of starting a new one (training resume).
            tags: Tags set on the run.
        """
        self._mlflow = None
        self._failures = 0
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            return
        try:
            import mlflow
        except ImportError:
            logger.warning("MLFLOW_TRACKING_URI is set but mlflow is not installed "
                           "(pip install -e '.[mlflow]'); MLflow logging is off")
            return
        try:
            mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT))
            run_id = None
            if run_id_file and os.path.exists(run_id_file):
                with open(run_id_file) as f:
                    run_id = f.read().strip() or None
            run = mlflow.start_run(run_id=run_id, run_name=None if run_id else run_name, tags=tags)
            if run_id_file:
                with open(run_id_file, "w") as f:
                    f.write(run.info.run_id)
        except Exception as e:  # noqa: BLE001 - tracking must never stop a run
            logger.warning("MLflow logging is off: could not start a run (%s: %s)", type(e).__name__, e)
            return
        self._mlflow = mlflow
        logger.info("MLflow run %s (%s)", run.info.run_id, "resumed" if run_id else "new")

    @property
    def active(self) -> bool:
        return self._mlflow is not None

    def _call(self, what: str, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
            self._failures = 0
        except Exception as e:  # noqa: BLE001
            self._failures += 1
            logger.warning("MLflow %s failed (%s: %s)", what, type(e).__name__, e)
            if self._failures >= _MAX_FAILURES:
                logger.warning("MLflow logging is off after %d consecutive failures", self._failures)
                self._mlflow = None

    def log_params(self, params: Dict[str, Any]):
        if not self.active:
            return
        items = [(_key(k), str(v)[:_MAX_PARAM_LEN]) for k, v in params.items()]
        for i in range(0, len(items), _BATCH):
            if self.active:
                self._call("log_params", self._mlflow.log_params, dict(items[i:i + _BATCH]))

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None):
        if not self.active:
            return
        values = {
            _key(k): float(v) for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        }
        if values:
            self._call("log_metrics", self._mlflow.log_metrics, values, step=step)

    def log_artifact(self, path: str, artifact_path: Optional[str] = None):
        if self.active and os.path.exists(path):
            self._call("log_artifact", self._mlflow.log_artifact, path, artifact_path=artifact_path)

    def close(self, status: str = "FINISHED"):
        if self.active:
            self._call("end_run", self._mlflow.end_run, status=status)
        self._mlflow = None
