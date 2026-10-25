"""Mirror registrations to MLflow when it is installed (the `[ops]` extra).

The file registry stays the source of truth: a missing or failing MLflow never fails a
registration. Where runs go is MLflow's own config (`MLFLOW_TRACKING_URI`, else ./mlruns).
"""

import importlib
import warnings
from pathlib import Path
from typing import Any

from codemix.domain.registry import ModelVersion


def mirror_registration(mv: ModelVersion, artifact: Path) -> bool:
    """Log `mv` as an MLflow run (tags, metrics, artifact). False if skipped or failed."""
    try:
        mlflow: Any = importlib.import_module("mlflow")  # optional; stubs vary by version
    except ImportError:
        return False
    try:
        with mlflow.start_run(run_name=f"{mv.name}-v{mv.version}"):
            mlflow.set_tags(
                {
                    "codemix.model": mv.name,
                    "codemix.version": str(mv.version),
                    "codemix.stage": mv.stage.value,
                    "codemix.data_manifest_sha256": mv.data_manifest_sha256 or "",
                }
            )
            if mv.metrics:
                mlflow.log_metrics(dict(mv.metrics))
            if artifact.is_dir():
                mlflow.log_artifacts(str(artifact), artifact_path=mv.name)
            else:
                mlflow.log_artifact(str(artifact), artifact_path=mv.name)
    except Exception as e:  # a mirror must never break the registry
        warnings.warn(f"MLflow mirror of {mv.ref} failed: {e}", stacklevel=2)
        return False
    return True
