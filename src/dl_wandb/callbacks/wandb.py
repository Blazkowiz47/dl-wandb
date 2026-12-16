"""Weights & Biases callback for dl-core training loops."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import wandb

from dl_core.core.base_callback import Callback
from dl_core.core.config_metadata import config_field
from dl_core.core.registry import register_callback

if TYPE_CHECKING:
    from dl_core.execution.monitoring import MetricResult


def _to_json_safe(value: Any) -> Any:
    """Convert nested config values into a W&B-safe payload."""

    if isinstance(value, dict):
        return {str(key): _to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _extract_scalars(logs: dict[str, Any] | None) -> dict[str, float]:
    """Extract scalar metrics from a callback log payload."""

    if not logs:
        return {}

    scalars: dict[str, float] = {}
    for key, value in logs.items():
        if isinstance(value, bool):
            continue
        try:
            if isinstance(value, (int, float)):
                scalar = float(value)
            elif isinstance(value, torch.Tensor) and value.numel() == 1:
                scalar = float(value.item())
            elif hasattr(value, "item") and callable(value.item):
                scalar = float(value.item())
            else:
                continue
        except Exception:
            continue
        if math.isfinite(scalar):
            scalars[key] = scalar
    return scalars


@register_callback("wandb")
class WandbCallback(Callback):
    """Log training metadata and epoch metrics to Weights & Biases."""

    scope = "main_rank"
    CONFIG_FIELDS = Callback.CONFIG_FIELDS + [
        config_field(
            "project",
            "str | None",
            "Weights & Biases project name override.",
            default=None,
        ),
        config_field(
            "entity",
            "str | None",
            "Weights & Biases entity or team name.",
            default=None,
        ),
        config_field(
            "sweep_name",
            "str | None",
            "Optional W&B group name used to organize sweep runs.",
            default=None,
        ),
        config_field(
            "job_type",
            "str",
            "W&B job type label for the run.",
            default="train",
        ),
        config_field(
            "tags",
            "list[str] | None",
            "Optional W&B tags attached to the run.",
            default=None,
        ),
        config_field(
            "notes",
            "str | None",
            "Optional W&B run notes.",
            default=None,
        ),
        config_field(
            "log_config",
            "bool",
            "Attach the trainer config to the W&B run on start.",
            default=True,
        ),
    ]

    def __init__(
        self,
        project: str | None = None,
        entity: str | None = None,
        sweep_name: str | None = None,
        job_type: str = "train",
        tags: list[str] | None = None,
        notes: str | None = None,
        log_config: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            project=project,
            entity=entity,
            sweep_name=sweep_name,
            job_type=job_type,
            tags=tags or [],
            notes=notes,
            log_config=log_config,
            **kwargs,
        )
        self.project = project
        self.entity = entity
        self.sweep_name = sweep_name
        self.job_type = job_type
        self.tags = tags or []
        self.notes = notes
        self.log_config = log_config
        self.run: Any | None = None
        self._evaluations: dict[str, set[str | int]] = {}
        self._uploaded_manifest: Path | None = None
        self._iteration_metric_defined = False
        self._rl_step_metric_defined = False
        self._rl_metric_names: set[str] = set()

    def _resolve_run_init_kwargs(self) -> dict[str, Any]:
        """Build W&B init kwargs from callback and trainer config."""

        trainer_config = getattr(self.trainer, "config", {})
        tracking = trainer_config.get("tracking", {})
        runtime = trainer_config.get("runtime", {})
        experiment = trainer_config.get("experiment", {})

        tags = list(self.tags)
        runtime_tags = runtime.get("tags", [])
        if isinstance(runtime_tags, list):
            tags.extend(str(tag) for tag in runtime_tags)

        init_kwargs = {
            "project": (
                self.project
                or tracking.get("project")
                or tracking.get("experiment_name")
                or experiment.get("name")
            ),
            "entity": self.entity or tracking.get("entity"),
            "group": (
                self.sweep_name
                or tracking.get("sweep_name")
                or tracking.get("context")
            ),
            "name": tracking.get("run_name") or runtime.get("name"),
            "job_type": self.job_type,
            "tags": tags or None,
            "notes": self.notes
            or tracking.get("description")
            or experiment.get("description"),
        }
        if self.log_config:
            init_kwargs["config"] = _to_json_safe(trainer_config)
        return {key: value for key, value in init_kwargs.items() if value is not None}

    def on_training_start(self, logs: dict[str, Any] | None = None) -> None:
        """Initialize a W&B run at the beginning of training."""

        super().on_training_start(logs)
        if not self.is_main_process():
            return
        if self.run is not None:
            return

        self._evaluations.clear()
        self._uploaded_manifest = None
        self.run = wandb.init(**self._resolve_run_init_kwargs())
        self._rl_step_metric_defined = False
        self._iteration_metric_defined = False
        self._rl_metric_names.clear()
        self._write_tracking_session()

    def _write_tracking_session(self) -> None:
        """Persist W&B session metadata inside the local artifact directory."""
        artifact_manager = getattr(self.trainer, "artifact_manager", None)
        if artifact_manager is None:
            return
        if not hasattr(artifact_manager, "save_tracking_session"):
            return
        if self.run is None:
            return

        session_data = {
            "backend": "wandb",
            "callback_id": getattr(self, "callback_id", "wandb"),
            "entity": getattr(self.run, "entity", None),
            "project": getattr(self.run, "project", None),
            "sweep_name": getattr(self.run, "group", None),
            "run_id": getattr(self.run, "id", None),
            "run_name": getattr(self.run, "name", None),
            "url": getattr(self.run, "url", None),
        }
        artifact_manager.save_tracking_session(session_data)

    def on_snapshot(
        self,
        split: str,
        index: int,
        evaluation_id: str | int,
        results: Mapping[str, MetricResult],
    ) -> None:
        """Publish valid outputs once, even when several evaluations share a step."""
        if not self.is_main_process() or self.run is None:
            return
        seen = self._evaluations.setdefault(split, set())
        if evaluation_id in seen:
            return
        seen.add(evaluation_id)
        scalars = {
            key: result.value
            for key, result in results.items()
            if result.value is not None
        }
        if scalars:
            self._log_iteration(scalars, index)

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Log scalar epoch metrics to W&B."""

        super().on_epoch_end(epoch, logs)
        if not self.is_main_process():
            return
        if self.run is None:
            return

        scalars = _extract_scalars(logs)
        if self._evaluations:
            scalars = {
                key: value
                for key, value in scalars.items()
                if key.partition("/")[0] not in self._evaluations
            }
            if scalars:
                self._log_iteration(scalars, epoch)
        elif scalars:
            wandb.log(scalars, step=epoch)

    def _log_iteration(self, scalars: dict[str, float], index: int) -> None:
        """Allow multiple evaluations at one iteration without rewinding W&B's step."""
        if not self._iteration_metric_defined:
            wandb.define_metric("dl_core/iteration")
            wandb.define_metric("*", step_metric="dl_core/iteration")
            self._iteration_metric_defined = True
        wandb.log({**scalars, "dl_core/iteration": index})

    def on_episode_end(
        self,
        episode: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Log one completed training episode."""
        if logs and logs.get("phase") == "evaluation":
            return
        self._log_rl_metrics(logs, fallback_step=episode)

    def on_update_end(
        self,
        update: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Log one completed RL optimizer update."""
        self._log_rl_metrics(logs, fallback_step=update)

    def on_evaluation_end(
        self,
        step: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Log one aggregate RL evaluation."""
        self._log_rl_metrics(logs, fallback_step=step)

    def _log_rl_metrics(
        self,
        logs: dict[str, Any] | None,
        *,
        fallback_step: int,
    ) -> None:
        """Log RL scalars against the environment-transition counter."""
        if not self.is_main_process() or self.run is None:
            return
        scalars = _extract_scalars(logs)
        if not scalars:
            return
        scalars.setdefault("global_step", float(fallback_step))
        if not self._rl_step_metric_defined:
            wandb.define_metric("global_step")
            self._rl_step_metric_defined = True
        for metric_name in scalars:
            if metric_name == "global_step" or metric_name in self._rl_metric_names:
                continue
            wandb.define_metric(metric_name, step_metric="global_step")
            self._rl_metric_names.add(metric_name)
        wandb.log(scalars)

    def on_training_end(self, logs: dict[str, Any] | None = None) -> None:
        """Keep the W&B run open until trainer finalization completes."""

        super().on_training_end(logs)

    def on_training_finalized(self, logs: dict[str, Any] | None = None) -> None:
        """Record the final status and close the W&B run."""
        super().on_training_finalized(logs)
        if not self.is_main_process():
            return
        if self.run is None:
            return

        run_status = str((logs or {}).get("status", "completed"))
        summary = getattr(self.run, "summary", None)
        if summary is not None:
            try:
                summary["dl_core/run_status"] = run_status
            except Exception as exc:
                self.logger.warning(f"Failed to record W&B run status: {exc}")
        exit_code = 0 if run_status == "completed" else 1
        try:
            wandb.finish(exit_code=exit_code)
        finally:
            self.run = None

    def on_checkpoint(self, epoch: int, metrics: dict[str, Any]) -> None:
        """Upload only files covered by a published recovery manifest."""
        super().on_checkpoint(epoch, metrics)
        if not self.is_main_process() or self.run is None:
            return
        recovery = getattr(self.trainer, "recovery", None)
        manifest = getattr(recovery, "latest_manifest", None)
        if manifest is None or manifest == self._uploaded_manifest:
            return

        from dl_core.recovery.store import committed_files

        try:
            files = committed_files(manifest)
            artifact = wandb.Artifact(
                f"recovery-{self.run.id}",
                type="checkpoint",
                metadata={"iteration": epoch, "generation": manifest.parent.name},
            )
            for path in files:
                name = path.relative_to(manifest.parent).as_posix()
                artifact.add_file(str(path), name=name)
            self.run.log_artifact(artifact)
        except Exception as exc:
            self.logger.warning(f"Failed to upload recovery {manifest}: {exc}")
            return
        self._uploaded_manifest = manifest
