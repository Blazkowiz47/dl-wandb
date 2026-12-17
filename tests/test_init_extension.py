"""Tests for the W&B init extension plugin."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dl_core.init_extensions import ProjectNames, ScaffoldContext

from dl_wandb.init_extension import WandbInitExtension


@pytest.fixture
def context(tmp_path: Path) -> ScaffoldContext:
    """A project with no metric logger and custom sweep settings."""
    return ScaffoldContext(
        target_dir=tmp_path,
        templates_dir=tmp_path,
        project=ProjectNames(
            project_name="demo",
            project_slug="demo",
            component_name="demo",
            dataset_name="demo",
            dataset_class_name="DemoDataset",
            model_name="resnet_example",
            model_class_name="ResNetExample",
            trainer_name="demo",
            trainer_class_name="DemoTrainer",
        ),
        files={
            Path("pyproject.toml"): (
                "[project]\n"
                "dependencies = [\n"
                '    "deep-learning-core",\n'
                "]\n"
            ),
            Path("README.md"): "# demo\n",
            Path("src") / "bootstrap.py": (
                '"""Project bootstrap hooks for local component loading."""\n'
            ),
            Path("configs/base.yaml"): "callbacks: {custom: {type: logger}}\n",
            Path("configs/base_sweep.yaml"): (
                "tracking:\n"
                "  # experiment_name: demo\n"
                "  # Optional tracker destination override. Defaults to the repository root name.\n"
                "  # sweep_name: demo\n"
                "  # Optional sweep grouping override. Defaults to the sweep filename.\n"
                '  run_name_template: "lr_${optimizers.classifier.lr}"\n'
                '  description_template: "learning_rate=${optimizers.classifier.lr}"\n'
            ),
        },
        enabled_extensions={"wandb"},
    )


def test_wandb_tracking_rejects_conflicting_backend(context: ScaffoldContext) -> None:
    """Reject a different sweep backend even with an inline mapping."""
    context.set_file("configs/base_sweep.yaml", "tracking: {backend: mlflow}\n")
    with pytest.raises(ValueError, match="backend"):
        WandbInitExtension().apply(context)


def test_wandb_init_extension_updates_scaffold_files(context: ScaffoldContext) -> None:
    """Merge the callback and sweep configuration exactly once."""
    extension = WandbInitExtension()
    extension.apply(context)
    files = context.files.copy()
    extension.apply(context)
    assert context.files == files

    callbacks = yaml.safe_load(context.get_file("configs/base.yaml"))["callbacks"]
    assert callbacks["custom"] == {"type": "logger"}
    assert callbacks["wandb"] == {
        "type": "wandb",
        "entity": None,
        "sweep_name": None,
        "job_type": "train",
        "tags": [],
        "log_config": True,
    }

    pyproject_text = context.get_file("pyproject.toml")
    assert '"deep-learning-core"' in pyproject_text
    assert '"deep-learning-core[wandb]"' not in pyproject_text
    assert '"deep-learning-wandb>=0.0.18,<0.1"' in pyproject_text
    assert "import dl_wandb" in context.get_file(Path("src") / "bootstrap.py")
    assert "backend: wandb" in context.get_file(Path("configs") / "base_sweep.yaml")
    assert "# experiment_name: demo" in context.get_file(
        Path("configs") / "base_sweep.yaml"
    )
    assert "# sweep_name: demo" in context.get_file(
        Path("configs") / "base_sweep.yaml"
    )
    assert "callbacks:" in context.get_file(Path("configs") / "base.yaml")
    assert "sweep_name: null" in context.get_file(Path("configs") / "base.yaml")
    assert "project:" not in context.get_file(Path("configs") / "base.yaml")
    assert "WANDB_API_KEY" in context.get_file(".env.example")
    gitignore_text = context.get_file(".gitignore")
    assert ".env" in gitignore_text
    assert ".env.*" in gitignore_text
    assert "!.env.example" in gitignore_text
    assert "wandb/" in gitignore_text


def test_preserves_project_settings(context: ScaffoldContext) -> None:
    """Project-specific wandb options take precedence over defaults."""
    context.set_file(
        "configs/base.yaml", "callbacks: {wandb: {type: wandb, log_config: false}}\n"
    )
    context.set_file("configs/base_sweep.yaml", "tracking: {entity: demo}\n")
    context.set_file(".env.example", "OTHER=value\nWANDB_API_KEY=placeholder\n")
    WandbInitExtension().apply(context)

    callbacks = yaml.safe_load(context.get_file("configs/base.yaml"))["callbacks"]
    assert callbacks["wandb"]["log_config"] is False
    tracking = yaml.safe_load(context.get_file("configs/base_sweep.yaml"))["tracking"]
    assert tracking["entity"] == "demo"
    assert context.get_file(".env.example") == "OTHER=value\nWANDB_API_KEY=placeholder\n"
