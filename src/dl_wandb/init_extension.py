"""W&B scaffold extension for dl-init."""

from __future__ import annotations

import argparse
from pathlib import Path

from dl_core.init_extensions import InitExtension, ScaffoldContext


class WandbInitExtension(InitExtension):
    """Expose W&B scaffold wiring when dl-wandb is installed."""

    name = "wandb"
    tracking_backend = "wandb"

    def display_name(self) -> str:
        """Return the prompt label for W&B support."""
        return "W&B"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Register the W&B scaffold flag."""
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            "--with-wandb",
            dest="with_wandb",
            action="store_true",
            default=None,
            help="Include W&B callback wiring and tracking defaults.",
        )
        group.add_argument(
            "--without-wandb",
            dest="with_wandb",
            action="store_false",
            default=None,
            help="Exclude W&B scaffold wiring even when dl-wandb is installed.",
        )

    def is_enabled(
        self,
        args: argparse.Namespace,
        discovered_extensions: dict[str, InitExtension],
    ) -> bool:
        """Enable W&B wiring when explicitly requested."""

        del discovered_extensions
        return self.selection_state(args) is True

    def apply(self, context: ScaffoldContext) -> None:
        """Apply W&B-specific scaffold mutations."""

        if not hasattr(context, "add_callback") or not hasattr(context, "set_tracking"):
            raise RuntimeError(
                "Upgrade deep-learning-core to a version with structured scaffold "
                "support before running dl-init --with-wandb."
            )
        context.add_dependency("deep-learning-wandb>=0.0.18,<0.1")
        context.add_gitignore_patterns(
            ".env",
            ".env.*",
            "!.env.example",
            "wandb/",
        )
        context.append_bootstrap_import("import dl_wandb  # noqa: F401")
        context.append_readme_note(
            "W&B support is enabled. Run `wandb login` and review the "
            "`callbacks.wandb` block in `configs/base.yaml` before training."
        )
        context.add_callback(
            "wandb",
            "wandb",
            entity=None,
            sweep_name=None,
            job_type="train",
            tags=[],
            log_config=True,
        )
        context.set_tracking("wandb", entity=None)
        example = context.files.get(Path(".env.example"), "")
        if not any(
            line.partition("=")[0].strip() == "WANDB_API_KEY"
            for line in example.splitlines()
        ):
            if example and not example.endswith("\n"):
                example += "\n"
            context.set_file(
                ".env.example",
                f"{example}WANDB_API_KEY=<your-wandb-api-key>\n",
            )
