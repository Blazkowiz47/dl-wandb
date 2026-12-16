# Callback And Scaffold Flow

`dl-wandb` has two responsibilities:

1. Register a `wandb` callback through the normal `dl-core` callback registry
2. Register an init extension through the `dl_core.init_extensions` entry-point
   group

The init extension makes the generated experiment repository import
`dl_wandb` from `src/bootstrap.py`. That import causes the package-level
callback registration to happen before trainer setup.

It also adds a `WANDB_API_KEY` placeholder to `.env.example` if missing and
ignores real environment files and local `wandb/` run data.

With matching source checkouts, the extension adds the following named
callback to `configs/base.yaml`. It merges missing settings into existing
mappings and rejects a conflicting sweep backend.

```yaml
callbacks:
  wandb:
    type: wandb
    entity: null
    sweep_name: null
    job_type: train
    tags: []
    log_config: true
```

Keep the mapping key stable across resumes. It identifies this callback in
the saved tracking session. The `type` selects its implementation.
The main process initializes W&B once, using callback options plus the
top-level `tracking` and `runtime` config for run metadata.

The callback logs valid snapshot values once per split and evaluation ID
during the run. It uses `dl_core/iteration` so different evaluations can share
an iteration. Legacy trainers can still supply scalar epoch metrics.

Each published recovery generation becomes a version of the W&B checkpoint
artifact `recovery-<run_id>`. The callback verifies the manifest and its files
before adding shared state, rank files and the manifest. It skips incomplete
or corrupt generations. After trainer finalization it records the terminal
status in `dl_core/run_status` and closes the run.

Sweep analysis also maps terminal W&B run states into the common analyzer
statuses, so remotely finished runs become `completed` and crashed, failed,
killed, or preempted runs become `failed`.
