# dl-wandb Documentation

`deep-learning-wandb==0.0.18` requires `deep-learning-core>=0.1.17,<0.2`.

## What's New in 0.0.18?

- The W&B callback logs valid values from finalized evaluations once per
  split and evaluation ID, and verifies committed recovery artifacts.
- The [scaffold extension](technical/1_callback_and_scaffold.md)
  adds a named callback and preserves existing project settings.

- [Release History](../RELEASES.md)
- [`dl-core`](https://github.com/Blazkowiz47/dl-core)
- [`dl-azure`](https://github.com/Blazkowiz47/dl-azure)
- [`dl-mlflow`](https://github.com/Blazkowiz47/dl-mlflow)

- [TLDR: Install and Enable](./tldr/1_install_and_enable.md)
- [Guide: Wiring W&B Into an Experiment Repo](
  ./guide/1_wiring_wandb_into_an_experiment_repo.md
  )
- [Technical: Callback and Scaffold Flow](./technical/1_callback_and_scaffold.md)
