# Train from the CLI

The two Python tutorials — [Train and export a sleep-staging model](train-sleep-staging.md) and [Train a multiclass model](train-multiclass.md) — build the dataset, model, trainer, and [`RunCfg`](../reference/api.md#run-cfg) by hand. The CLI does the same thing from a YAML file: it reads fully qualified component specs, constructs the objects, and calls [`run()`](../reference/api.md#run). This page shows how to turn the Python you already wrote into a config and invoke it. For the exhaustive field list and the exact execution order, see [RunCfg and the CLI](runcfg-cli.md).

## From Python to YAML

The Python tutorial ends with a `RunCfg` you constructed yourself:

```python
configuration = RunCfg(
    experiment_name="sleep-edfx-attnsleep-python",
    model_name="attnsleep",
    model=model,
    trainer=trainer,
    train_datasets=[train_dataset],
    val_datasets=[validation_dataset],
    test_datasets=[("sleep-edfx", test_dataset)],
    output_contract=output_contract,
    deployment_dataset=train_dataset,
    batch_size=32,
    n_samples=4096,
    n_samples_test=1024,
    num_workers_dataloader=2,
    collate_fn=batch_collate,
    log_path="results/tutorial",
    expert_task="sleep",
)
```

The equivalent YAML replaces every constructed object with a mapping whose `name` is the fully qualified import path and whose remaining keys are the constructor arguments. The Python `make_dataset()` factory becomes the `data:` section, the `AttnSleep(...)` call becomes `model:`, and the `MulticlassTrainer(...)` call becomes `trainer:`.

See [`configs/examples/sleep_edfx_tutorial.yml`](https://github.com/sleepwalker-team/sleepwalker/blob/main/configs/examples/sleep_edfx_tutorial.yml) for the complete file.

Three things the CLI does for you that the Python version did by hand:

- **Context injection.** Before building the model, the CLI derives `classes`, `sequence_len`, `input_channels`, `n_channels`, `ts_len`, and `sampling_frequency` from the dataset and injects any the model's constructor accepts but the YAML omitted. That is why `model:` above needs no arguments — it cannot disagree with the data.
- **Optimizer factory.** The Python `lambda model: torch.optim.Adam(model.parameters(), lr=1e-3)` becomes a plain `optimizer:` mapping; the CLI wraps it as the factory the trainer expects.
- **File manifests.** `files:` names the YAML produced by `sleepwalker split`. Training reads its path lists; it never discovers files or generates partitions.

`collate_fn` is the one field the CLI sets for you (to `batch_collate`); in Python you must pass it explicitly or `run()` raises `ValueError`.

## Invoke the CLI

Save the config (for example `configs/examples/sleep_edfx_tutorial.yml`) and run it. Always smoke-test first:

```bash
sleepwalker check configs/examples/sleep_edfx_tutorial.yml  # find mistakes in the YAML, without reading recordings
sleepwalker dry configs/examples/sleep_edfx_tutorial.yml    # one epoch, capped patients and samples
sleepwalker train configs/examples/sleep_edfx_tutorial.yml  # the real run
```

`dry` caps patients (≤30/10/10), forces one epoch, disables MLflow, and writes everything, including the package, to a temporary directory. It exercises dataset loading, fitting, evaluation, and export without touching your real `artifacts/`. Fix missing recordings, channel errors, and incompatible shapes before the real run.

The real run writes the same artifacts the Python tutorial produced — a resumable `checkpoint.pt` and an inference `package/` — under `<log_path>/<experiment_name>/`:

```text
results/tutorial/sleep-edfx-attnsleep/
├── hparams.yml            # the resolved configuration of this run
├── results.json           # train/test losses, confusion matrices, classes, paths
├── figures/               # confusion matrices
└── final/
    ├── checkpoint.pt      # resumable trainer state plus the selected weights
    └── package/           # inference package for predict_patient()
```

To continue a run that died before finishing:

```bash
sleepwalker resume results/tutorial/sleep-edfx-attnsleep/final/checkpoint.pt
```

For cross-validation, write the subject-level split once and train one fold at a time:

```bash
sleepwalker split configs/examples/split_sleep_edfx.yml
sleepwalker train configs/examples/sleep_edfx_tutorial.yml --fold holdout
```

!!! warning "Trainers default to cuda:0"
    `MulticlassTrainer` and friends default to `device="cuda:0"`, and `sleepwalker train` does not override this. On a CPU-only machine, set `device: cpu` in the `trainer:` section or the run fails inside CUDA initialization. See the [roadmap](../roadmap.md#detect-the-training-device).

## Where to go next

- [RunCfg and the CLI](runcfg-cli.md) — every `RunCfg` field, the full YAML schema, and all CLI subcommands.
- [Train and export a sleep-staging model](train-sleep-staging.md) — the same example as Python.
- [Train a multiclass model](train-multiclass.md) — the in-depth Python tutorial.
