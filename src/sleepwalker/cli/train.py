#!/usr/bin/env python3
"""Run a standard Sleepwalker training configuration.

This tool is a small YAML adapter around the normal Python training API.  The
complete tutorial is ``configs/examples/sleep_edfx_multiclass.yml``.  Components use a
fully qualified ``name`` and put constructor arguments directly beside it::

    data:
      name: sleepwalker.datasets.HSP.HSP
      channels:
        - logical_name: SpO2
          physical_names: [SaO2, SpO2, SPO2]
          preprocessors:
            - name: sleepwalker.datasets.normalizer.SaturationFilterNormalizer.SaturationFilterNormalizer
              fs: 100
      files: data/hsp-split.yml
      patient_filter:
        - name: sleepwalker.training.files.filter_edf_files
          min_duration: 30min
        - name: sleepwalker.datasets.HSP.filter_hsp_annotation_labels
          required_labels: [n1, n2, n3, rem]

    model:
      name: sleepwalker.models.UTime.UTime

    output_contract:
      type: single-head-multiclass
      classes: [desaturation, no_desaturation]
      sequence_len: 1
      step: 30s
      offset: 0s

    trainer:
      name: sleepwalker.trainer.MulticlassTrainer.MulticlassTrainer
      epochs: 30
      optimizer:
        name: torch.optim.Adam
        lr: 0.001

    run:
      experiment_name: desaturation_hsp
      batch_size: 128
      n_samples: 250000
      num_workers_dataloader: 8

``data`` may be a list for multi-dataset training. Nested components such as
``deployment.composition.compose_experts`` use the same fully
qualified ``name`` syntax.

``files`` either names selectors for a newly generated split, as above, or is
the path to a precomputed YAML split.  ``tools/split.py`` creates holdout and
cross-validation manifests in this shape::

    folds:
      holdout:
        train: [/data/sub-1.edf]
        validation: [/data/sub-2.edf]
        test: [/data/sub-3.edf]

An optional ``patient_filter`` narrows each base partition for the current
experiment before dataset initialization without reassigning any patient. Use
``--fold fold_0`` to train one fold from a cross-validation manifest.

Callbacks remain ordinary Python functions.  ``prepare_annotations``,
``prepare_target``, and ``prepare_sample`` are bound with ``functools.partial``;
optimizers and schedulers are delayed until their dependency exists.

Supported: standard RunCfg runs, custom filtering selectors, preparation
callbacks, multiple datasets, nested/composite models, MulticlassTrainer and
MultiLabelTrainer configurations.  Not supported: custom control flow,
multi-stage experiments, result aggregation, or defining Python expressions in
YAML.  Use a normal training script for those cases.

The ``dry`` command is the main validation path.  It performs a real one-epoch run
using at most 30 training patients and 10 validation/test patients (shared
across data entries), with small sample budgets and no MLflow logging.

Use ``train CONFIG`` for a new run and ``resume CHECKPOINT`` to reconstruct a
run from the checkpoint and the ``hparams.yml`` stored at the run root.
"""

from __future__ import annotations

import argparse
import copy
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/sleepwalker-matplotlib")

import pandas as pd
import torch

from sleepwalker.config import (
    apply_patient_filter,
    build_callback,
    build_channel,
    build_component,
    build_factory,
    build_value,
    import_name,
    read_yaml,
    select_fold,
)
from sleepwalker.contract import (
    validate_model_input,
    validate_output_contract,
)
from sleepwalker.datasets.Basedataset import BaseDataset, batch_collate
from sleepwalker.datasets.MultiDataset import combine_datasets
from sleepwalker.datasets.NumpyDataset import NumpyDataset
from sleepwalker.datasets.PairedDataset import PairedDataset
from sleepwalker.deployment import PackagedModel
from sleepwalker.trainer.BatchTrainer import BatchTrainer
from sleepwalker.trainer.Run import (
    RunCfg,
    require_export_contract,
    run,
    seed_everything,
)
from sleepwalker.trainer.utils.disk import load_checkpoint
from sleepwalker.utils import logger

#TODO: Sometimes delayed output -> review
DATA_FIELDS = {
    "files", #TODO: REVIEW THIS PART
    "num_workers",
    "strict",
    "label",
    "patient_filter",
}
CONFIG_FIELDS = {"seed", "fold", "data", "output_contract", "model", "trainer", "run"}
DRY_RUN_PATIENTS = {"train": 30, "validation": 10, "test": 10}


def build_dataset(entry: Mapping[str, Any], output_contract: dict[str, Any] | None = None) -> BaseDataset | NumpyDataset:
    """Build the dataset shown in one ``data`` entry."""
    spec = {key: value for key, value in entry.items() if key not in DATA_FIELDS}
    if "channels" in spec:
        spec["channels"] = [build_channel(channel) for channel in spec["channels"]]
    for callback_name in ("prepare_annotations", "prepare_target", "prepare_sample", "prepare_channels"):
        if callback_name in spec:
            spec[callback_name] = build_callback(spec[callback_name], {"output_contract": output_contract, "annotation_labels": entry.get("annotation_labels", [])})
    dataset = build_component(spec)
    if output_contract is not None and output_contract["type"] == "single-head-multiclass":
        dataset.classes = list(output_contract["classes"])
    return dataset


def initialize_datasets(config: Mapping[str, Any], dry_run: bool = False, fold: str | None = None, input_template: BaseDataset | PairedDataset | None = None) -> tuple[list[Any], list[Any], list[tuple[str, Any]]]:
    """Load patient paths and initialize every train/validation/test dataset."""
    entries = config["data"] if isinstance(config["data"], list) else [config["data"]]
    train_datasets, validation_datasets, test_datasets = [], [], []

    for entry in entries:
        template: Any = build_dataset(entry, config.get("output_contract"))
        manifest = read_yaml(entry["files"])
        split = manifest["folds"][select_fold(manifest, fold)]
        workers = (
            min(int(entry.get("num_workers", 4)), 2)
            if dry_run
            else int(entry.get("num_workers", 4))
        )
        patients_per_entry = {
            role: max(1, limit // len(entries))
            for role, limit in DRY_RUN_PATIENTS.items()
        }

        for role in ("train", "validation", "test"):
            patients = split[role]
            dataset: Any = template.clone() if hasattr(template, "clone") else build_dataset(entry, config.get("output_contract"))
            if entry.get("patient_filter") is not None:
                filtered = apply_patient_filter(
                    entry["patient_filter"],
                    patients,
                    dataset,
                    num_workers=workers,
                )
                logger.info(
                    f"Configured patient filter for {role} kept "
                    f"{len(filtered)}/{len(patients)} paths."
                )
                patients = filtered
            if dry_run:
                patients = patients[: patients_per_entry[role]]
            if not patients:
                continue
            if isinstance(input_template, PairedDataset):
                dataset = PairedDataset({name: source.clone() for name, source in input_template.datasets.items()}, base=dataset, input_offsets=input_template.input_offsets)
            if isinstance(dataset, NumpyDataset):
                cached_patients = {str(patient) for shard in dataset.patient_shards for patient in shard.tolist()}
                outside_partition = cached_patients - set(patients)
                if outside_partition:
                    raise ValueError(f"NumPy cache includes patients outside the {role} partition: {sorted(outside_partition)[:5]}. Use a cache exported for this partition.")
            else:
                dataset.initialize(patients, workers, strict=bool(entry.get("strict", False)))
            if role == "train":
                train_datasets.append(dataset)
            elif role == "validation":
                validation_datasets.append(dataset)
            elif role == "test":
                label = str(entry.get("label", dataset.__class__.__name__))
                test_datasets.append((label, dataset))

    return train_datasets, validation_datasets, test_datasets


def run_options_from_dict(config: Mapping[str, Any], *, dry_run: bool, fold: str | None) -> dict[str, Any]:
    run_options = copy.deepcopy(config["run"])
    if fold is not None:
        run_options["experiment_name"] = f"{run_options['experiment_name']}-{fold}"
        run_options.setdefault("tags", {})["fold"] = fold
    run_options.setdefault("model_name", str(config["model"]["name"]).split(".")[-1])
    run_options["collate_fn"] = build_callback(run_options.get("collate_fn")) or batch_collate
    metadata = copy.deepcopy(dict(config))
    if fold is not None:
        metadata["fold"] = fold
    run_options["meta_data"] = metadata
    if dry_run:
        run_options["experiment_name"] = f"{run_options['experiment_name']}-dry-run"
        run_options["batch_size"] = min(int(run_options["batch_size"]), 16)
        run_options["n_samples"] = min(int(run_options.get("n_samples") or 512), 512)
        run_options["n_samples_test"] = min(int(run_options.get("n_samples_test") or 256), 256)
        run_options["n_samples_validation"] = min(int(run_options.get("n_samples_validation") or 256), 256)
        run_options["num_workers_dataloader"] = 0
        run_options["test_repeats"] = [1]
        run_options["use_mlflow"] = False
        run_options["package_path"] = None
        run_options["log_path"] = tempfile.mkdtemp(prefix="sleepwalker-dry-run-")
    return run_options


def build_training(config: Mapping[str, Any], dry_run: bool = False) -> tuple:
    """Build the model and trainer without opening any recording."""
    contract = config.get("output_contract")
    if contract is not None:
        validate_output_contract(contract)
    seed_everything(int(config.get("seed", 17)))
    entries = config["data"] if isinstance(config["data"], list) else [config["data"]]
    context_dataset = build_dataset(entries[0], contract)
    sequence_len = contract["sequence_len"] if contract is not None and contract["type"] == "single-head-multiclass" else 1
    context = {
        "dataset": context_dataset,
        "output_contract": contract,
        "outputs": contract["tasks"] if contract is not None and contract["type"] == "multitask" else None,
        "classes": context_dataset.get_classes(),
        "sequence_len": sequence_len,
    }
    input_channels = context_dataset.get_input_channels()
    if not isinstance(input_channels, Mapping):
        context.update({
            "input_channels": input_channels,
            "n_channels": len(input_channels),
            "ts_len": context_dataset.get_timeseries_len(),
            "sampling_frequency": context_dataset.sample_frequency,
        })

    trainer_type = import_name(config["trainer"]["name"])
    batch_fit = isinstance(trainer_type, type) and issubclass(trainer_type, BatchTrainer)
    model = build_component(config["model"], context)
    packaged_model = model if isinstance(model, PackagedModel) else None
    model = model.model if isinstance(model, PackagedModel) else model
    trainer_spec = copy.deepcopy(config["trainer"])
    if batch_fit:
        if "optimizer" in trainer_spec or "epochs" in trainer_spec or "lr_scheduler" in trainer_spec:
            raise ValueError("BatchTrainer has no optimizer, scheduler or epoch lifecycle.")
        if dry_run:
            trainer_spec.update(store_on_disk=False, feature_path=None)
    else:
        trainer_spec["optimizer"] = build_factory(trainer_spec["optimizer"], "model")
    if trainer_spec.get("lr_scheduler") is not None:
        trainer_spec["lr_scheduler"] = build_factory(trainer_spec["lr_scheduler"], "optimizer")
    if "loss_function" in trainer_spec:
        trainer_spec["loss_function"] = build_value(trainer_spec["loss_function"])
    if dry_run and not batch_fit:
        trainer_spec["epochs"] = 1
        trainer_spec["eval_every"] = 1
        trainer_spec["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
        trainer_spec["warmup_device"] = "cpu"
    trainer = build_component(trainer_spec, context)
    return model, packaged_model, trainer, context_dataset


def select_deployment_dataset(run_options: dict[str, Any], datasets: list) -> Any:
    """Take the configured deployment index out of run_options and return that dataset."""
    index = run_options.pop("deployment_dataset", None)
    if len(datasets) > 1 and index is None and run_options.get("export_package", True):
        raise ValueError("Multi-dataset runs must select run.deployment_dataset by training dataset index.")
    return datasets[index or 0]


def check_outputs_inside_window(contract: Mapping[str, Any], dataset: BaseDataset) -> None:
    for output in contract["tasks"].values() if contract["type"] == "multitask" else [contract]:
        start = pd.to_timedelta(output["offset"])
        stop = start + pd.to_timedelta(output["step"]) * output["sequence_len"]
        if start < -dataset.offset_left or stop > dataset.offset_right:
            raise ValueError(f"Outputs cover {start} to {stop} around the anchor, outside the signal window {-dataset.offset_left} to {dataset.offset_right}.")


def check_config(config: Mapping[str, Any]) -> None:
    """Build everything a training run needs except its data; raise on the first mistake."""
    unknown = sorted(set(config) - CONFIG_FIELDS)
    if unknown:
        raise ValueError(f"Unknown top-level keys {unknown}; expected some of {sorted(CONFIG_FIELDS)}.")
    contract = config.get("output_contract")
    entries = config["data"] if isinstance(config["data"], list) else [config["data"]]
    datasets = [build_dataset(entry, contract) for entry in entries]
    for entry in entries:
        filters = entry.get("patient_filter") or []
        for patient_filter in filters if isinstance(filters, list) else [filters]:
            build_callback(patient_filter)
    model, packaged_model, trainer, context_dataset = build_training(config)
    for dataset in datasets:
        if contract is not None and isinstance(dataset, BaseDataset):
            check_outputs_inside_window(contract, dataset)
    if packaged_model is None:
        validate_model_input(model, context_dataset)
    run_options = run_options_from_dict(config, dry_run=False, fold=None)
    deployment_dataset = select_deployment_dataset(run_options, datasets)
    require_export_contract(RunCfg(**run_options, output_contract=contract, deployment_dataset=deployment_dataset, model=model, trainer=trainer, train_datasets=[], val_datasets=[], test_datasets=[]))


def runcfg_from_dict(config: Mapping[str, Any], dry_run: bool = False, fold: str | None = None) -> RunCfg:
    """Build a new model, trainer, datasets, and ``RunCfg`` from configuration."""
    selected_fold = fold if fold is not None else config.get("fold")
    model, packaged_model, trainer, _ = build_training(config, dry_run)
    input_template = packaged_model.dataset if packaged_model is not None else None
    train_datasets, validation_datasets, test_datasets = initialize_datasets(config, dry_run=dry_run, fold=selected_fold, input_template=input_template)
    validate_model_input(model, combine_datasets(train_datasets))
    if packaged_model is not None:
        for dataset in train_datasets + validation_datasets + [dataset for _, dataset in test_datasets]:
            packaged_model.assert_compatible(dataset)
    run_options = run_options_from_dict(config, dry_run=dry_run, fold=selected_fold)
    run_options["output_contract"] = copy.deepcopy(config.get("output_contract"))
    run_options["deployment_dataset"] = select_deployment_dataset(run_options, train_datasets)

    return RunCfg(
        **run_options,
        model=model,
        trainer=trainer,
        train_datasets=train_datasets,
        val_datasets=validation_datasets,
        test_datasets=test_datasets,
    )


def runcfg_from_checkpoint(path: str | Path) -> RunCfg:
    """Restore trainer state and rebuild datasets from the run's serialized configuration."""
    checkpoint_path = Path(path)
    checkpoint = load_checkpoint(checkpoint_path)
    trainer, model = checkpoint["trainer"], checkpoint["model"]
    metadata = checkpoint["metadata"]
    if "config" not in metadata:
        raise ValueError("Resume requires run configuration in checkpoint metadata.")
    config = metadata["config"]
    missing = [key for key in ("data", "model", "trainer", "run") if key not in config]
    if missing:
        raise ValueError(f"The checkpoint configuration is missing: {', '.join(missing)}.")

    fold = config.get("fold")
    seed_everything(int(config.get("seed", 17)))
    train_datasets, validation_datasets, test_datasets = initialize_datasets(config, fold=fold, input_template=metadata.get("input_template"))
    run_options = run_options_from_dict(config, dry_run=False, fold=fold)
    run_options["output_contract"] = copy.deepcopy(config.get("output_contract"))
    run_options["deployment_dataset"] = select_deployment_dataset(run_options, train_datasets)
    if run_options.get("telemetry") is not None:
        telemetry_root = Path(run_options["telemetry"].get("output", Path(run_options.get("log_path", "sleepwalker")) / run_options["experiment_name"] / "telemetry"))
        telemetry_root.mkdir(parents=True, exist_ok=True)
        run_options["telemetry"]["output"] = tempfile.mkdtemp(prefix="resume-", dir=telemetry_root)
        run_options["meta_data"]["run"]["telemetry"] = copy.deepcopy(run_options["telemetry"])
    return RunCfg(
        **run_options,
        model=model,
        trainer=trainer,
        train_datasets=train_datasets,
        val_datasets=validation_datasets,
        test_datasets=test_datasets,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Start a new training run from YAML.")
    train_config = train_parser.add_mutually_exclusive_group(required=True)
    train_config.add_argument("config", nargs="?", help="Training YAML file.")
    train_config.add_argument("--config", dest="config_option", help="Training YAML supplied by an external runtime such as HAML.")
    train_parser.add_argument("--fold", help="Fold name in a cross-validation manifest.")

    resume_parser = commands.add_parser("resume", help="Resume the run embedded in a training checkpoint.")
    resume_parser.add_argument("checkpoint", help="Training checkpoint file.")

    dry_parser = commands.add_parser("dry", help="Run one epoch with small patient and sample budgets.")
    dry_config = dry_parser.add_mutually_exclusive_group(required=True)
    dry_config.add_argument("config", nargs="?", help="Training YAML file.")
    dry_config.add_argument("--config", dest="config_option", help="Training YAML supplied by an external runtime such as HAML.")
    dry_parser.add_argument("--fold", help="Fold name in a cross-validation manifest.")
    return parser


def main(argv: list[str] | None = None, *, run_id: str | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "resume":
        cfg = runcfg_from_checkpoint(args.checkpoint)
    else:
        cfg = runcfg_from_dict(read_yaml(args.config or args.config_option), dry_run=args.command == "dry", fold=args.fold)
    if run_id is not None:
        cfg.tags["run_id"] = run_id
        cfg.meta_data["run_id"] = run_id
    run(cfg)


if __name__ == "__main__":
    main()
