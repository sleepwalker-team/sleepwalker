#!/usr/bin/env python3
"""Build a deterministic EDF holdout or cross-validation manifest."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from sleepwalker.config import apply_patient_filter, import_name, read_yaml
from sleepwalker.datasets.Basedataset import BaseDataset


def find_edf_files(root: str | Path) -> list[str]:
    return sorted(str(path) for path in Path(root).resolve().rglob("*") if path.is_file() and path.suffix.lower() == ".edf")


def build_holdout(files: list[str], fractions: tuple[float, float, float], seed: str, dataset: type[BaseDataset] = BaseDataset) -> dict[str, Any]:
    train_fraction, validation_fraction, test_fraction = fractions
    if min(fractions) < 0 or abs(sum(fractions) - 1.0) > 1e-8:
        raise ValueError("Train, validation, and test fractions must be non-negative and sum to 1.")
    identities = {path: dataset.identify_patient(path) for path in files}
    subjects = sorted(set(identities.values()))
    random.Random(seed).shuffle(subjects)
    train_end = round(len(subjects) * train_fraction)
    validation_end = train_end + round(len(subjects) * validation_fraction)
    participants = {
        "train": set(subjects[:train_end]),
        "validation": set(subjects[train_end:validation_end]),
        "test": set(subjects[validation_end:]),
    }
    split = {role: sorted(path for path in files if identities[path] in selected) for role, selected in participants.items()}
    return {"seed": seed, "folds": {"holdout": split}}


def build_cross_validation(files: list[str], n_folds: int, seed: str, dataset: type[BaseDataset] = BaseDataset) -> dict[str, Any]:
    if n_folds < 3:
        raise ValueError("Cross-validation requires at least three folds so train, validation, and test are disjoint.")
    identities = {path: dataset.identify_patient(path) for path in files}
    subjects = sorted(set(identities.values()))
    random.Random(seed).shuffle(subjects)
    if len(subjects) < n_folds:
        raise ValueError(f"Cannot create {n_folds} folds from {len(subjects)} subjects.")
    buckets = [subjects[index::n_folds] for index in range(n_folds)]
    folds = {}
    for fold_index in range(n_folds):
        validation_index = (fold_index + 1) % n_folds
        train_subjects = [subject for index, bucket in enumerate(buckets) if index not in {fold_index, validation_index} for subject in bucket]
        participants = {"train": set(train_subjects), "validation": set(buckets[validation_index]), "test": set(buckets[fold_index])}
        folds[f"fold_{fold_index}"] = {role: sorted(path for path in files if identities[path] in selected) for role, selected in participants.items()}
    return {"seed": seed, "folds": folds}


def manifest_summary(manifest: dict[str, Any]) -> dict[str, dict[str, int]]:
    return {fold: {partition: len(files) for partition, files in split.items()} for fold, split in manifest["folds"].items()}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Split YAML containing dataset, input_dir, output_file and fractions or folds.")
    args = parser.parse_args(argv)
    config = read_yaml(args.config)
    if "folds" in config and "fractions" in config:
        raise ValueError("Specify either folds or fractions, not both.")
    dataset_type = import_name(config["dataset"])
    if not isinstance(dataset_type, type) or not issubclass(dataset_type, BaseDataset):
        raise TypeError("dataset must name a BaseDataset subclass.")
    files = find_edf_files(config["input_dir"])
    if config.get("patient_filter") is not None:
        files = apply_patient_filter(config["patient_filter"], files, dataset=None, num_workers=int(config.get("workers", 1)))
    if not files:
        raise ValueError(f"No recordings remain in {config['input_dir']}.")
    seed = config.get("seed", 17)
    if "folds" in config:
        manifest = build_cross_validation(files, int(config["folds"]), seed, dataset_type)
    else:
        manifest = build_holdout(files, tuple(config.get("fractions", (0.8, 0.1, 0.1))), seed, dataset_type)
    if "test_dir" in config:
        if "folds" in config or manifest["folds"]["holdout"]["test"]:
            raise ValueError("test_dir requires a holdout with a zero test fraction.")
        test_files = find_edf_files(config["test_dir"])
        if config.get("patient_filter") is not None:
            test_files = apply_patient_filter(config["patient_filter"], test_files, dataset=None, num_workers=int(config.get("workers", 1)))
        if not test_files:
            raise ValueError("test_dir produced no recordings.")
        if {dataset_type.identify_patient(path) for path in files}.intersection(dataset_type.identify_patient(path) for path in test_files):
            raise ValueError("test_dir overlaps participants in input_dir.")
        manifest["folds"]["holdout"]["test"] = test_files
    output = Path(config["output_file"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(json.dumps(manifest_summary(manifest), indent=2))


if __name__ == "__main__":
    main()
