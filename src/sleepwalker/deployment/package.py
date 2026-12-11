"""Reloadable model packages for a compatible Sleepwalker checkout."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn

from sleepwalker.datasets.Basedataset import BaseDataset, batch_collate
from sleepwalker.datasets.MultiDataset import MultiDataset
from sleepwalker.datasets.PairedDataset import PairedDataset
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.deployment.contract import (
    assert_single_dataset_compatible,
    validate_model_input,
    validate_output_contract,
)
from sleepwalker.deployment.predictions import format_prediction_batch
from sleepwalker.models.BaseModel import ClassifierModel, EmbeddingModel
from sleepwalker.models.BatchClassifierModel import BatchClassifierModel
from sleepwalker.trainer.utils.disk import CloudpickleAdapter, NumpyEncoder, json_ready
from sleepwalker.training.execution import RepeatedViewModel
from sleepwalker.training.loader import build_loader
from sleepwalker.utils import logger

FORMAT_VERSION = "sleepwalker-packaged-model-v4"


def class_name(value: Any) -> str:
    return f"{value.__class__.__module__}.{value.__class__.__qualname__}"


def sleepwalker_commit() -> str | None:
    """Return the commit of this Sleepwalker source, suffixed -dirty if modified.

    None when Sleepwalker is not running from its own Git checkout. The working
    directory is ignored: it usually belongs to another project.
    """
    source = Path(__file__).resolve()
    try:
        # An installed copy can sit inside another repository, which does not track it.
        subprocess.run(["git", "-C", str(source.parent), "ls-files", "--error-unmatch", source.name], check=True, capture_output=True)
        result = subprocess.run(["git", "-C", str(source.parent), "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PackagedModel:
    """A model together with executable inference contracts.

    ``dataset`` is an uninitialized inference template, not training data. It
    records how a raw EDF becomes model inputs: channel resolution, units,
    sampling, normalization, window geometry, and preparation callbacks.
    ``output_contract`` records how logits become named, timestamped
    predictions. Construction checks input preparation against ``model.input_spec()``
    and validates output metadata. Actual output shapes are checked at inference.

    Packages use trusted Python/PyTorch serialization because dataset
    callbacks and normalizers are executable objects. Do not load a package
    from an untrusted source.
    """

    def __init__(self, name: str, model: nn.Module, dataset: UnlabelledDataset | PairedDataset, output_contract: dict[str, Any] | None = None, task: str | None = None, config: dict[str, Any] | None = None, sleepwalker_commit: str | None = None) -> None:
        self.name = name
        self.model = model
        self.dataset = dataset
        self.output_contract = deepcopy(output_contract)
        self.task = task
        self.config = deepcopy(config) if config is not None else {}
        self.sleepwalker_commit = sleepwalker_commit
        self.validate()

    def validate(self) -> None:
        """Check executable inputs and output metadata explicitly at package boundaries."""
        if not isinstance(self.model, torch.nn.Module) or not isinstance(self.model, (EmbeddingModel, ClassifierModel)):
            raise TypeError("Packaged models must implement EmbeddingModel, ClassifierModel, or both.")
        if self.output_contract is not None and not isinstance(self.model, ClassifierModel):
            raise TypeError("output_contract requires a ClassifierModel.")
        if isinstance(self.model, ClassifierModel) and self.output_contract is None:
            raise ValueError("A packaged ClassifierModel requires output_contract.")
        if self.output_contract is not None:
            validate_output_contract(self.output_contract)
            contract = self.output_contract
            if contract["type"] == "single-head-multiclass":
                if self.task is None:
                    raise ValueError("A single-head classifier package requires task.")
                if list(getattr(self.model, "classes", contract["classes"])) != list(contract["classes"]):
                    raise ValueError("Model classes must match the output contract in order.")
            elif (outputs := getattr(self.model, "outputs", None)) is not None:
                expected = {name: (list(spec["classes"]), spec["sequence_len"]) for name, spec in contract["tasks"].items()}
                actual = {name: (list(spec["classes"]), spec["sequence_len"]) for name, spec in outputs.items()}
                if actual != expected:
                    raise ValueError("Model task outputs do not match packaged classes and sequence lengths.")

        if isinstance(self.model, BatchClassifierModel):
            self.model.validate_fitted()
        validate_model_input(self.model, self.dataset)

    @property
    def capabilities(self) -> list[str]:
        capabilities = []
        if isinstance(self.model, EmbeddingModel):
            capabilities.append("embeddings")
        if isinstance(self.model, ClassifierModel):
            capabilities.append("classification")
        return capabilities

    def assert_compatible(self, dataset: BaseDataset | PairedDataset) -> None:
        """Raise when ``dataset`` cannot supply this model package.

        Logical channel order, sampling frequency, resampling, input duration,
        and stride are checked. Paired datasets are checked node by node.
        Caller-supplied processors can include arbitrary functions; this method
        does not infer their output units or compare their behavior.
        """
        if isinstance(self.dataset, PairedDataset):
            if not isinstance(dataset, PairedDataset) or set(dataset.datasets) != set(self.dataset.datasets):
                raise ValueError(f"Expected paired dataset inputs {sorted(self.dataset.datasets)}.")
            if self.dataset.input_offsets != dataset.input_offsets:
                raise ValueError("Paired datasets must use the same native input offsets.")
            if self.dataset.stride != dataset.stride:
                raise ValueError("Paired datasets must use the same stride.")
            for name in self.dataset.datasets:
                assert_single_dataset_compatible(self.dataset.datasets[name], dataset.datasets[name])
            return
        assert_single_dataset_compatible(self.dataset, dataset)

    def predict_dataset(self, dataset: BaseDataset | PairedDataset, *, batch_size: int = 64, num_workers: int = 0, n_repeat: int = 1, device: str | torch.device = "cpu", seed: int = 0, rejection_strategy: str = "none", progress: bool = True, progress_label: str | None = None, pin_memory: bool = False) -> pd.DataFrame:
        """Run this classifier on an initialized compatible dataset.

        The dataset must already contain its patient cohort. Predictions are
        returned as a long dataframe with patient, task, timestamp, winning
        class, per-class probabilities, and validity metadata. ``n_repeat``
        requests repeated views of each window for stochastic preprocessing.
        Use ``predict_patient`` when starting from one raw EDF.
        """
        return self.predict_with_window_counts(dataset, batch_size=batch_size, num_workers=num_workers, n_repeat=n_repeat, device=device, seed=seed, rejection_strategy=rejection_strategy, progress=progress, progress_label=progress_label, pin_memory=pin_memory)[0]

    def predict_with_window_counts(self, dataset: BaseDataset | PairedDataset, *, batch_size: int = 64, num_workers: int = 0, n_repeat: int = 1, device: str | torch.device = "cpu", seed: int = 0, rejection_strategy: str = "none", progress: bool = True, progress_label: str | None = None, pin_memory: bool = False) -> tuple[pd.DataFrame, dict[str, int]]:
        """Like ``predict_dataset``, and also count the windows delivered per patient."""
        if self.output_contract is None:
            raise TypeError(f"Package '{self.name}' has no classification contract.")
        self.assert_compatible(dataset)
        if not hasattr(dataset, "set_rejection_strategy"):
            raise TypeError(f"{dataset.__class__.__name__} does not support rejection strategies.")
        dataset.set_rejection_strategy(rejection_strategy)
        loader = build_loader(dataset, batch_size=batch_size, num_workers=num_workers, n_samples=None, collate_fn=batch_collate, sampling="sequential", seed=seed, rejection_strategy=None, n_views=n_repeat, pin_memory=pin_memory, persistent_workers=False)
        execution_model = (RepeatedViewModel(self.model) if n_repeat > 1 else self.model).to(device)
        execution_model.eval()
        contract = self.output_contract
        if contract["type"] == "single-head-multiclass":
            contract = {**contract, "task": self.task}
        annotation_labels = list(dataset.label_classes) if hasattr(dataset, "label_classes") else None
        label = progress_label or self.name
        frames = []
        rejected_batches = 0
        received_windows = Counter()
        if progress:
            logger.progress_start(total=len(dataset), desc=label, leave=True)
        try:
            with torch.inference_mode():
                for batch in loader:
                    if batch is None:
                        rejected_batches += 1
                        patient_name = "no valid windows"
                    else:
                        received_windows.update(str(patient) for patient in batch["patient"])
                        data = {key: value.to(device, non_blocking=True) for key, value in batch["data"].items()} if isinstance(batch["data"], dict) else batch["data"].to(device, non_blocking=True)
                        outputs = execution_model(data)
                        frame = format_prediction_batch(contract, batch, outputs, annotation_labels=annotation_labels)
                        frames.append(frame)
                        patient_name = Path(str(batch["patient"][-1])).name
                    if progress:
                        logger.progress_status(f"{sum(received_windows.values()):,}/{len(dataset):,} windows | {patient_name} | {rejected_batches} failed batches")
                        logger.progress_advance(batch_size)
        finally:
            if progress:
                logger.progress_close()
        predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return predictions, dict(received_windows)

    def predict_patient(self, edf_path: str | os.PathLike, *, batch_size: int = 64, num_workers_dataset: int = 0, num_workers_loader: int = 0, n_repeat: int = 1, device: str | torch.device = "cpu", seed: int = 0, rejection_strategy: str = "none", progress: bool = True) -> pd.DataFrame:
        """Apply the stored input contract to one EDF and return predictions.

        A fresh clone of the packaged dataset is initialized with
        ``strict=True`` for every call. Patient state therefore cannot leak
        between recordings, and missing channels, invalid units, failed
        callbacks, or an empty recording fail before model execution. The
        returned timestamps and class columns follow the stored
        classification contract.
        """
        dataset = self.dataset.clone()
        self.assert_compatible(dataset)
        if not hasattr(dataset, "set_rejection_strategy"):
            raise TypeError(f"{dataset.__class__.__name__} does not support rejection strategies.")
        dataset.set_rejection_strategy(rejection_strategy)
        dataset.initialize([str(edf_path)], num_workers=num_workers_dataset, strict=True)
        if dataset.get_n_patients() != 1:
            raise ValueError(f"Could not prepare EDF file {edf_path}.")
        return self.predict_dataset(dataset, batch_size=batch_size, num_workers=num_workers_loader, n_repeat=n_repeat, device=device, seed=seed, rejection_strategy=rejection_strategy, progress=progress, progress_label=Path(edf_path).name)

    def save(self, path: str | os.PathLike) -> Path:
        """Write ``manifest.json`` and a checksummed ``model.pt`` payload."""
        self.validate()
        root = Path(path)
        if root.exists() and not root.is_dir():
            raise ValueError(f"Package path must be a directory, got {root}.")
        root.mkdir(parents=True, exist_ok=True)
        payload_path = root / "model.pt"
        torch.save(self, payload_path, pickle_module=CloudpickleAdapter)
        manifest = {
            "format_version": FORMAT_VERSION,
            "name": self.name,
            "task": self.task,
            "payload": payload_path.name,
            "sha256": sha256(payload_path),
            "model_class": class_name(self.model),
            "dataset_class": class_name(self.dataset),
            "capabilities": self.capabilities,
            "input_channels": self.dataset.get_input_channels(),
            "output_contract": self.output_contract,
            "config": self.config,
            "sleepwalker_commit": self.sleepwalker_commit,
        }
        with (root / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True, cls=NumpyEncoder)
            handle.write("\n")
        return root

    @classmethod
    def load(cls, path: str | os.PathLike, *, map_location: str | torch.device = "cpu") -> PackagedModel:
        """Verify and load a trusted package directory on ``map_location``."""
        root = Path(path)
        with (root / "manifest.json").open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported package format {manifest.get('format_version')!r}.")
        payload_path = root / manifest["payload"]
        actual_hash = sha256(payload_path)
        if actual_hash != manifest["sha256"]:
            raise ValueError(f"Package payload hash mismatch: expected {manifest['sha256']}, got {actual_hash}.")
        package = torch.load(payload_path, map_location=map_location, pickle_module=CloudpickleAdapter, weights_only=False)
        if not isinstance(package, cls):
            raise TypeError(f"Expected a PackagedModel payload, got {type(package).__name__}.")
        package.validate()
        package.model = package.model.to(map_location)
        return package


def save_packaged_model(path: str | os.PathLike, *, name: str, model: torch.nn.Module, dataset: BaseDataset | PairedDataset, output_contract: dict[str, Any] | None = None, task: str | None = None, config: dict[str, Any] | None = None) -> PackagedModel:
    """Create and save an inference package from a selected trained model.

    Label construction is removed from the dataset while EDF preprocessing is
    retained. Callers must select one representative deployment dataset explicitly.
    """
    if isinstance(dataset, MultiDataset):
        raise ValueError("Select an explicit representative deployment dataset before exporting a MultiDataset run.")
    deployment_source = dataset
    if isinstance(deployment_source, PairedDataset):
        deployment_dataset = deployment_source.to_unlabelled()
    else:
        deployment_dataset = deployment_source if isinstance(deployment_source, UnlabelledDataset) else UnlabelledDataset.from_dataset(deployment_source)
    package = PackagedModel(
        name=name,
        task=task,
        model=model,
        dataset=deployment_dataset,
        output_contract=json_ready(output_contract) if output_contract is not None else None,
        config=json_ready(config or {}),
        sleepwalker_commit=sleepwalker_commit(),
    )
    package.save(path)
    return package


def load_embedding_model(package: Path | str, map_location: str = "cpu") -> nn.Module:
    """Load an encoder with its saved preprocessing and trainability state.

    The returned module owns its weights; inference does not reopen the source
    package. The new run declares its own dataset and target preparation.
    """
    loaded = PackagedModel.load(package, map_location=map_location)
    if not isinstance(loaded.model, EmbeddingModel):
        raise TypeError(f"Package {loaded.name!r} does not expose embeddings.")
    return loaded.model
