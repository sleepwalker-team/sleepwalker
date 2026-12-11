"""Timestamp-aligned native inputs for a composition of packaged experts."""

import copy
from typing import Any

import cloudpickle
import numpy as np
import pandas as pd
import torch

from sleepwalker.datasets.Basedataset import BaseDataset, EDFFile, WindowedDataset
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.utils import logger


def initialization_key(dataset: UnlabelledDataset) -> bytes:
    """Identify datasets that prepare identical source inputs and recording fits."""
    options = dataset.dataset_kwargs()
    for name in ("stride", "prepare_channels", "input_channels", "prepare_sample", "online_max_tries", "rejection_strategy", "n_views"):
        options.pop(name, None)
    return cloudpickle.dumps(options, protocol=5)


def sample_key(dataset: UnlabelledDataset) -> bytes:
    """Identify datasets that build identical input samples from one timestamp."""
    options = dataset.dataset_kwargs()
    for name in ("stride", "online_max_tries", "rejection_strategy", "n_views"):
        options.pop(name, None)
    return cloudpickle.dumps(options, protocol=5)


class PairedDataset(WindowedDataset):
    """Fetch the scheduled native input calls for every expert at one target anchor.

    The paired dataset plans timestamps but delegates all signal I/O and
    preprocessing to each component's ``BaseDataset.get_items`` method.
    Experts with an identical serialized sample contract share window requests
    and reuse the resulting prepared samples.
    """

    def __init__(self, datasets: dict[str, UnlabelledDataset], *, base: BaseDataset, input_offsets: dict[str, list[int]]) -> None:
        self.datasets = dict(datasets)
        self.sample_keys = {name: sample_key(dataset) for name, dataset in self.datasets.items()}
        self.base = base
        self.input_offsets = {name: [int(offset) for offset in offsets] for name, offsets in input_offsets.items()}
        starts = [offset - int(self.datasets[name].offset_left.value) for name, offsets in self.input_offsets.items() for offset in offsets]
        ends = [offset + int(self.datasets[name].offset_right.value) for name, offsets in self.input_offsets.items() for offset in offsets]
        self.input_start = pd.Timedelta(min(starts), unit="ns")
        self.input_end = pd.Timedelta(max(ends), unit="ns")
        self.window_size = self.input_end - self.input_start
        self.stride = base.stride
        self.sample_frequency = None
        self.label_classes = list(base.label_classes)
        self.classes = list(base.classes)
        self.online_max_tries = base.online_max_tries
        self.rejection_strategy = base.rejection_strategy
        self.n_views = 1
        self.edf_files = []
        self.lower_bounds = []
        self.upper_bounds = []
        self.component_files = {}
        self.initialized = False
        self.all_patients = []

    def dataset_kwargs(self) -> dict[str, Any]:
        return self.base.dataset_kwargs()  # pyright: ignore[reportAttributeAccessIssue]

    def get_input_channels(self) -> dict[str, list[str]]:
        return {name: dataset.get_input_channels() for name, dataset in self.datasets.items()}

    def input_spec(self) -> dict[str, tuple[int, int, int, int]]:
        channels = self.get_input_channels()
        return {name: (1, len(self.input_offsets[name]), dataset.get_timeseries_len(), len(channels[name])) for name, dataset in self.datasets.items()}

    def has_extra_target(self) -> bool:
        return self.base.has_extra_target()

    def set_rejection_strategy(self, strategy: str) -> None:
        self.base.set_rejection_strategy(strategy)
        self.rejection_strategy = self.base.rejection_strategy

    def clone(self) -> "PairedDataset":
        datasets = {name: dataset.clone() for name, dataset in self.datasets.items()}
        base = self.base.clone() if isinstance(self.base, UnlabelledDataset) else copy.deepcopy(self.base)
        return PairedDataset(datasets, base=base, input_offsets=self.input_offsets)

    def to_unlabelled(self) -> "PairedDataset":
        datasets = {name: dataset.clone() for name, dataset in self.datasets.items()}
        base = self.base.clone() if isinstance(self.base, UnlabelledDataset) else UnlabelledDataset.from_dataset(self.base)
        return PairedDataset(datasets, base=base, input_offsets=self.input_offsets)

    def initialize(self, patients: list[str], num_workers: int = 4, *, strict: bool = False) -> None:
        self.all_patients = list(patients)
        self.initialized = False
        start_method = "forkserver" if num_workers > 1 else None
        self.base.initialize(patients, num_workers=num_workers, strict=strict, multiprocessing_start_method=start_method)
        prepared_files = {}
        self.component_files = {}
        for name, dataset in self.datasets.items():
            key = initialization_key(dataset)
            if key not in prepared_files:
                dataset.initialize(patients, num_workers=num_workers, strict=strict, multiprocessing_start_method=start_method)
                prepared_files[key] = {str(file.path): file for file in dataset.edf_files}
            else:
                logger.info(f"Reusing prepared EDF channels for expert '{name}'.")
            self.component_files[name] = prepared_files[key]
        common_paths = {str(file.path) for file in self.base.edf_files}
        for files in self.component_files.values():
            common_paths &= set(files)
        base_files = [file for file in self.base.edf_files if str(file.path) in common_paths]
        if not base_files:
            raise ValueError("Paired datasets have no initialized recordings in common.")

        self.edf_files = []
        self.lower_bounds = []
        self.upper_bounds = []
        lower = 0
        for base_file in base_files:
            offsets = np.arange(base_file.length, dtype=np.int64) if base_file.start_offsets is None else np.asarray(base_file.start_offsets, dtype=np.int64)
            anchors = pd.DatetimeIndex(base_file.start_date + pd.to_timedelta(offsets * int(self.base.stride.value), unit="ns"))
            valid = np.ones(len(offsets), dtype=bool)
            for name, dataset in self.datasets.items():
                local = self.component_files[name][str(base_file.path)]
                if local.end_date is None:
                    local_offsets = np.arange(local.length, dtype=np.int64) if local.start_offsets is None else np.asarray(local.start_offsets, dtype=np.int64)
                    first = local.start_date + int(local_offsets.min()) * dataset.stride
                    last = local.start_date + int(local_offsets.max()) * dataset.stride
                for offset in self.input_offsets[name]:
                    starts = anchors + pd.Timedelta(offset, unit="ns")
                    if local.end_date is not None:
                        valid &= dataset.window_available(starts - dataset.offset_left, starts + dataset.offset_right, local.start_date, local.end_date)
                    else:
                        valid &= (starts >= first) & (starts <= last)
            if valid.any():
                copied = copy.copy(base_file)
                copied.start_offsets = offsets[valid]
                copied.length = int(valid.sum())
                self.edf_files.append(copied)
                self.lower_bounds.append(lower)
                lower += copied.length
                self.upper_bounds.append(lower)
        if not self.edf_files:
            raise ValueError("No reference windows can satisfy every expert input contract.")
        self.label_classes = list(self.base.label_classes)
        self.classes = list(self.base.classes)
        self.initialized = True

    def __len__(self) -> int:
        return self.upper_bounds[-1] if self.upper_bounds else 0

    def get_items(self, locations: list[tuple[EDFFile, pd.Timestamp]]) -> list[dict[str, Any] | None]:
        """Build aligned samples while sharing native reads within each patient."""
        requests = {}
        plans = []
        for base_file, start in locations:
            base_item = self.base.get_target_item(base_file, start)
            if base_item is None:
                plans.append(None)
                continue
            patient = str(base_file.path)
            expert_starts = {}
            for name, dataset in self.datasets.items():
                requested_starts = [pd.Timestamp(base_item["time"]) + pd.Timedelta(offset, unit="ns") for offset in self.input_offsets[name]]
                expert_starts[name] = requested_starts
                key = (patient, self.sample_keys[name])
                if key not in requests:
                    requests[key] = {"dataset": dataset, "file": self.component_files[name][patient], "starts": []}
                requests[key]["starts"].extend(requested_starts)
            plans.append((patient, base_item, expert_starts))

        loaded = {}
        for key, request in requests.items():
            requested_starts = list(dict.fromkeys(request["starts"]))
            local_items = request["dataset"].get_items(request["file"], requested_starts)
            loaded[key] = dict(zip(requested_starts, local_items))

        results = []
        for plan in plans:
            if plan is None:
                results.append(None)
                continue
            patient, base_item, expert_starts = plan
            inputs = {}
            rejected = False
            for name, requested_starts in expert_starts.items():
                local_items = [loaded[(patient, self.sample_keys[name])][requested] for requested in requested_starts]
                if any(local_item is None for local_item in local_items):
                    rejected = True
                    break
                for requested, local_item in zip(requested_starts, local_items):
                    if pd.Timestamp(local_item["time"]) != requested:
                        raise ValueError(f"Expert '{name}' returned {local_item['time']} for requested time {requested}.")
                inputs[name] = local_items[0]["data"].unsqueeze(0) if len(local_items) == 1 else torch.stack([item["data"] for item in local_items])
            if rejected:
                results.append(None)
                continue
            result = dict(base_item)
            result["data"] = inputs
            results.append(result)
        return results

    def get_item(self, file: EDFFile, time: pd.Timestamp) -> dict[str, Any] | None:
        """Build one aligned sample while leaving window loading to BaseDataset."""
        return self.get_items([(file, time)])[0]

    def __getitems__(self, indices: list[int]) -> list[dict[str, Any] | None]:
        """Fetch one evaluation batch, sharing requests by patient and sample contract."""
        indices = list(indices)
        if not self.initialized:
            raise ValueError("PairedDataset is not initialized.")
        if any(index < 0 or index >= len(self) for index in indices):
            raise IndexError("PairedDataset batch contains an out-of-range index.")
        if self.n_views != 1 or self.rejection_strategy != "none":
            return [self[index] for index in indices]
        return self.get_items([self.location_from_index(index) for index in indices])
