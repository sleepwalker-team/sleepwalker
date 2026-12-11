"""Dataset discovery, splitting, XML parsing, and cache-export helpers.

This module contains a mix of reusable utilities used across dataset adapters,
trainers, tests, and training scripts. The more stable pieces, based on current
call sites and tests, are EDF discovery, dataset splitting, repeat sampling,
and numpy-cache export helpers.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import xmltodict as xtd
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from sleepwalker.core.signal import read_edf_meta
from sleepwalker.datasets.Basedataset import BaseDataset, ChannelConfig, batch_collate
from sleepwalker.datasets.events import validate_event_labels
from sleepwalker.utils import logger


def summarize_dataset(
    dataset_clazz: Callable[..., BaseDataset],
    edf_files: list[str],
    batch_size: int = 128,
    estimate_class_frequencies: bool = False,
) -> dict[str, Any]:
    """Summarize a dataset: durations, signal inventory, and optionally class frequencies.

    Parameters
    ----------
    dataset_clazz : type
        Dataset class implementing `get_event_df()` and optionally `get_extra_event_df()`.
    edf_files : list[str]
        List of EDF file paths.
    batch_size : int, default=128
        Batch size for iteration when estimating class frequencies.
    estimate_class_frequencies : bool, default=False
        Whether to iterate over the dataset and compute event class distributions.

    Returns
    -------
    dict
        {
            "meta": DataFrame with file-level info,
            "summary": {
                "duration_stats": {...},
                "duration_histogram": {...},
                "signal_coverage": DataFrame,
                "signal_summary": DataFrame,
                "dataset_classes": list[str] | None,
                "class_distribution": dict[str, int] | None,
                "extra_class_distribution": dict[str, int] | None,
            }
        }
    """
    meta_data = []
    signal_counter = Counter()
    signal_sample_rates: dict[str, set[float]] = {}
    first_channel_name = None
    files_read = 0

    logger.info(f"Found a total of {len(edf_files)} EDF files")

    for e in edf_files:
        try:
            meta = read_edf_meta(e)
            meta_data.append({
                "file": e,
                "start": meta["start"],
                "end": meta["end"],
                "duration[s]": meta["duration_s"],
            })
            for signal in meta["signals"]:
                if first_channel_name is None:
                    first_channel_name = signal
                signal_counter[signal] += 1
                signal_sample_rates.setdefault(signal, set()).add(float(meta["fs"][signal]))
            files_read += 1
        except Exception as ex:  # noqa: BLE001
            logger.warning(f"Skipping {e}: {ex}")
            continue

    logger.info(f"Successfully read {files_read} files")
    df_meta = pd.DataFrame(meta_data)

    # --- (1) Duration statistics & histogram ---
    duration_s = df_meta["duration[s]"].dropna()

    def format_hms(seconds: float) -> str:
        return str(pd.to_timedelta(seconds, unit="s"))

    if len(duration_s) > 0:
        duration_stats = {
            "min": format_hms(duration_s.min()),
            "max": format_hms(duration_s.max()),
            "mean": format_hms(duration_s.mean()),
            "median": format_hms(duration_s.median()),
            "q25": format_hms(duration_s.quantile(0.25)),
            "q75": format_hms(duration_s.quantile(0.75)),
        }
        bins = np.linspace(duration_s.min(), duration_s.max(), num=11)
        hist, edges = np.histogram(duration_s, bins=bins)
        duration_hist = {
            f"[{format_hms(edges[i])} - {format_hms(edges[i+1])})": int(hist[i])
            for i in range(len(hist))
        }
    else:
        duration_stats, duration_hist = {}, {}

    # --- (2) Channel coverage ---
    if files_read > 0:
        dff = pd.DataFrame([signal_counter]).transpose()
        dff.columns = ["count"]
        dff["coverage[%]"] = dff["count"] / files_read * 100.0
        signal_coverage = dff.sort_values("coverage[%]", ascending=False)

        signal_summary = signal_coverage.copy()
        signal_summary["sample_rate"] = [  # pyright: ignore[reportArgumentType, reportCallIssue]
            sample_rates[0] if len(sample_rates) == 1 else sample_rates
            for sample_rates in (
                sorted(signal_sample_rates[signal]) for signal in signal_summary.index
            )
        ]
    else:
        signal_coverage = pd.DataFrame(columns=["count", "coverage[%]"])
        signal_summary = pd.DataFrame(columns=["count", "coverage[%]", "sample_rate"])

    if first_channel_name is None:
        raise ValueError("Could not determine a channel name from the provided EDF files.")

    # --- (3) Dataset setup ---
    reader = dataset_clazz(
        channels=[
            ChannelConfig(
                logical_name=first_channel_name,
                physical_names=[first_channel_name],
            )
        ],
        sample_frequency=100,
        load_annotations=False,
    )
    dataset = dataset_clazz(channels=reader.channels, sample_frequency=100, annotation_labels=reader.supported_events())
    dataset.initialize(edf_files, 8)

    # always include known class list
    dataset_classes = list(dataset.label_classes)

    # if class frequency estimation is disabled, stop here
    if not estimate_class_frequencies:
        return {
            "duration_stats": duration_stats,
            "duration_histogram": duration_hist,
            "signal_coverage": signal_coverage,
            "signal_summary": signal_summary,
            "dataset_classes": dataset_classes,
            "class_distribution": None,
            "extra_class_distribution": None,
        }

    # --- (4) Iterate and compute class frequencies ---
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda x: batch_collate(
            x, ignore_list=["time", "patient", "target", "target_extra"]
        ),
        num_workers=8
    )

    label_counter = Counter()
    extra_label_counter = Counter()

    logger.progress_start(len(loader)*batch_size, desc="Estimating class frequencies", leave=True)
    for batch in loader:
        if batch is None:
            continue
        try:
            edf_path = batch["patient"][0]
            start_dt = pd.Timestamp(batch["time"][0])
            df = dataset.get_event_df(edf_path, start_dt)
            label_counter.update(df["Label"].astype(str).str.lower())

            if dataset.has_extra_target():
                extra_df = dataset.get_extra_event_df(edf_path, start_dt)
                extra_label_counter.update(extra_df["Label"].astype(str).str.lower())
            logger.progress_advance(batch_size)

        except Exception as ex:  # noqa: BLE001
            logger.warning(f"Failed to process {edf_path}: {ex}")
            continue

    logger.info("Finished summarizing dataset")

    return {
        "duration_stats": duration_stats,
        "duration_histogram": duration_hist,
        "signal_coverage": signal_coverage,
        "signal_summary": signal_summary,
        "dataset_classes": dataset_classes,
        "class_distribution": dict(label_counter),
        "extra_class_distribution": (
            dict(extra_label_counter) if extra_label_counter else None
        ),
    }


NSRR_EVENT_LABELS = {
    "wake": "wake", "stage 1 sleep": "n1", "stage 2 sleep": "n2", "stage 3 sleep": "n3", "stage 4 sleep": "n3", "rem sleep": "rem",
    "unscored": "unscored", "movement": "movement",
    "arousal": "arousal", "asda arousal": "arousal", "arousal resulting from respiratory effort": "arousal",
    "arousal resulting from chin emg": "arousal", "external arousal": "arousal", "spontaneous arousal": "arousal",
    "central apnea": "central_apnea", "obstructive apnea": "obstructive_apnea", "mixed apnea": "mixed_apnea", "apnea": "apnea",
    "hypopnea": "hypopnea", "spo2 desaturation": "desaturation", "periodic breathing": "periodic_breathing",
    "respiratory artifact": "respiratory_artifact", "spo2 artifact": "spo2_artifact", "limb movement": "limb_movement",
}


def read_profusion(xml_path: Path | str) -> pd.DataFrame:
    """Decode Profusion source labels and reported percentage-point drops."""
    with open(xml_path) as handle:
        doc = xtd.parse(handle.read())["CMPStudyConfig"]
    scored = (doc.get("ScoredEvents") or {}).get("ScoredEvent", []) or []
    scored = scored if isinstance(scored, list) else [scored]
    events = pd.DataFrame(scored, columns=list(dict.fromkeys(["Name", "Start", "Duration", *[key for row in scored for key in row]])))
    events["SourceLabel"] = events["Name"].astype("string")
    source = events["SourceLabel"].str.strip().str.lower()
    # Profusion arousal variants explicitly identify their common event type.
    source = source.mask(source.str.match(r"^arousal(?:\s|$)", na=False), "arousal")
    events["Label"] = source.map(NSRR_EVENT_LABELS).fillna("other")
    if "Desaturation" in events:
        events["desaturation_drop_pp"] = pd.to_numeric(events["Desaturation"], errors="raise").astype("Float64").where(events["Label"] == "desaturation")
    stages = (doc.get("SleepStages") or {}).get("SleepStage", []) or []
    stages = stages if isinstance(stages, list) else [stages]
    stage_df = pd.DataFrame({"SourceLabel": stages, "Start": np.arange(len(stages)) * 30, "Duration": 30})
    stage_df["Label"] = stage_df["SourceLabel"].astype(str).map({"0": "wake", "1": "n1", "2": "n2", "3": "n3", "4": "n3", "5": "rem", "6": "movement", "9": "unscored"}).fillna("other")
    return pd.concat([events, stage_df], ignore_index=True)


def read_nsrr(xml_path: Path | str) -> pd.DataFrame:
    """Decode NSRR concepts and baseline-minus-nadir desaturation drops.

    Field definitions: https://github.com/nsrr/edf-editor-translator/wiki/Tutorial-2-EDF-Annotation-Translator
    Absent measurements omit the standardized field. Missing measurements in
    an available field remain nullable; no event rows are dropped for them.
    """
    with open(xml_path) as handle:
        doc = xtd.parse(handle.read())
    scored = (doc["PSGAnnotation"].get("ScoredEvents") or {}).get("ScoredEvent", []) or []
    scored = scored if isinstance(scored, list) else [scored]
    events = pd.DataFrame(scored, columns=list(dict.fromkeys(["EventConcept", "Start", "Duration", *[key for row in scored for key in row]])))
    events["SourceLabel"] = events["EventConcept"].astype("string")
    source = events["SourceLabel"].str.split("|", n=1).str[0].str.strip().str.lower()
    events["Label"] = source.map(NSRR_EVENT_LABELS).fillna("other")
    if {"SpO2Baseline", "SpO2Nadir"} <= set(events):
        baseline = pd.to_numeric(events["SpO2Baseline"], errors="raise").astype("Float64")
        nadir = pd.to_numeric(events["SpO2Nadir"], errors="raise").astype("Float64")
        events["desaturation_drop_pp"] = (baseline - nadir).where(events["Label"] == "desaturation")
    return events


def get_edf_files_in_repo(root: str|os.PathLike, recursive: bool = True, ending: str = ".edf") -> list[str]:
    """List EDF files in a folder (optionally including subfolders).

    - root: base directory containing EDF files
    - recursive: if True, traverse subdirectories
    - ending: Ending of the file. Typically .edf, but legacy use .rec
    Returns a list of absolute filepaths ending with ".edf" (or .ending).
    """
    edfs: list[str] = []
    if recursive:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.endswith(f"{ending}"):
                    edfs.append(os.path.join(dirpath, f))
    else:
        for f in os.listdir(root):
            if f.endswith(f"{ending}"):
                edfs.append(os.path.join(root, f))

    if len(edfs) == 0:
        logger.warning(f"No EDF files found in {root}. Is this expected?")

    return edfs

def matches_any(path: str, patterns: Sequence[str] | None) -> bool:
    if patterns is None:
        return True
    if len(patterns) == 0:
        return False
    return any(p in path for p in patterns)

def fixed_split(
    all_patients: Sequence[str],
    train_patterns: Sequence[str] | None = None,
    test_patterns: Sequence[str] | None = None,
    exclude_patterns: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split patients by substring matching against path patterns."""
    train = [p for p in all_patients if matches_any(p, train_patterns) and not matches_any(p, exclude_patterns)]
    test = [p for p in all_patients if matches_any(p, test_patterns) and not matches_any(p, exclude_patterns)]
    return train, test

def random_split(
    paths: Sequence[str],
    test_frac: float = 0.3,
    seed: int | None = None,
    *,
    dataset: type[BaseDataset] = BaseDataset,
) -> tuple[list[str], list[str]]:
    """Split recording paths while keeping each participant in one partition.

    Fractions count participants. Identification is internal to splitting;
    both returned lists contain the original recording paths.
    """
    if not 0 <= test_frac <= 1:
        raise ValueError("test_frac must be between zero and one.")
    if len(paths) != len(set(paths)):
        raise ValueError("Expected unique recording paths.")
    identities = {path: dataset.identify_patient(path) for path in paths}
    participants = sorted(set(identities.values()))
    np.random.default_rng(seed).shuffle(participants)
    n_test = int(round(test_frac * len(participants)))
    test_participants = set(participants[:n_test])
    train = [path for path in paths if identities[path] not in test_participants]
    test = [path for path in paths if identities[path] in test_participants]
    return train, test


def kfold_split(paths: list[str], n_splits: int = 5, *, dataset: type[BaseDataset] = BaseDataset) -> list[tuple[list[str], list[str]]]:
    """Return recording-path folds, keeping each participant's recordings together."""
    identities = {path: dataset.identify_patient(path) for path in paths}
    participants = sorted(set(identities.values()))
    folds = []
    for _, test_idx in KFold(n_splits).split(participants):
        test_participants = {participants[index] for index in test_idx}
        train = [path for path in paths if identities[path] not in test_participants]
        test = [path for path in paths if identities[path] in test_participants]
        folds.append((train, test))
    return folds

# def publish_split(all_patients: Sequence[str], include_patterns: Optional[Sequence[str]] = None) -> Tuple[List[List[str]], List[List[str]]]:
#     pats = [p for p in all_patients if matches_any(p, include_patterns)]
#     return [pats], [[]]

def estimate_class_cnts(loader: DataLoader, classes: Sequence[str] | None = None) -> dict[str, float]:
    """Estimate multiclass target counts from a dataloader.

    Args:
        loader: Dataloader yielding batches with one-hot ``target`` tensors.
        classes: Explicit target/output class order. Defaults to the dataset's
            configured output classes; never use its annotation vocabulary.

    Returns:
        A mapping from class name to observed count over one realized pass.
    """
    dataset: Any = loader.dataset
    classes = validate_event_labels(dataset.get_classes() if classes is None else classes, context="target/output classes for count estimation")
    total_batches = len(loader)
    batch_size = loader.batch_size or 1
    class_cnts = torch.zeros(len(classes))
    logger.progress_start(total_batches * batch_size, desc="Estimating class counts", leave=True)
    for batch in loader:
        if batch is None:
            continue
        y = batch["target"]
        if y.shape[-1] != len(classes):
            raise ValueError(f"Target width {y.shape[-1]} does not match the {len(classes)} declared output classes.")
        if "target_mask" in batch:
            mask = batch["target_mask"].to(dtype=torch.bool)
            if tuple(mask.shape) != tuple(y.shape[:-1]):
                raise ValueError(f"Expected target_mask shaped {tuple(y.shape[:-1])}, got {tuple(mask.shape)}.")
            observed = y[mask]
        else:
            observed = y.reshape(-1, y.shape[-1])
        class_cnts += observed.sum(dim=0).cpu()
        logger.progress_advance(len(y))
    logger.progress_close()

    return {
        cname:c.item() for cname,c in zip(classes, class_cnts)
    }

def dataloader_to_numpy(loader: DataLoader) -> tuple[Any, Any, Any, list[Any], list[Any]]:
    X = []
    Y = []
    Y_extra = []
    timestamps = []
    patients = []

    total_batches = len(loader)
    batch_size = loader.batch_size or 1
    logger.progress_start(total_batches * batch_size, desc="Converting dataloader to numpy", leave=True)
    for batch in loader:
        if batch is None:
            continue
        X.append(batch["data"].cpu().numpy())
        if batch["data"].shape[0] < batch_size:
            logger.warning("Incomplete batch found")

        if "target" in batch: Y.append(batch["target"].cpu().numpy())
        if "target_extra" in batch: Y_extra.append(batch["target_extra"].cpu().numpy())
        timestamps.extend(batch["time"])
        patients.extend(batch["patient"])
        logger.progress_advance(batch["data"].shape[0])
    logger.progress_close()

    X = np.vstack(X)
    if Y: Y = np.vstack(Y)
    if Y_extra: Y_extra = np.vstack(Y_extra)

    return X, Y, Y_extra, timestamps, patients


def value_to_numpy(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, (pd.DataFrame, pd.Series, pd.Index)):
        return value.to_numpy()
    if isinstance(value, pd.Timestamp):
        return np.int64(value.value)
    return np.asarray(value)

def stack_numpy_values(values: Sequence[Any], key: str) -> np.ndarray:
    arrays = [value_to_numpy(v) for v in values]
    first = arrays[0]
    if np.asarray(first).ndim == 0:
        return np.asarray([np.asarray(v).item() if np.asarray(v).ndim == 0 else v for v in arrays])
    try:
        return np.stack(arrays)
    except ValueError as exc:
        raise ValueError(f"Cannot stack exported values for key '{key}'. Ensure the field has a stable shape across items.") from exc


def export_batch_collate(batch: Sequence[Mapping[str, Any] | None], extra_keys: Sequence[str] | None = None) -> dict[str, Any] | None:
    """Collate a batch for cache export without losing selected metadata.

    Args:
        batch: Sequence of dataset items.
        extra_keys: Optional metadata keys that must stay as lists rather than
            being stacked.

    Returns:
        A collated batch suitable for ``export_dataloader_to_numpy_dir``.
    """
    items = [item for item in batch if item is not None]
    keep_stacked = {"data", "target", "target_extra"}
    keep_ignored = {"time", "patient", *(extra_keys or [])}
    ignore_list = list(keep_ignored)

    if items:
        for key in items[0].keys():
            if key not in keep_stacked and key not in keep_ignored:
                ignore_list.append(key)

    return batch_collate(items, ignore_list=ignore_list)


def save_array_chunks(out_path: Path, stem: str, array: np.ndarray, n_samples_per_file: int | None) -> None:
    if n_samples_per_file is None or int(array.shape[0]) <= int(n_samples_per_file):
        np.save(out_path / f"{stem}.npy", array, allow_pickle=False)
        return

    n_samples_per_file = int(n_samples_per_file)
    if n_samples_per_file <= 0:
        raise ValueError("n_samples_per_file must be positive when provided.")

    for chunk_idx, start in enumerate(range(0, int(array.shape[0]), n_samples_per_file)):
        stop = min(start + n_samples_per_file, int(array.shape[0]))
        np.save(out_path / f"{stem}.{chunk_idx:06d}.npy", array[start:stop], allow_pickle=False)


def export_dataloader_to_numpy_dir(
    loader: DataLoader,
    out_dir: str | os.PathLike,
    *,
    extra_keys: Sequence[str] | None = None,
    n_samples_per_file: int | None = None,
) -> Path:
    """Export one realized dataloader pass into a numpy cache directory.

    Args:
        loader: Dataloader producing already-collated dataset items.
        out_dir: Output directory for the cache.
        extra_keys: Optional per-item keys to export in addition to the
            standard fields.
        n_samples_per_file: Optional chunk size used to split arrays across
            multiple ``.npy`` files.

    Returns:
        The output directory path.

    Raises:
        ValueError: If required keys are missing, the dataset is not
            initialized, or exported extra keys are ragged or unsupported.

    Notes:
        The export intentionally captures exactly one realized loader pass,
        including any dataset-side randomization. Tests in
        ``tests/test_datasets.py`` confirm round-tripping, memmap loading, and
        chunked exports.
    """
    dataset: Any = loader.dataset
    if hasattr(dataset, 'initialized') and not dataset.initialized:
        raise ValueError(f"{dataset.__class__.__name__} is not initialized. Call initialize(...) before exporting.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    X = []
    Y = []
    Y_extra = []
    timestamps = []
    patients = []
    extras = {key: [] for key in (extra_keys or [])}

    expected = len(loader) * (loader.batch_size or 1)
    logger.progress_start(expected, desc='Exporting dataset to numpy cache', leave=True)
    for batch in loader:
        if batch is None:
            continue
        if 'data' not in batch or 'patient' not in batch or 'time' not in batch:
            raise ValueError('Export requires item keys: data, patient, time')

        X.append(batch['data'].cpu().numpy().astype(np.float32, copy=False))
        if 'target' in batch:
            Y.append(batch['target'].cpu().numpy())
        if 'target_extra' in batch:
            Y_extra.append(batch['target_extra'].cpu().numpy())

        timestamps.append(np.asarray([np.int64(pd.Timestamp(t).value) for t in batch['time']], dtype=np.int64))
        patients.append(np.asarray([str(patient) for patient in batch['patient']]))

        batch_size_actual = len(batch['patient'])
        for key in extras:
            if key not in batch:
                raise ValueError(f"Requested extra key '{key}' missing from exported batch.")
            if len(batch[key]) != batch_size_actual:
                raise ValueError(f"Requested extra key '{key}' has inconsistent batch length during export.")
            extras[key].append(stack_numpy_values(batch[key], key))

        logger.progress_advance(batch_size_actual)
    logger.progress_close()

    if len(X) == 0:
        raise ValueError('Export produced no valid items.')

    logger.info(f"Writing files to {out_path}")
    data_arr = np.concatenate(X, axis=0)
    save_array_chunks(out_path, 'data', data_arr, n_samples_per_file)

    if Y:
        save_array_chunks(out_path, 'target', np.concatenate(Y, axis=0), n_samples_per_file)
    if Y_extra:
        save_array_chunks(out_path, 'target_extra', np.concatenate(Y_extra, axis=0), n_samples_per_file)

    save_array_chunks(out_path, 'time', np.concatenate(timestamps, axis=0), n_samples_per_file)
    save_array_chunks(out_path, 'patient', np.concatenate(patients, axis=0), n_samples_per_file)

    for key, values in extras.items():
        save_array_chunks(out_path, f'extra__{key}', np.concatenate(values, axis=0), n_samples_per_file)

    input_channels = dataset.get_input_channels() if hasattr(dataset, 'get_input_channels') else [str(i) for i in range(data_arr.shape[-1])]
    classes = dataset.get_classes() if hasattr(dataset, 'get_classes') else []
    fallback_patients = [str(patient) for patient in np.concatenate(patients, axis=0)]
    all_patients = sorted(set(fallback_patients))

    meta = {
        'sample_frequency': float(dataset.sample_frequency),
        'resample_type': str(getattr(dataset, 'resample_type', 'cached')),
        'offset_left': str(dataset.offset_left),
        'offset_right': str(dataset.offset_right),
        'classes': list(classes),
        'input_channels': list(input_channels),
        'all_patients': [str(p) for p in all_patients],
        'extra_keys': list(extras.keys()),
        'n_items': int(data_arr.shape[0]),
        'stride': str(dataset.stride),
    }
    with (out_path / 'meta.json').open('w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    return out_path
