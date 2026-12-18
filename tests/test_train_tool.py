from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

import sleepwalker.cli.train as train_tool
import sleepwalker.datasets.HSP as hsp_dataset


def write_numpy_cache(path, patients):
    path.mkdir()
    metadata = {"sample_frequency": 100, "resample_type": "nearest", "offset_left": "0s", "offset_right": "30s", "stride": "30s", "classes": ["wake", "rem"], "input_channels": ["eeg"]}
    (path / "meta.json").write_text(json.dumps(metadata))
    np.save(path / "data.npy", np.zeros((len(patients), 3000, 1), dtype=np.float32))
    np.save(path / "target.npy", np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(patients), 1)))
    np.save(path / "patient.npy", np.array(patients))
    np.save(path / "time.npy", np.arange(len(patients), dtype=np.int64))
    return path


def test_numpy_cache_cannot_bypass_patient_partition(tmp_path):
    cache = write_numpy_cache(tmp_path / "cache", ["training.edf", "held-out.edf"])
    config = {"data": {"name": "sleepwalker.datasets.NumpyDataset.NumpyDataset", "cache_path": str(cache), "files": {"train": ["training.edf"]}}}

    manifest = tmp_path / "split.yml"
    manifest.write_text(yaml.safe_dump({"folds": {"holdout": {"train": [], "validation": [], "test": [], **config["data"]["files"]}}}))
    config["data"]["files"] = str(manifest)
    with pytest.raises(ValueError, match="outside the train partition"):
        train_tool.initialize_datasets(config)


def test_hsp_sane_labels_only_map_labels():
    annotations = pd.DataFrame({
        "Label": ["rem", "rem", "sleep_stage_r", "stage - n2", "arousal"],
        "Duration": [0.004, 30.0, 0.004, 30.0, 0.004],
    })

    mapped = hsp_dataset.map_hsp_sane_labels(annotations)

    assert mapped["Label"].tolist() == ["rem", "rem", "rem", "n2", "arousal"]
