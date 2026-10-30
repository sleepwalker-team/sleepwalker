from __future__ import annotations

from pathlib import Path
import sys

import pytest
import yaml

import sleepwalker.cli.split as split_tool
import sleepwalker.training.files as training_files
from sleepwalker.datasets.Basedataset import BaseDataset
from sleepwalker.datasets.HSP import HSP
from sleepwalker.datasets.SleepEDFx import SleepEDFx
from sleepwalker.datasets.utils import random_split, kfold_split

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_split_tool():
    return split_tool


def test_holdout_keeps_subject_sessions_together():
    split_tool = load_split_tool()
    files = [
        "/repo/sub-01/ses-1/a.edf",
        "/repo/sub-01/ses-2/b.edf",
        "/repo/sub-02/ses-1/c.edf",
        "/repo/sub-03/ses-1/d.edf",
        "/repo/sub-04/ses-1/e.edf",
    ]

    manifest = split_tool.build_holdout(files, (0.5, 0.25, 0.25), "seed", HSP)
    split = manifest["folds"]["holdout"]

    assert set(manifest) == {"seed", "folds"}
    assert sorted(path for paths in split.values() for path in paths) == sorted(files)
    subject_roles = [role for role, paths in split.items() if any("sub-01" in path for path in paths)]
    assert len(subject_roles) == 1


def test_cross_validation_uses_every_subject_for_test_once():
    split_tool = load_split_tool()
    files = [f"/repo/sub-{index:02d}/record.edf" for index in range(9)]

    manifest = split_tool.build_cross_validation(files, 3, "seed", HSP)

    assert list(manifest["folds"]) == ["fold_0", "fold_1", "fold_2"]
    assert sorted(path for split in manifest["folds"].values() for path in split["test"]) == sorted(files)
    for split in manifest["folds"].values():
        assert set(split["train"]).isdisjoint(split["validation"])
        assert set(split["train"]).isdisjoint(split["test"])
        assert set(split["validation"]).isdisjoint(split["test"])


def test_cross_validation_requires_three_folds():
    split_tool = load_split_tool()

    with pytest.raises(ValueError, match="at least three"):
        split_tool.build_cross_validation(["a.edf", "b.edf", "c.edf"], 2, "seed")


def test_main_writes_manifest(monkeypatch, tmp_path):
    split_tool = load_split_tool()
    config = tmp_path / "train.yml"
    config.write_text(yaml.safe_dump({"dataset": "sleepwalker.datasets.HSP.HSP", "input_dir": "/repo", "output_file": str(tmp_path / "nested" / "split.yml"), "fractions": [0.8, 0.1, 0.1]}))
    output = tmp_path / "nested" / "split.yml"
    monkeypatch.setattr(split_tool, "find_edf_files", lambda root: [f"/repo/sub-{index}/record.edf" for index in range(10)])
    monkeypatch.setattr(sys, "argv", ["split.py", str(config)])

    split_tool.main()

    manifest = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert set(manifest) == {"seed", "folds"}
    assert list(manifest["folds"]) == ["holdout"]


def test_edf_filter_requires_every_channel_group(monkeypatch):
    split_tool = load_split_tool()
    work = []

    def filter_result(item):
        work.append(item)
        path, _, _, _ = item
        return path, "usable" if path.endswith("usable.edf") else "missing_required_channel"

    monkeypatch.setattr(training_files, "edf_filter_result", filter_result)
    selected = training_files.filter_edf_files(
        ["usable.edf", "missing.edf"],
        channels={"EEG": ["C3-M2", "C4-M1"], "SpO2": ["SaO2", "SpO2"]},
        min_duration="30min",
        num_workers=1,
    )

    assert selected == ["usable.edf"]
    assert work[0][1] == (("C3-M2", "C4-M1"), ("SaO2", "SpO2"))
    assert work[0][2] == 1800


def test_main_filters_before_assigning_subjects(monkeypatch, tmp_path):
    split_tool = load_split_tool()
    output = tmp_path / "split.yml"
    filter_config = tmp_path / "filters.yml"
    filter_config.write_text(yaml.safe_dump({"dataset": "sleepwalker.datasets.HSP.HSP", "input_dir": "/repo", "output_file": str(output), "patient_filter": "example.filter", "workers": 3}))
    candidates = [f"/repo/sub-{index}/record.edf" for index in range(10)]
    selected = candidates[:5]
    calls = []
    monkeypatch.setattr(split_tool, "find_edf_files", lambda root: candidates)
    monkeypatch.setattr(split_tool, "apply_patient_filter", lambda spec, files, dataset, num_workers: calls.append((spec, files, dataset, num_workers)) or selected)
    monkeypatch.setattr(sys, "argv", ["split.py", str(filter_config)])

    split_tool.main()

    manifest = yaml.safe_load(output.read_text(encoding="utf-8"))
    assigned = [path for partition in manifest["folds"]["holdout"].values() for path in partition]
    assert sorted(assigned) == sorted(selected)
    assert calls == [("example.filter", candidates, None, 3)]


@pytest.mark.parametrize("paths, expected", [
    (["/data/SC4001E0-PSG.edf", "/other/SC4002E0-PSG.edf"], "SC400"),
    (["ST7011J0-PSG.edf", "ST7012J0-PSG.edf"], "ST701"),
])
def test_sleep_edfx_nights_share_identity(paths, expected):
    assert [SleepEDFx.identify_patient(path) for path in paths] == [expected, expected]


def test_identity_fallback_and_invalid_paths():
    assert BaseDataset.identify_patient("./a/../record.edf") == "./a/../record.edf"
    assert SleepEDFx.identify_patient("SC4011E0-PSG.edf") != SleepEDFx.identify_patient("ST7011J0-PSG.edf")
    with pytest.raises(ValueError, match="Unrecognized"):
        SleepEDFx.identify_patient("unknown.edf")
    with pytest.raises(ValueError, match="sub-"):
        HSP.identify_patient("/data/unknown.edf")


def test_cli_uses_dataset_without_construction(monkeypatch, tmp_path):
    files = [f"SC4{subject:02d}{night}E0-PSG.edf" for subject in range(6) for night in (1, 2)]
    monkeypatch.setattr(split_tool, "find_edf_files", lambda root: files)
    output = tmp_path / "folds.yml"
    config = tmp_path / "train.yml"
    config.write_text(yaml.safe_dump({"dataset": "sleepwalker.datasets.SleepEDFx.SleepEDFx", "input_dir": "/data", "output_file": str(output), "folds": 3}))
    split_tool.main([str(config)])
    manifest = yaml.safe_load(output.read_text())
    for fold in manifest["folds"]:
        split = manifest["folds"][fold]
        groups = [{SleepEDFx.identify_patient(path) for path in paths} for paths in split.values()]
        assert all(left.isdisjoint(right) for index, left in enumerate(groups) for right in groups[index + 1:])
    assert sum(len(fold["test"]) for fold in manifest["folds"].values()) == len(files)


def test_random_split_returns_paths_and_keeps_nights_together():
    paths = [f"SC4{subject:02d}{night}E0-PSG.edf" for subject in range(4) for night in (1, 2)]
    train, test = random_split(paths, 0.5, seed=17, dataset=SleepEDFx)
    assert len(train) == len(test) == 4
    assert sorted(train + test) == paths
    assert {SleepEDFx.identify_patient(path) for path in train}.isdisjoint(SleepEDFx.identify_patient(path) for path in test)
    reversed_train, reversed_test = random_split(list(reversed(paths)), 0.5, seed=17, dataset=SleepEDFx)
    assert set(reversed_train) == set(train)
    assert set(reversed_test) == set(test)
    with pytest.raises(ValueError, match="unique recording paths"):
        random_split([paths[0], paths[0]])


def test_kfold_split_returns_paths_and_keeps_nights_together():
    paths = [f"SC4{subject:02d}{night}E0-PSG.edf" for subject in range(4) for night in (1, 2)]
    folds = kfold_split(paths, 2, dataset=SleepEDFx)
    assert sorted(path for _, test in folds for path in test) == paths
    for train, test in folds:
        assert sorted(train + test) == paths
        assert {SleepEDFx.identify_patient(path) for path in train}.isdisjoint(SleepEDFx.identify_patient(path) for path in test)


def test_yaml_only_split_preserves_fixed_test_cohort(tmp_path):
    train_dir = tmp_path / "train"
    test_dir = tmp_path / "test"
    for subject in range(6):
        for night in (1, 2):
            root = test_dir if subject >= 4 else train_dir
            recording = root / f"SC4{subject:02d}{night}E0-PSG.edf"
            recording.parent.mkdir(exist_ok=True)
            recording.touch()
    output = tmp_path / "manifest.yml"
    config = tmp_path / "split.yml"
    config.write_text(yaml.safe_dump({
        "dataset": "sleepwalker.datasets.SleepEDFx.SleepEDFx",
        "input_dir": str(train_dir), "test_dir": str(test_dir),
        "output_file": str(output), "fractions": [0.75, 0.25, 0], "seed": 17,
    }))
    split_tool.main([str(config)])
    split = yaml.safe_load(output.read_text())["folds"]["holdout"]
    assert [len(split[role]) for role in ("train", "validation", "test")] == [6, 2, 4]
    assert all(Path(path).parent == test_dir for path in split["test"])
