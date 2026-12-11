from __future__ import annotations

import pytest

import sleepwalker.cli.split as split_tool
from sleepwalker.datasets.HSP import HSP
from sleepwalker.datasets.SleepEDFx import SleepEDFx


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


@pytest.mark.parametrize("paths, expected", [
    (["/data/SC4001E0-PSG.edf", "/other/SC4002E0-PSG.edf"], "SC400"),
    (["ST7011J0-PSG.edf", "ST7012J0-PSG.edf"], "ST701"),
])
def test_sleep_edfx_nights_share_identity(paths, expected):
    assert [SleepEDFx.identify_patient(path) for path in paths] == [expected, expected]
