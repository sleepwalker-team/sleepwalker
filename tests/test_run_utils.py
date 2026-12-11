import pandas as pd
import pytest

from sleepwalker.trainer.utils.filtering import filter_patients_by_sleep_time
from sleepwalker.config import select_fold


class DummyDataset:
    def __init__(self, stats_df):
        self.stats_df = stats_df

    def get_patient_stats(self, patients, summarize_fn, num_workers):
        return self.stats_df[self.stats_df["patient"].isin(patients)].reset_index(drop=True)


def test_filter_patients_by_sleep_time_drops_low_and_high_outliers():
    dataset = DummyDataset(
        pd.DataFrame(
            {
                "patient": ["a", "b", "c", "d", "e"],
                "sleep_seconds": [1.0, 10.0, 12.0, 14.0, 100.0],
            }
        )
    )

    kept = filter_patients_by_sleep_time(
        patients=["a", "b", "c", "d", "e"],
        dataset=dataset,
        sleep_labels=["n1", "n2", "n3", "rem"],
        quantile=0.2,
        num_workers=1,
        label="dummy",
    )

    assert kept == ["b", "c", "d"]


def test_multiple_folds_require_explicit_selection():
    manifest = {"folds": {"fold_0": {}, "fold_1": {}}}
    with pytest.raises(ValueError, match="Select a fold"):
        select_fold(manifest)
    assert select_fold(manifest, "fold_1") == "fold_1"
