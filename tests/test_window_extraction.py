"""Extraction alone: no deployment contract or prediction-grid configuration."""

from functools import partial

import numpy as np
import pandas as pd
import pytest
import torch

from sleepwalker.datasets.Basedataset import ChannelConfig, EDFFile, EventIndex, batch_collate, prepare_tensor_sample
from sleepwalker.datasets.SyntheticDataset import SyntheticDataset
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.deployment import PackagedModel
from sleepwalker.trainer.utils.targets import prepare_target
from sleepwalker.models.BaseModel import BaseModel, ClassifierModel


ORIGIN = pd.Timestamp("2026-01-01")


def recording(monkeypatch, *, allow_partial=True, fill="reflect", sample_frequency=1, left="5s", right="35s", prepare_target=None, preprocessors=None):
    dataset = SyntheticDataset(channels=[ChannelConfig("signal", ["signal"])], sample_frequency=sample_frequency,
        stride="30s", offset_left=left, offset_right=right, allow_partial_window=allow_partial,
        annotation_labels=["wake", "n2"], prepare_target=prepare_target,
        prepare_sample=partial(prepare_tensor_sample, fill=fill))
    end = ORIGIN + pd.Timedelta("120s")
    events = pd.DataFrame({"Label": ["wake", "n2", "wake", "n2"], "Starttime": pd.date_range(ORIGIN, periods=4, freq="30s"), "Endtime": pd.date_range(ORIGIN + pd.Timedelta("30s"), periods=4, freq="30s")})
    offsets, count = dataset.build_window_index({"start": ORIGIN, "end": end, "label_df": events})
    file = EDFFile(path="night.edf", channels=["signal"], units={"signal": "uV"}, start_date=ORIGIN, end_date=end,
        start_offsets=offsets, length=count, labels=EventIndex(events), preprocessors={("signal", "signal"): preprocessors or []})
    signal = pd.DataFrame({"signal": np.arange(120 * sample_frequency, dtype=float)}, index=pd.date_range(ORIGIN, periods=120 * sample_frequency, freq=pd.to_timedelta(1 / sample_frequency, unit="s")))
    reads = []

    def read(start, stop, **kwargs):
        assert ORIGIN <= start < stop <= end
        reads.append((start, stop))
        first = int((start - ORIGIN).total_seconds() * sample_frequency)
        last = int((stop - ORIGIN).total_seconds() * sample_frequency)
        return {sample_frequency: signal.iloc[first:last]}

    monkeypatch.setattr(file, "get_native", read)
    dataset.edf_files, dataset.lower_bounds, dataset.upper_bounds = [file], [0], [count]
    dataset.initialized = True
    return dataset, file, reads


def test_boundary_context_is_filled_and_labels_keep_their_real_timestamps(monkeypatch):
    seen = []

    def labels(target, time, window_start, window_end, **kwargs):
        seen.append((window_start, window_end, target.index[0], target.index[-1]))
        selected = target.loc[(target.index >= time) & (target.index < time + pd.Timedelta("30s"))]
        return {"target": torch.tensor(selected.mean().to_numpy(), dtype=torch.float32).unsqueeze(0)}

    data, file, reads = recording(monkeypatch, prepare_target=labels)
    items = data.get_items(file, [ORIGIN + pd.Timedelta(seconds=offset) for offset in [0, 30, 60, 90]])
    assert all(item["data"].shape == (40, 1) for item in items)
    assert [item["target"].argmax().item() for item in items] == [0, 1, 0, 1]
    np.testing.assert_array_equal(items[0]["data"][:, 0], np.r_[4, 3, 2, 1, 0, np.arange(35)])
    np.testing.assert_array_equal(items[-1]["data"][:, 0], np.r_[np.arange(85, 120), 119, 118, 117, 116, 115])
    assert reads[0] == (ORIGIN, ORIGIN + pd.Timedelta("35s"))
    assert reads[-1] == (ORIGIN + pd.Timedelta("85s"), file.end_date)
    assert seen[0] == (ORIGIN - pd.Timedelta("5s"), ORIGIN + pd.Timedelta("35s"), ORIGIN, ORIGIN + pd.Timedelta("34s"))
    assert set(items[0]) == {"patient", "time", "data", "target"}
    assert batch_collate(items)["data"].shape == (4, 40, 1)


def test_complete_only_index_and_direct_requests_use_the_same_boundary_rule(monkeypatch):
    data, file, reads = recording(monkeypatch, allow_partial=False)
    assert len(data) == 2
    assert data.get_item(file, ORIGIN) is None
    assert not reads
    assert data.item_from_index(0)["time"] == ORIGIN + pd.Timedelta("30s")
    assert data.get_item(file, ORIGIN + pd.Timedelta("90s")) is None


def test_partial_callback_can_reject_and_wrong_tensor_shapes_fail(monkeypatch):
    data, file, _ = recording(monkeypatch, fill="reject")
    assert data.get_item(file, ORIGIN) is None
    data.prepare_sample_callback = lambda **kwargs: {"data": torch.zeros(35, 1)}
    with pytest.raises(ValueError, match="prepare_sample"):
        data.get_item(file, ORIGIN)


def test_fractional_sample_extents_preserve_the_requested_resampling_origin(monkeypatch):
    data, file, _ = recording(monkeypatch, sample_frequency=25, left="27.5s", right="32.5s")
    captured = []

    def sample(data, window_start, window_end, **kwargs):
        captured.append(data.index)
        return prepare_tensor_sample(data, window_start=window_start, window_end=window_end, **kwargs)

    data.prepare_sample_callback = sample
    item = data.get_item(file, ORIGIN)
    assert item["data"].shape == (1500, 1)
    assert captured[0][0] == ORIGIN + pd.Timedelta("0.02s")
    assert all(float((time - (ORIGIN - pd.Timedelta("27.5s"))) / pd.Timedelta("0.04s")).is_integer() for time in captured[0])


def test_signal_processing_sees_available_samples_before_filling(monkeypatch):
    lengths = []

    def center(values, *, unit, is_recording):
        lengths.append(len(values))
        return values - values.mean(), unit

    data, file, _ = recording(monkeypatch, preprocessors=[center])
    item = data.get_item(file, ORIGIN)
    assert lengths == [35]
    np.testing.assert_array_equal(item["data"][5:, 0], np.arange(35) - 17)


def test_index_preserves_internal_annotation_gaps_and_includes_last_complete_window():
    data = SyntheticDataset(channels=[], sample_frequency=1, offset_right="30s", stride="30s", annotation_labels=["wake"])
    end = ORIGIN + pd.Timedelta("180s")
    labels = pd.DataFrame({"Label": ["wake", "wake"], "Starttime": [ORIGIN, ORIGIN + pd.Timedelta("150s")], "Endtime": [ORIGIN + pd.Timedelta("30s"), end]})
    offsets, count = data.build_window_index({"start": ORIGIN, "end": end, "label_df": labels})
    assert count == 4
    assert offsets.tolist() == [0, 1, 4, 5]


class WindowExpert(BaseModel, ClassifierModel):
    def __init__(self):
        super().__init__()
        self.classes = ["wake", "n2"]
        self.bias = torch.nn.Parameter(torch.zeros(2))

    def input_spec(self):
        return (1, 40, 1), {"layout": "BTC"}

    def compute(self, data):
        return self.bias.expand(data.shape[0], 1, 2)


def test_package_preserves_extraction_and_timestamps_predictions_from_the_anchor(monkeypatch, tmp_path):
    data, file, _ = recording(monkeypatch)
    file.labels = None
    contract = {"type": "single-head-multiclass", "classes": ["wake", "n2"], "sequence_len": 1, "step": "30s", "offset": "0s"}
    package = PackagedModel(name="context", task="sleep", model=WindowExpert(), dataset=UnlabelledDataset.from_dataset(data), output_contract=contract)
    restored = PackagedModel.load(package.save(tmp_path / "package"))
    assert restored.dataset.offset_left == pd.Timedelta("5s")
    assert restored.dataset.allow_partial_window
    frame = restored.predict_dataset(data, batch_size=4, device="cpu", progress=False)
    assert frame.time.tolist() == list(pd.date_range(ORIGIN, periods=4, freq="30s"))


def test_contract_labels_line_up_with_clipped_boundary_windows(monkeypatch):
    contract = {"type": "single-head-multiclass", "classes": ["wake", "n2"], "sequence_len": 1, "step": "30s", "offset": "0s"}
    data, file, _ = recording(monkeypatch, prepare_target=partial(prepare_target, output_contract=contract))
    items = data.get_items(file, pd.date_range(ORIGIN, periods=4, freq="30s"))
    assert [item["target"].argmax().item() for item in items] == [0, 1, 0, 1]
