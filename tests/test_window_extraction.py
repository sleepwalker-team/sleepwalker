"""Extraction alone: no deployment contract or prediction-grid configuration."""

from functools import partial

import numpy as np
import pandas as pd
import torch

from sleepwalker.datasets.Basedataset import (
    ChannelConfig,
    EDFFile,
    EventIndex,
    prepare_tensor_sample,
)
from sleepwalker.datasets.SyntheticDataset import SyntheticDataset
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.deployment import PackagedModel
from sleepwalker.models.BaseModel import BaseModel, ClassifierModel
from sleepwalker.trainer.utils.targets import prepare_target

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
