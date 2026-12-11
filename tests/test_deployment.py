import json

import pandas as pd
import pytest
import torch

from sleepwalker.core.signal import unit_conversion_factor
from sleepwalker.datasets.Basedataset import ChannelConfig
from sleepwalker.datasets.normalizer import ConvertUnit
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.deployment import PackagedModel
from sleepwalker.deployment.predictions import format_prediction_batch
from sleepwalker.models.BaseModel import BaseModel, ClassifierModel

SINGLE_CONTRACT = {"type": "single-head-multiclass", "classes": ["negative", "positive"], "sequence_len": 1, "step": "60s", 'offset': '0s'}


class MeanClassifier(BaseModel, ClassifierModel):
    def __init__(self, n_classes: int = 2):
        super().__init__()
        self.linear = torch.nn.Linear(1, n_classes)

    def compute(self, x):
        return self.linear(x.mean(dim=1)).unsqueeze(1)

    def input_spec(self):
        return (1, 600, 1), {"layout": "BTC", "ts_len": 600, "n_channels": 1}


def make_dataset(*, unit: str | None = "uV", correction=(), preprocessors=()):
    return UnlabelledDataset(
        channels=[ChannelConfig('EEG', ['EEG'], preprocessors=list(correction) + ([] if unit is None else [ConvertUnit(unit)]) + list(preprocessors))],
        sample_frequency=10,
        offset_right="60s",
        stride="60s",
    )


def make_package(dataset=None):
    return PackagedModel(
        name="tiny",
        task="unit-test",
        model=MeanClassifier(),
        dataset=make_dataset() if dataset is None else dataset,
        output_contract=SINGLE_CONTRACT,
        config={"seed": 7, "comment": "Synthetic round-trip test."},
    )


@pytest.mark.parametrize(("source", "target", "factor"), [("V", "uV", 1_000_000.0), ("mV", "uV", 1_000.0), ("µV", "uV", 1.0), ("%", "percent", 1.0)])
def test_unit_conversion_factor(source, target, factor):
    assert unit_conversion_factor(source, target, assume_if_missing=False) == pytest.approx(factor)


def test_package_roundtrip_preserves_contract_manifest_and_weights(tmp_path):
    package = make_package()
    with torch.no_grad():
        package.model.linear.weight.copy_(torch.tensor([[1.0], [-0.5]]))
        package.model.linear.bias.copy_(torch.tensor([0.1, -0.2]))

    path = package.save(tmp_path / "package")
    loaded = PackagedModel.load(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["format_version"] == "sleepwalker-packaged-model-v4"
    assert manifest["input_channels"] == ["EEG"]
    assert manifest["output_contract"] == SINGLE_CONTRACT
    assert manifest["capabilities"] == ["classification"]
    assert isinstance(loaded.dataset, UnlabelledDataset)
    assert torch.allclose(loaded.model.linear.weight, package.model.linear.weight)


def test_sequence_predictions_use_target_start_timestamps():
    contract = {"type": "single-head-multiclass", "task": "event", "classes": ["negative", "positive"], "sequence_len": 2, "step": str(pd.to_timedelta("20s") / (2)), "offset": "30s"}
    start = pd.Timestamp("2024-01-01T00:00:20")
    frame = format_prediction_batch(contract, {"patient": ["patient"], "time": [start]}, torch.tensor([[[2.0, 0.0], [0.0, 2.0]]]))
    assert frame["time"].tolist() == [start + pd.Timedelta(seconds=30), start + pd.Timedelta(seconds=40)]
    assert frame["task"].tolist() == ["event", "event"]
    assert frame["prediction_idx"].tolist() == [0, 1]
    assert frame["prediction"].tolist() == ["negative", "positive"]


def test_multitask_predictions_include_centered_task_offset():
    contract = {
        "type": "multitask",
        "tasks": {
            "sleep": {"classes": ["wake", "n2"], 'sequence_len': 1, 'step': "30s", 'offset': "5s"},
            "arousal": {"classes": ["no_arousal", "arousal"], 'sequence_len': 40, 'step': "1s", 'offset': "0s"},
        },
    }
    start = pd.Timestamp("2024-01-01T00:00:20")
    frame = format_prediction_batch(contract, {"patient": ["patient"], "time": [start]}, {"sleep": torch.zeros(1, 1, 2), "arousal": torch.zeros(1, 40, 2)})
    assert len(frame) == 41
    assert set(frame["task"]) == {"sleep", "arousal"}
    assert frame.loc[frame["task"] == "sleep", "time"].tolist() == [start + pd.Timedelta("5s")]
    assert frame.loc[frame["task"] == "arousal", "time"].iloc[-1] == start + pd.Timedelta("39s")


def test_masked_steps_are_marked_invalid_in_predictions():
    contract = {"type": "single-head-multiclass", "task": "sleep", "classes": ["wake", "sleep"], "sequence_len": 2, "step": "30s", "offset": "0s"}
    batch = {"patient": ["p"], "time": [pd.Timestamp("2025-01-01")], "target_mask": torch.tensor([[True, False]])}
    assert format_prediction_batch(contract, batch, torch.zeros(1, 2, 2))["valid"].tolist() == [True, False]
