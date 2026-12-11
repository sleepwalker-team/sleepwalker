from __future__ import annotations

import json
from io import StringIO
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import sleepwalker.cli.evaluate as evaluate_tool
from sleepwalker import prediction_transforms
from sleepwalker.datasets.Basedataset import ChannelConfig
from sleepwalker.datasets.normalizer import ConvertUnit
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.deployment import PackagedModel, evaluation
from sleepwalker.models.BaseModel import BaseModel, ClassifierModel, EmbeddingModel


class MeanClassifier(BaseModel, EmbeddingModel, ClassifierModel):
    def __init__(self, n_classes: int, ts_len: int = 300):
        super().__init__()
        self.head = torch.nn.Linear(1, n_classes)
        self.ts_len = int(ts_len)

    def encode(self, x):
        return x.mean(dim=1)

    def feature_dim(self):
        return 1

    def compute(self, x):
        return self.head(self.encode(x)).unsqueeze(1)

    def input_spec(self):
        return (1, self.ts_len, 1), {"layout": "BTC", "ts_len": self.ts_len, "n_channels": 1}


def load_test_tool():
    return evaluate_tool


def make_package():
    dataset = UnlabelledDataset(
        channels=[ChannelConfig('EEG', ['source-eeg'], preprocessors=[ConvertUnit('uV')])],
        sample_frequency=100,
        offset_right="60s",
        stride="5s",
    )
    return PackagedModel(name="package", task="event", model=MeanClassifier(2, ts_len=6000), dataset=dataset, output_contract={"type": "single-head-multiclass", "classes": ["event", "no event"], "sequence_len": 2, "step": str(pd.to_timedelta("20s") / (2)), 'offset': '0s'})


@pytest.mark.parametrize("invalid_target", [None, 0])
def test_evaluation_skips_patients_with_no_valid_targets(monkeypatch, invalid_target):
    package = make_package()
    dataset = SimpleNamespace(edf_files=[SimpleNamespace(path=path) for path in ["unscored.edf", "scored.edf"]], get_n_patients=lambda: 2)
    monkeypatch.setattr("sleepwalker.deployment.evaluation.read_edf_meta", lambda path: {"signals": ["EEG"]})
    predictions = pd.DataFrame({
        "patient": ["unscored.edf", "scored.edf"],
        "task": ["event", "event"],
        "time": pd.to_datetime(["2025-01-01", "2025-01-01"]),
        "valid": [False, True],
        "target": [invalid_target, 0],
        "prob__event": [0.9, 0.9],
        "prob__no event": [0.1, 0.1],
    })
    output = StringIO()

    evaluate_tool.evaluate_predictions(output, package, dataset, predictions, [("resolved", [prediction_transforms.resolve_overlaps])], dataset_label="test", fold=None, n_patients_requested=2)

    records = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [record["patient"] for record in records if record["record_type"] == "patient"] == ["scored.edf"]
    aggregate = next(record for record in records if record["record_type"] == "aggregate")
    assert aggregate["n_patients_evaluated"] == 1
    assert aggregate["metrics"]["n_windows"] == 1


def test_overlap_resolution_smoothing_and_metrics():
    load_test_tool()
    frame = pd.DataFrame({
        "time": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
        "target": [0, 0, 1],
        "prob__negative": [0.8, 0.6, 0.2],
        "prob__positive": [0.2, 0.4, 0.8],
        "annotation__sleep": [1.0, 1.0, 1.0],
    })

    resolved = prediction_transforms.resolve_overlaps(frame, "patient.edf", [], method="mean_probability")
    smoothed = prediction_transforms.smooth_probabilities(resolved, "patient.edf", [], window=1)
    metrics = evaluation.patient_classification_metrics(smoothed, ["negative", "positive"])

    assert len(resolved) == 2
    assert resolved.iloc[0]["prob__negative"] == pytest.approx(0.7)
    assert prediction_transforms.resolve_overlaps(frame, "patient.edf", [], method="mean_log_probability").iloc[0]["prob__negative"] == pytest.approx(0.48 ** 0.5 / (0.48 ** 0.5 + 0.08 ** 0.5))
    assert metrics["accuracy"] == 1.0
    assert metrics["confusion_matrix"] == [[1, 0], [0, 1]]
    assert metrics["per_class"]["positive"]["sensitivity"] == 1.0
