
import numpy as np
import torch

from sleepwalker.models.BatchClassifierModel import BatchClassifierModel
from sleepwalker.models.PreprocessorEmbeddingModel import PreprocessorEmbeddingModel
from sleepwalker.trainer.BatchTrainer import BatchTrainer

CLASSES = ["regular", "event"]


class ProbabilityEstimator:
    def __init__(self, classes=CLASSES):
        self.classes = list(classes)
        self.fitted = False
        self.fit_calls = 0
        self.validation = None
        self.seen = None

    def fit(self, X, y, validation_data=None):
        self.fit_calls += 1
        self.seen = (np.array(X), np.array(y))
        self.validation = None if validation_data is None else tuple(np.array(part) for part in validation_data)
        self.fitted = True

    def is_fitted(self):
        return self.fitted

    def probability_classes(self):
        return list(reversed(self.classes))

    def predict_proba(self, X):
        positive = 1 / (1 + np.exp(-X[:, 0]))
        return np.column_stack([positive, 1 - positive])


class TrainingMean(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("count", torch.zeros(()))

    def requires_warmup(self):
        return True

    def update(self, data):
        self.mean.add_(data.sum())
        self.count.add_(data.numel())

    def forward(self, data):
        return data - self.mean / self.count


def features(steps=None):
    return PreprocessorEmbeddingModel(ts_len=2, n_channels=1, embedding_dim=2, preprocessors=[*(steps or []), torch.nn.Flatten(1)])


def batch(values=(-2, -1, 1, 2)):
    data = torch.tensor(values, dtype=torch.float32).reshape(-1, 1, 1).repeat(1, 2, 1)
    labels = (data[:, 0, 0] > 0).long()
    return {"data": data, "target": torch.nn.functional.one_hot(labels, 2).float().unsqueeze(1), "patient": [f"patient-{index}" for index in range(len(values))], "time": list(range(len(values)))}


def trainer(tmp_path=None, **kwargs):
    if tmp_path is not None:
        kwargs.update(store_on_disk=True, feature_path=tmp_path / "features")
    return BatchTrainer({'type': 'single-head-multiclass', 'classes': CLASSES, 'sequence_len': 1, 'step': '1s', 'offset': '0s'}, **kwargs)


def classifier(estimator=None, encoder=None):
    return BatchClassifierModel(features() if encoder is None else encoder, ProbabilityEstimator() if estimator is None else estimator, CLASSES)


def test_feature_preparation_fits_only_training_and_reuse_preserves_statistics():
    pipeline = features([TrainingMean()])
    current = trainer(prepare_features="fit")
    current.fit(classifier(encoder=pipeline), [batch((1, 3))], [batch((100, 200))])
    step = pipeline.preprocessors[0]
    assert step.count == 4 and step.mean == 8
    trainer(prepare_features="reuse").fit(classifier(encoder=pipeline), [batch((100, 200))])
    assert step.count == 4 and step.mean == 8
