import json

import numpy as np
import pytest
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sleepwalker.metrics import (
    cohen_kappa_from_confusion_matrix,
    f1_score_from_confusion_matrix,
    precision_from_confusion_matrix,
    probability_metrics,
    recall_from_confusion_matrix,
)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_probability_metrics_match_sklearn_with_ties(n_classes):
    rng = np.random.default_rng(17)
    scores = rng.integers(1, 5, size=(60, n_classes)).astype(float)
    scores /= scores.sum(axis=1, keepdims=True)
    targets = np.arange(60) % n_classes
    classes = [f"class-{index}" for index in range(n_classes)]
    metrics = probability_metrics(targets, scores, classes)
    for index, label in enumerate(classes):
        assert metrics["per_class"][label]["auroc"] == pytest.approx(roc_auc_score(targets == index, scores[:, index]))
        assert metrics["per_class"][label]["average_precision"] == pytest.approx(average_precision_score(targets == index, scores[:, index]))


def test_absent_class_and_single_class_policies_have_fixed_macro_denominator():
    metrics = probability_metrics([1, 1], [[0.2, 0.8], [0.4, 0.6]], ["negative", "positive"])
    assert metrics["per_class"]["positive"]["average_precision"] == 1
    assert metrics["per_class"]["negative"]["average_precision"] is None
    assert metrics["per_class"]["positive"]["auroc_reason"] == "no_negative_targets"
    assert metrics["per_class"]["negative"]["auroc_reason"] == "no_positive_targets"
    assert metrics["macro_denominator"] == 2
    assert metrics["auroc_macro"] is metrics["average_precision_macro"] is None
    assert metrics["average_precision_defined_classes"] == 1
    assert "null" in json.dumps(metrics, allow_nan=False)
    empty = probability_metrics([], np.empty((0, 2)), ["negative", "positive"])
    assert empty["auroc_defined_classes"] == empty["average_precision_defined_classes"] == 0


def test_confusion_matrix_metrics_match_sklearn():
    rng = np.random.default_rng(17)
    target = rng.integers(0, 3, size=100)
    prediction = np.where(rng.random(100) < 0.6, target, rng.integers(0, 3, size=100))
    matrix = confusion_matrix(target, prediction)
    assert precision_from_confusion_matrix(matrix) == pytest.approx(precision_score(target, prediction, average=None))
    assert recall_from_confusion_matrix(matrix) == pytest.approx(recall_score(target, prediction, average=None))
    assert f1_score_from_confusion_matrix(matrix, macro=True) == pytest.approx(f1_score(target, prediction, average="macro"))
    assert cohen_kappa_from_confusion_matrix(matrix) == pytest.approx(cohen_kappa_score(target, prediction))
