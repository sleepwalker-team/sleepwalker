import pytest
import torch

from sleepwalker.models.AttnSleep import AttnSleep
from sleepwalker.models.MRASleepNet import MRASleepNet
from sleepwalker.models.SeqSleepNet import SeqSleepNet
from sleepwalker.models.SleepTransformer import SleepTransformer

CLASSES = ["W", "N1", "N2", "N3", "REM"]


@pytest.mark.parametrize("model,ts_len,sequence_len", [
    (lambda: SleepTransformer(ts_len=63_000, classes=CLASSES, n_channels=5, sequence_len=3), 63_000, 3),
    (lambda: AttnSleep(n_channels=5, ts_len=30_000, classes=CLASSES), 30_000, 1),
    (lambda: MRASleepNet(ts_len=3000, n_features=5, classes=CLASSES), 3000, 1),
    (lambda: SeqSleepNet(n_features=5, ts_len=9000, classes=CLASSES, sampling_rate=100, sequence_len=2), 9000, 2),
], ids=["SleepTransformer", "AttnSleep", "MRASleepNet", "SeqSleepNet"])
def test_model_returns_one_logit_vector_per_step(model, ts_len, sequence_len):
    with torch.no_grad():
        logits = model()(torch.randn(2, ts_len, 5))
    assert torch.isfinite(logits).all()
    assert logits.shape == (2, sequence_len, 5)
