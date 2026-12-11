import pytest
import torch

from sleepwalker.models.AttnSleep import AttnSleep
from sleepwalker.models.CLSMaskedAutoencoder import CLSMaskedAutoencoder
from sleepwalker.models.DRIVEN import DRIVEN
from sleepwalker.models.MaskedAutoencoder import MaskedAutoencoder
from sleepwalker.models.MRASleepNet import MRASleepNet
from sleepwalker.models.MultiTaskClassifierModel import MultiTaskClassifierModel
from sleepwalker.models.OSF import OSF
from sleepwalker.models.SeqSleepNet import SeqSleepNet
from sleepwalker.models.SleepFM import SleepFM, SleepFMClassifier
from sleepwalker.models.SleepTransformer import SleepTransformer
from sleepwalker.models.TinySleepNet import TinySleepNet
from sleepwalker.models.USleep import USleep
from sleepwalker.models.UTime import UTime
from sleepwalker.models.WindowClassifierModel import WindowClassifierModel

CLASSES = ["W", "N1", "N2", "N3", "REM"]


# Running each model also checks every shape annotation inside it.
@pytest.mark.parametrize("model,ts_len,n_channels,sequence_len", [
    pytest.param(lambda: SleepTransformer(ts_len=63_000, classes=CLASSES, n_channels=5, sequence_len=3), 63_000, 5, 3, id="SleepTransformer"),
    pytest.param(lambda: AttnSleep(n_channels=5, ts_len=30_000, classes=CLASSES), 30_000, 5, 1, id="AttnSleep"),
    pytest.param(lambda: MRASleepNet(ts_len=3000, n_features=5, classes=CLASSES), 3000, 5, 1, id="MRASleepNet"),
    pytest.param(lambda: SeqSleepNet(n_features=5, ts_len=9000, classes=CLASSES, sampling_rate=100, sequence_len=2), 9000, 5, 2, id="SeqSleepNet"),
    pytest.param(lambda: UTime(ts_len=6400, n_channels=5, sampling_frequency=100, classes=CLASSES, n_layers=2, epoch_len="30s", sequence_len=2), 6400, 5, 2, id="UTime"),
    pytest.param(lambda: UTime(ts_len=6400, n_channels=5, sampling_frequency=100, classes=CLASSES, n_layers=2), 6400, 5, 1, id="UTime-pooled"),
    pytest.param(lambda: USleep(ts_len=6000, n_channels=5, sampling_frequency=100, classes=CLASSES, depth=4, sequence_len=2), 6000, 5, 2, id="USleep"),
    pytest.param(lambda: TinySleepNet(ts_len=6000, n_channels=5, seq_len=2, sampling_frequency=100, classes=CLASSES, use_lstm=True, sequence_len=2), 6000, 5, 2, id="TinySleepNet"),
    pytest.param(lambda: SleepFMClassifier(encoder=SleepFM(ts_len=1280), classes=CLASSES, sequence_len=2), 1280, 13, 2, id="SleepFM"),
    pytest.param(lambda: WindowClassifierModel(encoder=MRASleepNet(ts_len=3000, n_features=5), classes=CLASSES, ts_len=6000, sequence_len=2), 6000, 5, 2, id="WindowClassifier"),
])
def test_model_returns_one_logit_vector_per_step(model, ts_len, n_channels, sequence_len):
    with torch.no_grad():
        logits = model().eval()(torch.randn(2, ts_len, n_channels))
    assert torch.isfinite(logits).all()
    assert logits.shape == (2, sequence_len, 5)


@torch.no_grad()
def test_multitask_models_return_logits_per_task():
    driven = DRIVEN(delays=(0, 10), ts_len=2560).eval()
    outputs = driven(torch.rand(2, 2560, 2))
    assert {name: tuple(value.shape) for name, value in outputs.items()} == dict.fromkeys(driven.branch_names, (2, 1, 2))
    assert driven.features(torch.rand(2, 2560, 2)).shape == (2, driven.feature_dim())

    tasks = {"sleep": {"classes": CLASSES, "sequence_len": 1}, "arousal": {"classes": ["no", "yes"], "sequence_len": 4}}
    outputs = MultiTaskClassifierModel(encoder=MRASleepNet(ts_len=3000, n_features=5), outputs=tasks).eval()(torch.randn(2, 3000, 5))
    assert {name: tuple(value.shape) for name, value in outputs.items()} == {"sleep": (2, 1, 5), "arousal": (2, 4, 2)}


@torch.no_grad()
def test_encoders_keep_their_declared_shapes():
    osf = OSF().eval()
    assert osf.features(torch.randn(2, 1920, 12)).shape == (2, osf.feature_dim())

    small = {"enc_heads": 2, "enc_depth": 1, "enc_dim": 16, "dec_heads": 2, "dec_depth": 1}
    masked = MaskedAutoencoder(**small, dec_dim=16).eval()
    spectrogram = masked.apply_preprocessors(torch.randn(2, 3000, 3), "FEAT")
    patches, mask = masked(spectrogram, "FEAT")
    assert patches.shape == spectrogram.shape and 0 < mask.mean() < 1
    masked.embed(spectrogram, "FEAT")

    bottleneck = CLSMaskedAutoencoder(**small).eval()
    patches, mask = bottleneck.compute(spectrogram)
    assert patches.shape == spectrogram.shape and 0 < mask.mean() < 1
    bottleneck.encode(spectrogram)
