"""Checkpoint consent/integrity checks and opt-in released-weight integration tests."""

import hashlib
import importlib
import io
from pathlib import Path
import urllib.error

import pytest
import torch

from sleepwalker.models import OSF, SleepFM
from sleepwalker.models.BaseModel import BaseModel, EmbeddingModel
from sleepwalker.models.utils import resolve_checkpoint
from sleepwalker.models.SleepFM import SleepFMClassifier


class InterruptedTransfer(io.BytesIO):
    def read(self, size=-1):
        chunk = super().read(size)
        if not chunk:
            raise urllib.error.URLError("interrupted transfer")
        return chunk


@pytest.mark.parametrize("model_name", ["sleepfm", "osf"])
@pytest.mark.parametrize("use_default_path", [False, True])
def test_checkpoint_download_requires_consent_and_reuses_verified_file(tmp_path, monkeypatch, model_name, use_default_path):
    content = b"released weights"
    digest = hashlib.sha256(content).hexdigest()
    checkpoint = None if use_default_path else tmp_path / "weights" / "released.pt"
    options = {"url": "https://example.com/released.pt", "sha256": digest, "checkpoint": checkpoint}
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    requests = []

    def download(url, *, timeout):
        requests.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr("urllib.request.urlopen", download)
    with pytest.raises(FileNotFoundError, match="allow_download=True"):
        resolve_checkpoint(model_name, **options)
    assert requests == []
    assert list(tmp_path.iterdir()) == []
    path = resolve_checkpoint(model_name, **options, allow_download=True)
    expected_path = tmp_path / ".cache" / "sleepwalker" / "foundation" / model_name / f"{digest}.pt" if use_default_path else checkpoint
    assert path == expected_path
    assert path.read_bytes() == content
    assert resolve_checkpoint(model_name, **options) == path
    assert resolve_checkpoint(model_name, **options, allow_download=True) == path
    assert len(requests) == 1
    path.write_bytes(b"corrupt cache")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        resolve_checkpoint(model_name, **options, allow_download=True)
    assert len(requests) == 1


@pytest.mark.parametrize("failure", ["checksum", "transfer"])
def test_failed_download_does_not_publish_a_checkpoint(tmp_path, monkeypatch, failure):
    def download(url, *, timeout):
        if failure == "transfer":
            return InterruptedTransfer(b"partial checkpoint")
        return io.BytesIO(b"invalid checkpoint")

    monkeypatch.setattr("urllib.request.urlopen", download)
    with pytest.raises(ValueError if failure == "checksum" else urllib.error.URLError):
        resolve_checkpoint("osf", url="https://example.com/released.pt", sha256=hashlib.sha256(b"released weights").hexdigest(), checkpoint=tmp_path / "weights" / "released.pt", allow_download=True)
    assert list(tmp_path.rglob("*.part")) == []
    assert list(tmp_path.rglob("*.pt")) == []


@pytest.mark.parametrize("model_class", [SleepFM, OSF])
def test_models_initialize_without_external_weights_and_use_standard_model_interfaces(tmp_path, monkeypatch, model_class):
    def refuse(*args, **kwargs):
        raise AssertionError("Random model initialization attempted to load external weights.")

    monkeypatch.setattr(importlib.import_module(model_class.__module__), "resolve_checkpoint", refuse)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = model_class(**({"ts_len": 1280} if model_class is SleepFM else {}))
        assert isinstance(model, (BaseModel, EmbeddingModel))
        assert model.training
        assert model.checkpoint_path is None
        assert list(tmp_path.iterdir()) == []
        model.eval()
        x = torch.randn(2, model.ts_len, model.n_channels)
        with torch.inference_mode():
            torch.testing.assert_close(model(x), model.features(x))
        assert model.feature_dim() == model.features(x[:1]).shape[1]
        if model_class is SleepFM:
            with torch.no_grad():
                temporal = model.temporal_features(x)
                assert model.temporal_shape() == (2, 512)
                torch.testing.assert_close(temporal.reshape(2, 2, 4, 128).permute(0, 2, 1, 3).reshape(2, -1), model.features(x))
            head = SleepFMClassifier(encoder=model, classes=["a", "b"], sequence_len=2, freeze_encoder=False)
            head(x).sum().backward()
            assert model.backbone.patch_embedding.tokenizer[0].weight.grad is not None
    finally:
        torch.set_num_threads(original_threads)


def test_sleepfm_classifier_pools_adjacent_tokens_without_mixing_positions():
    encoder = SleepFM(ts_len=3840).eval()
    classifier = SleepFMClassifier(encoder=encoder, classes=["wake", "sleep"], sequence_len=3)
    x = torch.randn(2, 3840, 13)
    with torch.no_grad():
        tokens = encoder.temporal_features(x)
        expected = torch.stack([tokens[:, :2].mean(1), tokens[:, 2:4].mean(1), tokens[:, 4:].mean(1)], dim=1)
        torch.testing.assert_close(classifier.encode_steps(x), expected)
        torch.testing.assert_close(classifier(x), classifier.head(expected))
    assert classifier.feature_dim() == 3 * 512
