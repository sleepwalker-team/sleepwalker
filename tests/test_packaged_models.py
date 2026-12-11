import pytest
import torch

from sleepwalker.datasets.normalizer import ConvertUnit
from sleepwalker.datasets.Basedataset import ChannelConfig
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.deployment import PackagedModel, load_embedding_model
from sleepwalker.models.BaseModel import BaseModel, EmbeddingModel
from sleepwalker.models.WindowClassifierModel import WindowClassifierModel


class WindowEmbedding(BaseModel, EmbeddingModel):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(1, 3)

    def encode(self, x):
        return self.projection(x.mean(dim=1))

    def compute(self, x):
        return self.encode(x)

    def feature_dim(self):
        return 3

    def input_spec(self):
        return (1, 60, 1), {"layout": "BTC", "ts_len": 60, "n_channels": 1}


def make_embedding_package():
    dataset = UnlabelledDataset(
        channels=[ChannelConfig('EEG', ['EEG'], preprocessors=[ConvertUnit('uV')])],
        sample_frequency=2,
        offset_right="30s",
        stride="10s",
    )
    return PackagedModel(name="embedding", model=WindowEmbedding(), dataset=dataset)


def test_dataset_sample_count_is_exact_at_256_hz():
    dataset = UnlabelledDataset(
        channels=[ChannelConfig('EEG', ['EEG'], preprocessors=[ConvertUnit('uV')])],
        sample_frequency=256,
        offset_right="150s",
    )

    assert dataset.get_timeseries_len() == 38400


def test_packaged_classifier_model_stacks_native_windows_and_trains_a_head(tmp_path):
    package_path = make_embedding_package().save(tmp_path / "embedding")
    model = WindowClassifierModel(
        encoder=load_embedding_model(package_path),
        embedding_stride_samples=20,
        classes=["negative", "positive"],
        ts_len=120,
        sequence_len=2,
        freeze_encoder=True,
    )

    x = torch.randn(4, 120, 1)
    assert model.n_embedding_windows == 4
    assert model.feature_dim() == 12
    assert model.features(x).shape == (4, 12)
    assert model(x).shape == (4, 2, 2)
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert all(parameter.requires_grad for parameter in model.head.parameters())
    model.train()
    assert model.training
    assert not model.encoder.training


def test_packaged_classifier_model_rejects_non_exact_outer_windows():
    package = make_embedding_package()
    try:
        WindowClassifierModel(encoder=package.model, embedding_stride_samples=20, classes=["negative", "positive"], ts_len=111)
    except ValueError as error:
        assert "exact number" in str(error)
    else:
        raise AssertionError("Expected invalid outer geometry to fail.")


@pytest.mark.parametrize("freeze_encoder", [False, True])
def test_loaded_encoder_can_be_frozen_or_fine_tuned(tmp_path, freeze_encoder):
    path = make_embedding_package().save(tmp_path / "encoder")
    model = WindowClassifierModel(encoder=load_embedding_model(path), classes=["a", "b"], ts_len=60, freeze_encoder=freeze_encoder)
    model.train()
    model(torch.randn(2, 60, 1)).sum().backward()
    assert model.encoder.training is not freeze_encoder
    assert (model.encoder.projection.weight.grad is None) is freeze_encoder
    assert model.head.weight.grad is not None
