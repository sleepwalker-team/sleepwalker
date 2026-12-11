import pytest
import torch

from sleepwalker.models.preprocessors.Crop import Crop
from sleepwalker.models.preprocessors.EmpiricalClipScaler import EmpiricalClipScaler
from sleepwalker.models.preprocessors.FixedChannelStandardizer import FixedChannelStandardizer
from sleepwalker.models.preprocessors.Normalize import Normalize
from sleepwalker.models.preprocessors.NormalizeAlongDim import NormalizeAlongDim
from sleepwalker.models.preprocessors.RobustScaler import RobustScaler
from sleepwalker.models.preprocessors.Spectrogram import Spectrogram


def test_fixed_channel_standardizer_uses_last_dimension():
    standardizer = FixedChannelStandardizer(means=[1.0, 10.0], standard_deviations=[2.0, 5.0])
    data = torch.tensor([[[1.0, 15.0], [5.0, 5.0]]])

    transformed = standardizer(data)

    assert torch.equal(transformed, torch.tensor([[[0.0, 1.0], [2.0, -1.0]]]))
    assert standardizer.requires_warmup() is False






# --------------------------
# Normalize tests
# --------------------------

def test_normalize_warmup_and_call():
    torch.manual_seed(0)
    norm = Normalize()
    assert norm.requires_warmup()

    data = torch.randn(100, 4)
    norm.update(data)

    # mean and M2 must be initialized
    assert norm.mean is not None
    assert norm.M2 is not None
    assert norm.count == 100

    # After call, output should be roughly zero mean and unit std
    out = norm(data)
    assert out.shape == data.shape
    assert torch.allclose(out.mean(0), torch.zeros_like(out.mean(0)), atol=1e-1)
    assert torch.allclose(out.std(0), torch.ones_like(out.std(0)), atol=1e-1)


def test_normalize_incremental_update():
    torch.manual_seed(0)
    norm = Normalize()
    data1 = torch.randn(50, 2)
    data2 = torch.randn(50, 2)

    norm.update(data1)
    mean1 = norm.mean.clone()
    count1 = norm.count

    norm.update(data2)
    # count should have increased
    assert norm.count == count1 + 50
    assert not torch.allclose(norm.mean, mean1)  # mean should change

    out = norm(torch.cat([data1, data2], dim=0))
    assert torch.isfinite(out).all()


def test_normalize_stability_zero_variance():
    data = torch.ones(10, 3)
    norm = Normalize()
    norm.update(data)
    out = norm(data)
    # No NaNs or infs expected
    assert torch.isfinite(out).all()
    # Zero variance → output should be all zeros
    assert torch.allclose(out, torch.zeros_like(out))


def test_normalize_selective_channels_only_updates_requested_indices():
    data = torch.tensor(
        [
            [[1.0, 10.0, 100.0], [3.0, 10.0, 200.0]],
            [[2.0, 10.0, 150.0], [4.0, 10.0, 300.0]],
        ]
    )
    norm = Normalize(channels=[0, 2])
    norm.update(data)

    out = norm.transform(data)
    assert out.shape == data.shape
    assert torch.allclose(out[..., 1], data[..., 1])
    assert not torch.allclose(out[..., 0], data[..., 0])
    assert not torch.allclose(out[..., 2], data[..., 2])


@pytest.mark.parametrize(
    "channels,pattern",
    [
        ([], "must not be empty"),
        ([0, 0], "duplicate"),
        ([-1], "negative"),
    ],
)
def test_preprocessor_rejects_invalid_channel_configs(channels, pattern):
    with pytest.raises(ValueError, match=pattern):
        Normalize(channels=channels)


def test_preprocessor_rejects_out_of_range_channels_at_runtime():
    norm = Normalize(channels=[0, 3])
    data = torch.randn(2, 4, 3)
    with pytest.raises(ValueError, match="out of range"):
        norm.transform(data)


# --------------------------
# Spectogram tests
# --------------------------


def test_spectrogram_preserves_exact_epoch_frames():
    spec = Spectrogram(
        n_fft=256,
        hop_length=100,
        win_length=200,
        epoch_len_samples=3000,
        center=False,
        drop_dc=True,
        preserve_epochs=True,
        log_scale="db",
    )
    data = torch.randn(2, 6000, 1)

    out = spec(data)

    assert out.shape == (2, 2, 128, 29, 1)
    assert torch.isfinite(out).all()


def test_spectrogram_rejects_selective_channel_merge_when_output_shape_changes():
    spec = Spectrogram(n_fft=64, hop_length=16, channels=[0])
    data = torch.randn(2, 512, 3)
    with pytest.raises(ValueError, match="Selective preprocessing requires"):
        spec.transform(data)

# --------------------------
# Crop tests
# --------------------------

def test_crop_middle():
    data = torch.arange(2 * 10 * 3).reshape(2, 10, 3)
    crop = Crop(total_input="4s", sampling_rate="1s", where="middle")
    out = crop(data)

    assert out.shape == (2, 4, 3)
    expected = data[:, 3:7, :]
    assert torch.equal(out, expected)


# --------------------------
# EmpiricalClipScaler tests
# --------------------------


def test_ecs_update_accumulates_extremes():
    s = EmpiricalClipScaler(q=0.8, scale=1)

    d1 = torch.tensor([[[0.0, 10.0], [1.0, 20.0]]])  # smaller range
    d2 = torch.tensor([[[5.0, 5.0], [15.0, 25.0]]])  # larger range

    s.update(d1)
    mins_before, maxs_before = s.mins.clone(), s.maxs.clone()
    s.update(d2)
    # mins should become smaller or equal, maxs larger or equal
    assert torch.all(s.mins <= mins_before)
    assert torch.all(s.maxs >= maxs_before)


def test_ecs_call_scales_between_0_and_1():
    s = EmpiricalClipScaler()
    s.mins = torch.tensor([0.0, 10.0])
    s.maxs = torch.tensor([10.0, 20.0])

    data = torch.tensor([[[5.0, 15.0], [10.0, 30.0]]])  # (1, 2, 2)
    out = s(data)

    # Values should be clamped and scaled into [0,1]
    assert out.shape == data.shape
    assert torch.all((out >= 0) & (out <= 1))

    # Test that the middle value maps to roughly 0.5
    assert torch.isclose(out[0, 0, 0], torch.tensor(0.5), atol=1e-5)
    assert torch.isclose(out[0, 0, 1], torch.tensor(0.5), atol=1e-5)


def test_ecs_call_handles_zero_denom():
    s = EmpiricalClipScaler()
    s.mins = torch.tensor([1.0, 1.0])
    s.maxs = torch.tensor([1.0, 1.0])  # zero denominator

    data = torch.tensor([[[1.0, 1.0]]])
    out = s(data)

    # Avoids division by zero, so output should be 0
    assert torch.allclose(out, torch.zeros_like(out))

# --------------------------
# RobustScaler tests
# --------------------------


def test_rs_call_scales_data_when_initialized():
    s = RobustScaler()
    data = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # (1, 2, 2)
    s.push(data)  # initializes with 2 features

    out = s(data)
    assert out.shape == data.shape
    assert torch.isfinite(out).all()  # no NaNs or infs


def test_rs_iqr_zero_handling():
    s = RobustScaler()
    # Manually set marker_heights to zero IQR
    s.is_initialized = True
    s.marker_heights = torch.tensor([
        [1.0, 1.0, 2.0, 1.0, 3.0],
        [2.0, 2.0, 2.0, 2.0, 2.0]
    ])
    data = torch.tensor([[[1.0, 2.0], [2.0, 2.0]]])
    out = s(data)

    # Should not produce NaNs or infs
    assert torch.isfinite(out).all()

# --------------------------
# NormalizeAlongDim tests
# --------------------------


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_normalizealongdim_forward(device, dim):
    """Run one forward normalization pass along different dimensions."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # shape: (B, T, D)
    B, T, D = 4, 10, 3
    x = torch.randn(B, T, D, device=device)

    norm = NormalizeAlongDim(dim=dim)
    with torch.no_grad():
        y = norm(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    # Check zero mean and unit variance along chosen dim (roughly)
    mean = y.mean(dim=dim)
    std = y.std(dim=dim)

    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-4)
    assert torch.allclose(std, torch.ones_like(std), atol=1e-3)
