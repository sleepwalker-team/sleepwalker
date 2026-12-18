"""Numerical building blocks for the DRIVEN respiratory window baseline."""

import cloudpickle
import numpy as np
import pytest
import torch

from sleepwalker.datasets.normalizer import RecordingMeanTrimmedZScore
from sleepwalker.models.preprocessors.DelayedChannelSlices import DelayedChannelSlices
from sleepwalker.models.preprocessors.ScaleChannels import ScaleChannels


def test_trimmed_recording_statistics_and_window_application():
    values = np.r_[np.arange(-9, 10), 100.0].reshape(-1, 1)
    scaler = RecordingMeanTrimmedZScore()
    assert scaler.fit(values, unit="arbitrary", is_recording=True) is scaler
    assert scaler.mean == pytest.approx(0.0)
    assert scaler.std == pytest.approx(np.std(np.arange(-9, 10), ddof=1))
    window = np.array([[3.0], [6.0]])
    scaled, unit = scaler(window, unit="arbitrary", is_recording=False)
    np.testing.assert_allclose(scaled, window / scaler.std)
    assert scaled.shape == window.shape and unit == "dimensionless"
    restored = cloudpickle.loads(cloudpickle.dumps(scaler))
    np.testing.assert_allclose(restored(window, unit=None, is_recording=False)[0], scaled)


def test_driven_reference_geometry_delays_and_scaling():
    preprocessor = torch.nn.Sequential(
        ScaleChannels(scales={1: 0.01}, clip={1: [0, 1]}),
        DelayedChannelSlices(sampling_frequency=64, window_duration=30, slices=[(0, 0), (1, 0), (1, 10), (1, 15), (1, 20), (1, 25)]),
    )
    time = torch.arange(3520, dtype=torch.float64)
    data = torch.stack([time, time / 64], dim=-1).unsqueeze(0).repeat(2, 1, 1)
    original = data.clone()
    result = preprocessor(data)
    assert result.shape == (2, 1920, 6)
    assert result.dtype == data.dtype and result.device == data.device
    torch.testing.assert_close(result[:, :, 0], data[:, :1920, 0])
    for branch, seconds in enumerate([0, 10, 15, 20, 25], start=1):
        torch.testing.assert_close(result[:, :, branch], data[:, seconds * 64:seconds * 64 + 1920, 1] / 100)
    torch.testing.assert_close(data, original)
    for step in preprocessor:
        assert step.requires_warmup() is False
        step.update(data)
    restored = cloudpickle.loads(cloudpickle.dumps(preprocessor))
    torch.testing.assert_close(restored(data), result)
