import pytest
import torch

from sleepwalker.datasets.augmentation import (
    AmplitudeScale,
    ChannelDropout,
    ChannelShift,
    FrequencyNoise,
    GaussianNoise,
    RandomPolarityFlip,
    RandomResampleJitter,
    TimeShiftAndCrop,
)


@pytest.mark.parametrize("augment", [
    AmplitudeScale(),
    ChannelDropout(),
    ChannelShift(),
    FrequencyNoise(),
    GaussianNoise(),
    RandomPolarityFlip(p=0.9, flip_p=0.5),
    RandomResampleJitter(p=0.9),
    TimeShiftAndCrop("8s", 10, max_shift="2s"),
])
def test_augmentation_draws_new_numbers_for_every_sample(augment):
    torch.manual_seed(0)
    window = torch.randn(1, 100, 2)

    out = augment(window.expand(32, -1, -1))

    assert out.dtype == torch.float32
    assert len(torch.unique(out, dim=0)) > 1


def test_time_shift_moves_the_signal_and_repeats_the_edge():
    augment = TimeShiftAndCrop("4s", 1, max_shift="2s", crop_pos="left")
    out = augment(torch.arange(6.0).reshape(1, 6, 1).expand(64, -1, -1))

    expected = {(0, 0, 0, 1), (0, 0, 1, 2), (0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)}
    assert {tuple(window) for window in out[..., 0].int().tolist()} == expected
