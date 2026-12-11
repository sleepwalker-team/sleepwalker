"""Random signal augmentations applied to a batch during training.

Each augmentation is a plain callable that takes a tensor shaped
``[batch, time, channels]`` and returns a new one on the same device. Random
numbers are drawn separately for every sample. All preserve the input shape
except :class:`TimeShiftAndCrop`. Augmentations are intended for the training
split only and must not be applied at inference time.
"""

from .AmplitudeScale import AmplitudeScale
from .ChannelDropout import ChannelDropout
from .ChannelShift import ChannelShift
from .FrequencyNoise import FrequencyNoise
from .GaussianNoise import GaussianNoise
from .RandomPolarityFlip import RandomPolarityFlip
from .RandomResampleJitter import RandomResampleJitter
from .TimeShiftAndCrop import TimeShiftAndCrop

__all__ = [
    "AmplitudeScale",
    "ChannelDropout",
    "ChannelShift",
    "FrequencyNoise",
    "GaussianNoise",
    "RandomPolarityFlip",
    "RandomResampleJitter",
    "TimeShiftAndCrop",
]
