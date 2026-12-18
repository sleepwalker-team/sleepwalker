"""Explicit conversions between known, compatible channel units."""

import numpy as np

from sleepwalker.core.signal import unit_conversion_factor
from sleepwalker.datasets.normalizer.base import Normalizer


class ConvertUnit(Normalizer):
    """Convert known source units; reject unknown or incompatible calibration.

    An explicit preceding processor must correct documented source labels
    first. This step cannot infer a gain for counts or relative waveforms.
    An invalid target fails at construction instead of excluding patient data.
    """

    def __init__(self, target: str) -> None:
        unit_conversion_factor(target, target, assume_if_missing=False)
        self.target = target

    def __call__(self, values: np.ndarray, *, unit: str | None, is_recording: bool) -> tuple[np.ndarray, str] | None:
        try:
            factor = unit_conversion_factor(unit, self.target, assume_if_missing=False)
        except ValueError:
            return None
        return values * factor, self.target
