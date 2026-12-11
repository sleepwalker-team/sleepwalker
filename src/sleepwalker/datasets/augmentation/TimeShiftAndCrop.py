from typing import Literal

import pandas as pd
import torch
from jaxtyping import Float


class TimeShiftAndCrop:
    """Randomly time-shift a signal and crop a fixed-duration segment.

    Each window is shifted by a random whole-sample offset up to ``max_shift``
    (edges filled with the nearest value), then a segment of duration
    ``output_size`` is cropped at ``crop_pos``.

    Args:
        output_size: Duration of the cropped segment, as a string accepted by
            ``pandas.to_timedelta`` (e.g. ``"30s"``).
        sampling_frequency: Sampling rate in Hz used to convert durations to
            sample counts.
        max_shift: Maximum absolute shift duration, as a string accepted by
            ``pandas.to_timedelta``.
        fill: Edge fill strategy. Only ``"closest"`` is supported; any other
            value raises ``ValueError``.
        crop_pos: Where to crop the segment: ``"left"``, ``"middle"``, or
            ``"right"``.

    Raises:
        ValueError: If ``fill`` is not ``"closest"``, or if the requested crop
            length exceeds the input length.
    """

    def __init__(
        self,
        output_size: str | pd.Timedelta,
        sampling_frequency: float,
        max_shift: str | pd.Timedelta,
        fill: str = 'closest',
        crop_pos: Literal["left", "middle", "right"] = "middle",
    ) -> None:
        self.output_size = pd.to_timedelta(output_size)
        self.sampling_frequency = sampling_frequency
        self.max_shift = pd.to_timedelta(max_shift)
        self.fill = fill
        self._max_shift_samples = int(self.max_shift.total_seconds() * self.sampling_frequency)
        self.crop_pos = crop_pos
        self.len = int(self.output_size.total_seconds() * self.sampling_frequency)

        if crop_pos not in {"left", "middle", "right"}:
            raise ValueError(f"Invalid crop location: {crop_pos}")
        if fill != "closest":
            raise ValueError(f"Unknown fill received. Received {fill}, but support only {{closest}}")

    def __call__(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch cropped channels"]:
        batch, length, channels = x.shape
        if self.len > length:
            raise ValueError(f"Requested crop length {self.len} exceeds input length {length}.")
        start = {"left": 0, "middle": (length - self.len) // 2, "right": length - self.len}[self.crop_pos]
        shift = torch.randint(-self._max_shift_samples, self._max_shift_samples + 1, (batch, 1), device=x.device)
        source = (torch.arange(start, start + self.len, device=x.device) - shift).clamp(0, length - 1)
        return x.gather(1, source[..., None].expand(-1, -1, channels))
