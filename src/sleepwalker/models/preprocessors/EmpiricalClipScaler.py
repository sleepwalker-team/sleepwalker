"""Quantile-based clipping and min-max scaling preprocessor."""

from collections.abc import Sequence
from typing import Any

import torch
from jaxtyping import Float

from sleepwalker.models.preprocessors.Preprocessor import Preprocessor
from sleepwalker.utils import logger


class EmpiricalClipScaler(Preprocessor):
    """Clip features to empirical quantile bounds and scale to `[0, 1]`.

    Args:
        q: Upper quantile used to estimate clipping bounds. The lower quantile
            is `1 - q`.
        scale: Additional multiplicative expansion applied to the empirical
            bounds.
    """

    def __init__(self, q: float = 0.9, scale: int = 1, channels: Sequence[int] | None = None, **kwargs: Any) -> None:
        super().__init__(channels=channels)
        self.register_buffer("mins", None)
        self.register_buffer("maxs", None)
        self.q = q
        self.scale = scale

    def requires_warmup(self) -> bool:
        """Return whether this preprocessor requires warmup."""
        return True

    def update_selected(self, data: torch.Tensor) -> None:
        """Update empirical min/max bounds from one batch."""
        x = data
        (_, _, n_features) = x.shape
        _x = x.reshape(-1, n_features)

        if self.mins is None:
            self.mins = (torch.ones(n_features)*1e10).to(x.device)
        if self.maxs is None:
            self.maxs = (torch.ones(n_features)*1e-10).to(x.device)

        emp_mins = torch.quantile(_x, dim=0, q=1-self.q) * 1/self.scale
        emp_maxs = torch.quantile(_x, dim=0, q=self.q) * self.scale
        self.mins = torch.minimum(emp_mins, self.mins)
        self.maxs = torch.maximum(emp_maxs, self.maxs)

    def transform_selected(self, data: Float[torch.Tensor, " *shape"]) -> Float[torch.Tensor, " *shape"]:
        """Clamp and rescale a tensor using the learned bounds."""
        if self.mins is None or self.maxs is None:
            logger.warning('EmpiricalClipScaler is not fitted; Return data as-is')
            return data

        # Clamp data to [min, max] per channel
        clamped = torch.clamp(data, min=self.mins, max=self.maxs)

        # Avoid division by zero
        denom = self.maxs - self.mins
        denom[denom == 0] = 1.0

        # Scale to [0, 1]
        return (clamped - self.mins) / denom


