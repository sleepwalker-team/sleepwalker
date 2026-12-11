"""Per-call normalization along a chosen tensor dimension."""

from collections.abc import Sequence

import torch
from jaxtyping import Float

from sleepwalker.models.preprocessors.Preprocessor import Preprocessor


class NormalizeAlongDim(Preprocessor):
    """Normalize by mean and variance along one tensor dimension.

    Args:
        dim: Dimension along which mean and variance are computed.
    """

    def __init__(self, dim: int = 0, channels: Sequence[int] | None = None) -> None:
        super().__init__(channels=channels)
        self.dim = dim

    def update_selected(self, data:torch.Tensor) -> None:
        """No-op warmup hook because this preprocessor is stateless."""

    def requires_warmup(self) -> bool:
        """Return whether this preprocessor requires warmup."""
        return False

    def transform_selected(self, data: Float[torch.Tensor, " *shape"]) -> Float[torch.Tensor, " *shape"]:
        """Normalize a tensor along the configured dimension."""
        return (data - data.mean(dim=self.dim, keepdim=True)) / (data.var(dim=self.dim, keepdim=True).sqrt() + 1e-6)

