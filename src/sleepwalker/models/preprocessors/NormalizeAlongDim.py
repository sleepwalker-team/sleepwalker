"""Per-call normalization along a chosen tensor dimension."""

import torch

from sleepwalker.models.preprocessors.Preprocessor import Preprocessor


class NormalizeAlongDim(Preprocessor):
    """Normalize by mean and variance along one tensor dimension.

    Args:
        dim: Dimension along which mean and variance are computed.
    """

    def __init__(self, dim: int = 0, channels=None) -> None:  # noqa: ANN001
        super().__init__(channels=channels)
        self.dim = dim

    def update_selected(self, data:torch.Tensor) -> None:
        """No-op warmup hook because this preprocessor is stateless."""

    def requires_warmup(self) -> bool:
        """Return whether this preprocessor requires warmup."""
        return False

    def transform_selected(self, data: torch.Tensor) -> torch.Tensor:
        """Normalize a tensor along the configured dimension."""
        return (data - data.mean(dim=self.dim, keepdim=True)) / (data.var(dim=self.dim, keepdim=True).sqrt() + 1e-6)

