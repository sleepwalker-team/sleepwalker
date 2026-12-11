"""Running mean/variance normalization preprocessor."""

from collections.abc import Sequence

import torch
from jaxtyping import Float

from sleepwalker.models.preprocessors.Preprocessor import Preprocessor


class Normalize(Preprocessor):
    def __init__(self, channels: list[int] | None = None, stat_dims: Sequence[int] | None = None) -> None:
        """
        Normalize features using running mean and variance estimates.
        The implementation maintains incremental statistics during warmup and then
        standardizes later inputs using those estimates.

        """
        super().__init__(channels=channels)

        self.register_buffer("mean", None)
        self.register_buffer("M2", None)
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))
        self.stat_dims = stat_dims

    def reduction_dims(self, ndim: int) -> tuple[int, ...]:
        if self.stat_dims is None:
            return (0,)
        stat = {d % ndim for d in self.stat_dims}
        return tuple(d for d in range(ndim) if d not in stat)

    def expand_for_broadcast(self, t: torch.Tensor, ndim: int) -> torch.Tensor:
        """Reshape t from stat_dims shape to ndim-dimensional shape with 1s at reduce dims."""
        if self.stat_dims is None:
            return t  # trailing dims right-align correctly without reshaping
        shape = [1] * ndim
        for i, d in enumerate(sorted(d % ndim for d in self.stat_dims)):
            shape[d] = t.shape[i]
        return t.reshape(shape)

    def update_selected(self, data: torch.Tensor) -> None:
        """Update running mean and second-moment statistics from one batch."""
        reduce_dims = self.reduction_dims(data.dim())
        batch_count = 1
        for d in reduce_dims:
            batch_count *= data.shape[d]

        batch_mean = data.mean(dim=reduce_dims)
        batch_M2 = ((data - data.mean(dim=reduce_dims, keepdim=True)) ** 2).sum(dim=reduce_dims)

        if self.mean is None:
            self.mean = batch_mean
            self.M2 = batch_M2
            self.count = self.count.new_tensor(batch_count)
        else:
            delta = batch_mean - self.mean
            total_count = self.count.item() + batch_count

            new_mean = self.mean + delta * batch_count / total_count
            new_M2 = self.M2 + batch_M2 + delta**2 * self.count * batch_count / total_count

            self.mean.copy_(new_mean)
            self.M2.copy_(new_M2)
            self.count = self.count.new_tensor(total_count)

    def requires_warmup(self) -> bool:
        """Return whether this preprocessor requires warmup."""
        return True

    def transform_selected(self, data: Float[torch.Tensor, " *shape"]) -> Float[torch.Tensor, " *shape"]:
        """Normalize a tensor using the accumulated running statistics."""
        if self.mean is not None and self.M2 is not None and self.count > 1:
            var = self.M2 / (self.count - 1)
            mean = self.expand_for_broadcast(self.mean, data.dim())
            std = self.expand_for_broadcast(var.sqrt(), data.dim())
            data = (data - mean) / (std + 1e-6)
        return data
