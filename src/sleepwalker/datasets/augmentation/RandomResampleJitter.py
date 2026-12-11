import torch
from jaxtyping import Float, Int


def interpolate(x: Float[torch.Tensor, "batch time channels"], position: Float[torch.Tensor, "batch time"]) -> Float[torch.Tensor, "batch time channels"]:
    """Read ``x`` at fractional time positions."""
    before = position.floor().long().clamp(0, x.shape[1] - 2)
    weight = (position - before)[..., None].to(x.dtype)
    index = before[..., None].expand(-1, -1, x.shape[2])
    return torch.lerp(x.gather(1, index), x.gather(1, index + 1), weight)


class RandomResampleJitter:
    """Jitter timing by resampling the timeline by a random factor and back.

    The augmentation is applied with probability ``p``. When applied, the
    series is resampled to a length scaled by ``alpha`` and then interpolated
    back to the original number of samples, introducing a mild temporal warp.

    Args:
        p: Probability that the augmentation is applied to the sample.
        scale: Maximum relative resampling factor. ``alpha`` is sampled from
            ``[1 - scale, 1 + scale]``.
    """

    def __init__(self, p: float = 0.5, scale: float = 0.1) -> None:
        self.p = p
        self.scale = scale

    def __call__(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch time channels"]:
        batch, length, channels = x.shape
        alpha = torch.rand(batch, 1, device=x.device) * 2 * self.scale + 1 - self.scale
        warped = self.resample(x, (length * alpha).long().clamp(min=2))
        applied = torch.rand(batch, 1, 1, device=x.device) < self.p
        return torch.where(applied, warped, x)

    def resample(self, x: Float[torch.Tensor, "batch time channels"], new_length: Int[torch.Tensor, "batch 1"]) -> Float[torch.Tensor, "batch time channels"]:
        """Interpolate each window to its new length and back."""
        length = x.shape[1]
        # Where each output sample lies between two samples of the resampled window.
        position = torch.arange(length, device=x.device, dtype=torch.float64) * (new_length - 1) / (length - 1)
        before = torch.minimum(position.floor(), new_length - 2)
        # Where those two samples lie in the original window.
        step = (length - 1) / (new_length - 1)
        return torch.lerp(
            interpolate(x, before * step),
            interpolate(x, (before + 1) * step),
            (position - before)[..., None].to(x.dtype),
        )
