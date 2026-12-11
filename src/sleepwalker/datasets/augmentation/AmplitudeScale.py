import torch
from jaxtyping import Float


class AmplitudeScale:
    """Scale each sample by a random factor.

    Multiplies every sample by its own factor drawn from ``[min, max]``. The
    same factor is applied to all channels and time steps of a sample.

    Args:
        min: Lower bound of the sampled scale factor.
        max: Upper bound of the sampled scale factor.
    """

    def __init__(self, min: float = 1.0, max: float = 1.1) -> None:  # noqa: A002
        self.min = min
        self.max = max

    def __call__(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch time channels"]:
        factor = torch.rand(len(x), 1, 1, device=x.device) * (self.max - self.min) + self.min
        return x * factor
