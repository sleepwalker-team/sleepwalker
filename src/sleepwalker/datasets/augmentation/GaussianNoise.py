import math

import torch
from jaxtyping import Float


class GaussianNoise:
    """Add Gaussian noise directly in the time domain.

    Adds ``mu + sqrt(sigma) * N(0, 1)`` to every sample. Note that ``sigma`` is
    a variance-like parameter: the standard deviation of the added noise is
    ``sqrt(sigma)``.

    Args:
        mu: Mean of the added noise.
        sigma: Variance-like scale of the added noise; the noise standard
            deviation is ``sqrt(sigma)``.
    """

    def __init__(self, mu: int = 0, sigma: float = 0.1) -> None:
        self.mu = mu
        self.sigma = sigma

    def __call__(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch time channels"]:
        return x + self.mu + math.sqrt(self.sigma) * torch.randn_like(x)
