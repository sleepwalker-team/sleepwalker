import torch
from jaxtyping import Float


class RandomPolarityFlip:
    """Randomly flip the sign of individual channels.

    The augmentation is applied to a sample with probability ``p``; when
    applied, each channel is independently negated with probability
    ``flip_p``.

    Args:
        p: Probability that the augmentation is applied to the sample at all.
        flip_p: Probability that each individual channel is flipped.
    """

    def __init__(self, p: float = 0.5, flip_p: float = 0.1) -> None:
        self.p = p
        self.flip_p = flip_p

    def __call__(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch time channels"]:
        applied = torch.rand(len(x), 1, 1, device=x.device) < self.p
        flipped = torch.rand(x.shape[0], 1, x.shape[2], device=x.device) < self.flip_p
        return torch.where(applied & flipped, -x, x)
