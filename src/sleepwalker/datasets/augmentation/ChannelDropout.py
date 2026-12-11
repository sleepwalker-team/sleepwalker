import torch
from jaxtyping import Float


class ChannelDropout:
    """Randomly set entire channels to zero with probability ``p``.

    Each channel of each sample is drawn on its own. The number of channels
    stays the same, because the model expects all of them.

    Args:
        p: Probability that a given channel is dropped.
    """

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch time channels"]:
        keep = torch.rand(x.shape[0], 1, x.shape[2], device=x.device) >= self.p
        return x * keep
