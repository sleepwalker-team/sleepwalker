import torch
from jaxtyping import Float


class ChannelShift:
    """Randomly shift individual channels left or right in time.

    Each channel is shifted with probability ``p_shift`` by a length drawn from
    a Poisson distribution with mean ``p_shift_len`` (capped at half the window
    length). The vacated samples are filled according to ``fill``.

    Args:
        p_left: Probability of shifting left rather than right, in ``(0, 1)``.
        fill: How to fill the vacated samples: ``"closest"`` repeats the nearest
            edge value, ``"zeros"`` fills with ``0.0``.
        p_shift_len: Mean of the Poisson distribution from which the shift
            length (in samples) is drawn. Must be positive.
        p_shift: Probability that a given channel is shifted at all, in
            ``(0, 1)``.
    """

    def __init__(self, p_left: float = 0.5, fill: str = 'closest', p_shift_len: int = 5, p_shift: float = 0.5) -> None:
        if not 0 < p_left < 1:
            raise ValueError("p_left must be in (0,1)")
        if not 0 < p_shift < 1:
            raise ValueError("p_shift must be in (0,1)")
        if p_shift_len <= 0:
            raise ValueError("p_shift_len must be > 0")
        if fill not in {"closest", "zeros"}:
            raise ValueError(f"fill must be closest or zeros, got {fill}.")
        self.p_left = p_left
        self.fill = fill
        self.p_shift = p_shift
        self.p_shift_len = p_shift_len

    def __call__(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch time channels"]:
        batch, length, channels = x.shape
        shape = (batch, 1, channels)
        amount = torch.poisson(torch.full(shape, float(self.p_shift_len), device=x.device)).long().clamp(max=length // 2)
        shifted = torch.rand(shape, device=x.device) < self.p_shift
        left = torch.rand(shape, device=x.device) < self.p_left
        shift = amount * shifted * torch.where(left, -1, 1)

        source = torch.arange(length, device=x.device)[None, :, None] - shift
        out = x.gather(1, source.clamp(0, length - 1))
        if self.fill == "zeros":
            out = out * ((source >= 0) & (source < length))
        return out
