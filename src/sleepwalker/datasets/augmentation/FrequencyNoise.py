import torch
from jaxtyping import Float


class FrequencyNoise:
    """Add Gaussian noise to the signal in the frequency domain.

    Transforms each window with a real FFT, adds independent Gaussian noise to
    both the real and imaginary components, and transforms back to the time
    domain. This perturbs the spectral content rather than the raw samples.

    Args:
        mean: Mean of the Gaussian noise added to each spectral component.
        std: Standard deviation of the Gaussian noise added to each spectral
            component.
    """

    def __init__(self, mean: float = 0.0, std: float = 0.1) -> None:
        self.mean = mean
        self.std = std

    def __call__(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch time channels"]:
        spectrum = torch.fft.rfft(x, dim=1)
        real = torch.randn_like(spectrum.real) * self.std + self.mean
        imaginary = torch.randn_like(spectrum.imag) * self.std + self.mean
        return torch.fft.irfft(spectrum + torch.complex(real, imaginary), n=x.shape[1], dim=1)
