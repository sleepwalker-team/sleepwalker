"""Classification head on the concatenated features of one or more encoders."""

from collections.abc import Iterable, Sequence
from typing import Any

import torch
from einops import rearrange
from jaxtyping import Float

from sleepwalker.models.BaseModel import BaseModel, ClassifierModel, EmbeddingModel


class EncoderClassifier(BaseModel, ClassifierModel):
    """Head on the concatenated ``features()`` of its encoders, e.g. MiniRocket: the given layers, then a linear output layer.

    The window may hold several epochs, such as the predicted one and its neighbours. The encoders see one epoch at a
    time, and the head gets the features of all epochs side by side. The dataset's ``offset_left`` and ``offset_right``
    choose the epochs, and the output contract's ``offset`` says which of them is predicted.

    Args:
        encoders: ``EmbeddingModel``s; each gets the same [B, T, C] epochs. Their own ``ts_len`` is the length of one epoch.
        ts_len: Number of samples per window, filled in from the data config; a multiple of the encoders' ``ts_len``.
        n_channels: Number of input channels, filled in from the data config.
        classes: Output classes, filled in from the data config.
        sequence_len: Number of predictions per window, filled in from the output contract.
        layers: Layers before the output layer, e.g. a BatchNorm, hidden layers and activations; empty gives a plain
            linear head. The encoders' features come on different scales, so the layers usually start with a
            normalization. Lazy layers, such as ``torch.nn.LazyLinear``, are sized from the encoders' features.
    """

    def __init__(self, *, encoders: list[EmbeddingModel], ts_len: int, n_channels: int, classes: list[str], sequence_len: int = 1, layers: Sequence[torch.nn.Module] = ()) -> None:
        super().__init__()
        modules: list[Any] = list(encoders)
        self.encoders: Any = torch.nn.ModuleList(modules)
        self.ts_len = int(ts_len)
        self.n_channels = int(n_channels)
        self.classes = list(classes)
        self.sequence_len = int(sequence_len)
        epoch_lengths = {encoder.input_spec()[0][1] for encoder in encoders}
        if len(epoch_lengths) != 1:
            raise ValueError(f"All encoders must take epochs of the same length, got {sorted(epoch_lengths)} samples.")
        self.epoch_samples = epoch_lengths.pop()
        if self.ts_len % self.epoch_samples:
            raise ValueError(f"The window of {self.ts_len} samples is not a whole number of epochs of {self.epoch_samples} samples.")
        n_features = self.ts_len // self.epoch_samples * sum(encoder.feature_dim() for encoder in encoders)
        if not all(isinstance(layer, torch.nn.Module) for layer in layers):
            raise ValueError(f"layers must be torch layers, got {layers!r}.")
        body = torch.nn.Sequential(*layers)
        # one batch gives lazy layers their sizes before the optimizer sees them, and the output layer its input width;
        # in eval mode it leaves BatchNorm's statistics alone
        body.eval()
        with torch.no_grad():
            width = body(torch.zeros(1, n_features)).shape[1]
        body.train()
        self.head = torch.nn.Sequential(*body, torch.nn.Linear(width, self.sequence_len * len(self.classes)))

    def warmup_preprocessor(self, data_loader: Iterable[dict[str, Any] | None], device: str) -> "EncoderClassifier":
        """Let every encoder fit itself (e.g. MiniRocket's biases) on the windows' epochs before training. The trainer calls this."""
        self.to(device)
        for encoder in self.encoders:
            if hasattr(encoder, "warmup_preprocessor"):
                epochs = ({"data": self.split_epochs(batch["data"])} for batch in data_loader if batch is not None)
                encoder.warmup_preprocessor(epochs, device)
        return self

    def split_epochs(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch_epochs epoch_time channels"]:
        """Cut each window into its epochs, in order, and stack them along the batch axis."""
        return rearrange(x, "batch (epochs time) channels -> (batch epochs) time channels", time=self.epoch_samples)

    def input_spec(self) -> tuple[tuple[int, ...], dict[str, Any]]:
        return (1, self.ts_len, self.n_channels), {"layout": "BTC", "ts_len": self.ts_len, "n_channels": self.n_channels}

    def compute(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch steps classes"]:
        with torch.no_grad():  # the encoders stay frozen; only the head is trained
            epochs = self.split_epochs(x)
            features = torch.cat([encoder.features(epochs) for encoder in self.encoders], dim=1)
        # each window's epochs side by side
        features = rearrange(features, "(batch epochs) features -> batch (epochs features)", batch=len(x))
        return rearrange(self.head(features), "batch (steps classes) -> batch steps classes", classes=len(self.classes))
