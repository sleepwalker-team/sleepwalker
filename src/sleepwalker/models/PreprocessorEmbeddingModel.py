"""An explicit preprocessing pipeline that produces one feature vector per row."""

from typing import Any

import torch
from jaxtyping import Float
from torch import nn

from sleepwalker.models.BaseModel import BaseModel, EmbeddingModel


class PreprocessorEmbeddingModel(BaseModel, EmbeddingModel):
    def __init__(self, *, ts_len: int, n_channels: int, embedding_dim: int, preprocessors: list[nn.Module] | None = None, input_channels: list[str] | None = None, sampling_frequency: float | None = None) -> None:
        super().__init__(preprocessors)
        self.ts_len = int(ts_len)
        self.n_channels = int(n_channels)
        self.embedding_dim = int(embedding_dim)
        self.input_channels = input_channels
        self.sampling_frequency = sampling_frequency
        if min(self.ts_len, self.n_channels, self.embedding_dim) < 1:
            raise ValueError("Input and feature dimensions must be positive.")

    def encode(self, x: Float[torch.Tensor, "batch ..."]) -> Float[torch.Tensor, "batch features"]:
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != self.embedding_dim or not torch.isfinite(x).all():
            raise ValueError(f"The configured pipeline must return [B, {self.embedding_dim}]; configure pooling/flattening explicitly.")
        return x

    def feature_dim(self) -> int:
        return self.embedding_dim

    def input_spec(self) -> tuple[tuple[int, ...], dict[str, Any]]:
        meta = {"layout": "BTC", "ts_len": self.ts_len, "n_channels": self.n_channels}
        if self.input_channels is not None:
            meta["input_channels"] = list(self.input_channels)
        if self.sampling_frequency is not None:
            meta["sampling_frequency"] = float(self.sampling_frequency)
        return (1, self.ts_len, self.n_channels), meta

    def compute(self, x: Float[torch.Tensor, "batch ..."]) -> Float[torch.Tensor, "batch features"]:
        return self.encode(x)
