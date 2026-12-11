"""Trainable classification head over sliding encoder windows."""

from typing import Any

import torch
from jaxtyping import Float

from sleepwalker.models.BaseModel import BaseModel, ClassifierModel, EmbeddingModel


class WindowClassifierModel(BaseModel, EmbeddingModel, ClassifierModel):
    """Concatenate native-window embeddings and train a linear or MLP head."""

    def __init__(self, *, encoder: BaseModel, classes: list[str], ts_len: int, sequence_len: int = 1, embedding_stride_samples: int | None = None, freeze_encoder: bool = True, head: str = "linear", hidden_dim: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        if not isinstance(encoder, BaseModel) or not isinstance(encoder, EmbeddingModel):
            raise TypeError("encoder must be an embedding-capable BaseModel.")
        self.encoder = encoder
        self.freeze_encoder = bool(freeze_encoder)
        self.classes = list(classes)
        self.sequence_len = int(sequence_len)
        self.ts_len = int(ts_len)
        shape, self.input_meta = encoder.input_spec()
        self.native_window_samples, self.n_channels = shape[1:]
        self.embedding_stride_samples = self.native_window_samples if embedding_stride_samples is None else int(embedding_stride_samples)
        if self.native_window_samples < 1 or self.embedding_stride_samples < 1:
            raise ValueError("Native embedding window and stride must be positive.")
        if self.ts_len < self.native_window_samples:
            raise ValueError(f"Outer input has {self.ts_len} samples but encoder requires {self.native_window_samples}.")
        remainder = (self.ts_len - self.native_window_samples) % self.embedding_stride_samples
        if remainder != 0:
            raise ValueError("Outer input must contain an exact number of native embedding windows at embedding_stride.")
        if self.sequence_len < 1 or len(self.classes) == 0:
            raise ValueError("sequence_len and classes must be non-empty.")

        self.n_embedding_windows = 1 + (self.ts_len - self.native_window_samples) // self.embedding_stride_samples
        self.encoder_feature_dim = int(self.encoder.feature_dim())
        self.stacked_feature_dim = self.n_embedding_windows * self.encoder_feature_dim
        output_dim = self.sequence_len * len(self.classes)
        if head == "linear":
            self.head = torch.nn.Linear(self.stacked_feature_dim, output_dim)
        elif head == "mlp":
            self.head = torch.nn.Sequential(
                torch.nn.Linear(self.stacked_feature_dim, int(hidden_dim)),
                torch.nn.ReLU(),
                torch.nn.Dropout(float(dropout)),
                torch.nn.Linear(int(hidden_dim), output_dim),
            )
        else:
            raise ValueError("head must be 'linear' or 'mlp'.")

        if self.freeze_encoder:
            self.encoder.requires_grad_(requires_grad=False)
            self.encoder.eval()

    def train(self, mode: bool = True) -> "WindowClassifierModel":
        """Keep a frozen encoder deterministic while training its task head."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch features"]:
        if tuple(x.shape[1:]) != (self.ts_len, self.n_channels):
            raise ValueError(f"Expected input shaped [B, {self.ts_len}, {self.n_channels}], got {tuple(x.shape)}.")
        windows = x.unfold(1, self.native_window_samples, self.embedding_stride_samples)
        windows = windows.permute(0, 1, 3, 2).contiguous()
        batch_size, n_windows = windows.shape[:2]
        encoder_input = windows.reshape(batch_size * n_windows, self.native_window_samples, self.n_channels)
        if self.freeze_encoder:
            with torch.no_grad():
                embeddings = self.encoder.features(encoder_input)
        else:
            embeddings = self.encoder.features(encoder_input)
        if tuple(embeddings.shape) != (batch_size * n_windows, self.encoder_feature_dim):
            raise ValueError(f"Encoder returned embeddings shaped {tuple(embeddings.shape)}, expected {(batch_size * n_windows, self.encoder_feature_dim)}.")
        return embeddings.reshape(batch_size, self.stacked_feature_dim)

    def feature_dim(self) -> int:
        return self.stacked_feature_dim

    def input_spec(self) -> tuple[tuple[int, ...], dict[str, Any]]:
        return (1, self.ts_len, self.n_channels), {**self.input_meta, "ts_len": self.ts_len}

    def compute(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch steps classes"]:
        features = self.encode(x)
        return self.head(features).view(features.shape[0], self.sequence_len, len(self.classes))
