from __future__ import annotations

import math

import pandas as pd
import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import nn

from sleepwalker.models.BaseModel import BaseModel, ClassifierModel, EmbeddingModel
from sleepwalker.models.preprocessors.Normalize import Normalize
from sleepwalker.models.preprocessors.Spectrogram import Spectrogram


class SinusoidalPositionalEncoding(nn.Module):
    """Add sinusoidal positional encodings to a sequence tensor (paper eq. 9)."""
    def __init__(self, dim: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1).float()

        num_timescales = (dim + 1) // 2
        div_term = torch.exp(torch.arange(0, num_timescales).float() * (-2 * math.log(10000.0) / dim))
        angle_rates = position * div_term

        pe[:, 0::2] = torch.sin(angle_rates[:, : dim // 2 + dim % 2])
        pe[:, 1::2] = torch.cos(angle_rates[:, : dim // 2])

        self.register_buffer("pe", pe)

    def forward(self, x: Float[torch.Tensor, "batch tokens width"]) -> Float[torch.Tensor, "batch tokens width"]:
        return x + self.pe[: x.size(1)].unsqueeze(0)

class AttentionPooling(nn.Module):
    """Attention-weighted pooling over the sequence dimension, initialised N(0, 0.1) as in the original code."""
    def __init__(self, dim: int, attn_size: int) -> None:
        super().__init__()
        self.Wa = nn.Parameter(torch.empty(dim, attn_size))
        self.ba = nn.Parameter(torch.empty(attn_size))
        self.ae = nn.Parameter(torch.empty(attn_size))
        for parameter in (self.Wa, self.ba, self.ae):
            nn.init.normal_(parameter, std=0.1)

    def forward(self, x: Float[torch.Tensor, "batch tokens width"]) -> tuple[Float[torch.Tensor, "batch width"], Float[torch.Tensor, "batch tokens"]]:
        a_t = torch.tanh(x @ self.Wa + self.ba)
        e_t = a_t @ self.ae
        alpha = torch.softmax(e_t, dim=1)
        out = torch.sum(x * alpha.unsqueeze(-1), dim=1)
        return out, alpha

class EncoderLayer(nn.Module):
    """Post-norm transformer layer as in the original code.

    Dropout acts on the attention weights and on the layer output after the
    second LayerNorm, LayerNorm eps is 1e-8, and the linear layers use Glorot
    weights with zero biases. ``attention_out_proj`` adds the output
    projection W_Z of the paper's eq. 3, which the original code lacks.
    """
    def __init__(self, dim: int, num_heads: int, d_ff: int, dropout: float, attention_out_proj: bool) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dropout_rate = dropout
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim) if attention_out_proj else None
        self.norm1 = nn.LayerNorm(dim, eps=1e-8)
        self.ff1 = nn.Linear(dim, d_ff)
        self.ff2 = nn.Linear(d_ff, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-8)
        self.dropout = nn.Dropout(dropout)
        for layer in (self.query, self.key, self.value, self.out_proj, self.ff1, self.ff2):
            if layer is not None:
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: Float[torch.Tensor, "batch tokens width"]) -> Float[torch.Tensor, "batch tokens width"]:
        query, key, value = (rearrange(projection(x), "batch tokens (heads width) -> batch heads tokens width", heads=self.num_heads) for projection in (self.query, self.key, self.value))
        attended = F.scaled_dot_product_attention(query, key, value, dropout_p=self.dropout_rate if self.training else 0.0)
        attended = rearrange(attended, "batch heads tokens width -> batch tokens (heads width)")
        if self.out_proj is not None:
            attended = self.out_proj(attended)
        x = self.norm1(x + attended)
        x = self.norm2(x + self.ff2(torch.relu(self.ff1(x))))
        return self.dropout(x)

class TransformerBlock(nn.Module):
    """Stack of encoder layers with optional attention pooling.

    ``input_scaling`` multiplies the input by sqrt(input_dim) before the
    positional encoding, as the original code does (not in the paper's eq. 8).
    """
    def __init__(
        self,
        *,
        input_dim: int,
        max_len: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        dropout: float,
        use_attention_pooling: bool = False,
        attn_size: int | None = None,
        attention_out_proj: bool = True,
        input_scaling: bool = False,
    ) -> None:
        super().__init__()

        self.use_attention_pooling = use_attention_pooling
        self.input_scaling = input_scaling
        self.pos_enc = SinusoidalPositionalEncoding(input_dim, max_len=max_len)
        self.transformer = nn.Sequential(*[EncoderLayer(input_dim, num_heads, d_ff, dropout, attention_out_proj) for _ in range(num_layers)])

        self.attn_pool = None
        if use_attention_pooling:
            if attn_size is None:
                raise ValueError("attn_size must be set when use_attention_pooling=True")
            self.attn_pool = AttentionPooling(input_dim, attn_size)

    def forward(self, x: Float[torch.Tensor, "batch tokens width"]) -> Float[torch.Tensor, "batch tokens width"] | tuple[Float[torch.Tensor, "batch width"], Float[torch.Tensor, "batch tokens"]]:
        if self.input_scaling:
            x = x * math.sqrt(x.shape[-1])
        x = self.pos_enc(x)
        x = self.transformer(x)
        if self.attn_pool is not None:
            x, alpha = self.attn_pool(x)
            return x, alpha
        return x

class SleepTransformer(BaseModel, EmbeddingModel, ClassifierModel):
    """SleepTransformer model.

    Paper: SleepTransformer: Automatic Sleep Staging With Interpretability and Uncertainty Quantification by Phan et al. in IEEE TRANSACTIONS ON BIOMEDICAL ENGINEERING, 2022
    Code: https://github.com/pquochuy/SleepTransformer

    Model size for one channel: 3,833,989 parameters with the attention output projection (paper eq. 3),
    3,701,893 without it (original code)

    Expected performance (sleep-edf-78) in the paper, Table I:
    - Trained from scratch:            accuracy 81.4, macro F1 0.743, Cohen's kappa 0.743
    - Initialised with the SHHS model: accuracy 84.9, macro F1 0.788, Cohen's kappa 0.789
    """
    def __init__(
        self,
        *,
        ts_len: int | None = None,
        sampling_frequency: int = 100,
        classes: list[str] | None = None,         # class names (C)
        n_channels: int,           # input channels (from dataset)
        ndim: int = 128,             # spectral bins (F)
        frame_seq_len: int = 29,     # T (frames per epoch)
        epoch_seq_len: int = 21,     # L (epochs per input)
        epoch_len: str = "30s",
        frame_window: str = "2s",
        frame_hop: str = "1s",
        frm_d_ff: int = 1024,
        frm_num_blocks: int = 4,
        frm_num_heads: int = 8,
        frm_attention_dropout: float = 0.1,
        frm_attention_size: int = 64,
        seq_d_ff: int = 1024,
        seq_num_blocks: int = 4,
        seq_num_heads: int = 8,
        seq_attention_dropout: float = 0.1,
        fc_hidden_size: int = 1024,
        fc_dropout: float = 0.1,
        sequence_len: int = 1,
        attention_out_proj: bool = True,
        input_scaling: bool = False,
    ) -> None:
        """Construct the SleepTransformer architecture.

        Args:
            classes: Optional output class names. When omitted, the classifier
                head is disabled and the model acts as a feature extractor.
            n_channels: Number of input channels.
            ndim: Number of spectral bins after the spectrogram front-end.
            frame_seq_len: Number of frames per epoch for the first transformer.
            ts_len: Optional input length in samples; it must equal ``epoch_seq_len`` epochs.
            epoch_seq_len: Number of epochs per input window for the second
                transformer.
            sampling_frequency: Raw signal sampling frequency in Hz.
            epoch_len: Duration of one sleep-staging epoch.
            frame_window: Spectrogram frame duration within each epoch.
            frame_hop: Spectrogram frame step within each epoch.
            frm_d_ff: Feed-forward size in the frame transformer.
            frm_num_blocks: Number of frame-transformer layers.
            frm_num_heads: Attention heads for the frame transformer.
            frm_attention_dropout: Dropout in the frame transformer.
            frm_attention_size: Attention-pooling hidden size.
            seq_d_ff: Feed-forward size in the sequence transformer.
            seq_num_blocks: Number of sequence-transformer layers.
            seq_num_heads: Attention heads for the sequence transformer.
            seq_attention_dropout: Dropout in the sequence transformer.
            fc_hidden_size: Hidden size of the classifier MLP.
            fc_dropout: Dropout in the classifier MLP.
            sequence_len: Number of center-aligned epochs to return.
            attention_out_proj: Attention output projection (paper eq. 3; not in the original code).
            input_scaling: Scale the input by sqrt(d) (original code; not in the paper).
        """
        self.sampling_frequency = float(sampling_frequency)
        self.epoch_len_samples = int(round(pd.to_timedelta(epoch_len).total_seconds() * self.sampling_frequency))
        frame_window_samples = int(round(pd.to_timedelta(frame_window).total_seconds() * self.sampling_frequency))
        frame_hop_samples = int(round(pd.to_timedelta(frame_hop).total_seconds() * self.sampling_frequency))
        expected_frame_seq_len = 1 + (self.epoch_len_samples - frame_window_samples) // frame_hop_samples
        if expected_frame_seq_len != frame_seq_len:
            raise ValueError(f"frame_seq_len={frame_seq_len} does not match epoch_len={epoch_len}, frame_window={frame_window}, and frame_hop={frame_hop}; expected {expected_frame_seq_len} frames.")
        spec = [
            Spectrogram(
                n_fft=2 * ndim,
                hop_length=frame_hop_samples,
                win_length=frame_window_samples,
                epoch_len_samples=self.epoch_len_samples,
                center=False,
                drop_dc=True,
                preserve_epochs=True,
                log_scale="db",
            ),
            Normalize(stat_dims=[2, 4]),
        ]
        super().__init__(preprocessors=spec)
        self.classes = list(classes) if classes is not None else None

        self.ndim = ndim
        self.n_channels = n_channels
        self.nchannel = n_channels
        self.nclass = len(self.classes) if self.classes is not None else 0
        self.frame_seq_len = frame_seq_len
        self.epoch_seq_len = epoch_seq_len
        self.sequence_len = int(sequence_len)
        if self.sequence_len < 1:
            raise ValueError("sequence_len must be at least 1.")
        if self.sequence_len > self.epoch_seq_len:
            raise ValueError(f"sequence_len={self.sequence_len} exceeds epoch_seq_len={self.epoch_seq_len}.")
        expected_ts_len = self.epoch_seq_len * self.epoch_len_samples
        if ts_len is not None and ts_len != expected_ts_len:
            raise ValueError(f"SleepTransformer expects epoch_seq_len * epoch_len = {expected_ts_len} samples, got ts_len={ts_len}.")
        self.ts_len = expected_ts_len

        self.stft_n_fft = 2 * self.ndim
        self.stft_hop_length = frame_hop_samples
        self.frm_input_dim = self.ndim * self.nchannel

        if self.frm_input_dim % frm_num_heads != 0:
            new_frm_num_heads = 0
            for i in range(frm_num_heads, 0, -1):
                if self.frm_input_dim % i == 0:
                    new_frm_num_heads = i
                    break
            frm_num_heads = new_frm_num_heads

        self.epoch_transformer = TransformerBlock(
            input_dim=self.frm_input_dim,
            max_len=frame_seq_len,
            num_layers=frm_num_blocks,
            num_heads=frm_num_heads,
            d_ff=frm_d_ff,
            dropout=frm_attention_dropout,
            use_attention_pooling=True,
            attn_size=frm_attention_size,
            attention_out_proj=attention_out_proj,
            input_scaling=input_scaling,
        )

        self.sequence_transformer = TransformerBlock(
            input_dim=self.frm_input_dim,
            max_len=epoch_seq_len,
            num_layers=seq_num_blocks,
            num_heads=seq_num_heads,
            d_ff=seq_d_ff,
            dropout=seq_attention_dropout,
            use_attention_pooling=False,
            attention_out_proj=attention_out_proj,
            input_scaling=input_scaling,
        )

        self._feature_dim = self.sequence_len * self.frm_input_dim
        if self.classes is not None:
            self.fc = nn.Sequential(
                nn.Linear(self.frm_input_dim, fc_hidden_size),
                nn.ReLU(),
                nn.Dropout(fc_dropout),
                nn.Linear(fc_hidden_size, fc_hidden_size),
                nn.ReLU(),
                nn.Dropout(fc_dropout),
                nn.Linear(fc_hidden_size, len(self.classes)),
            )
            # Glorot for weights and biases, as TensorFlow's get_variable initialises the original fc layers.
            for layer in self.fc:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    bound = math.sqrt(3 / layer.out_features)
                    nn.init.uniform_(layer.bias, -bound, bound)
        else:
            self.fc = None

    def encode(self, x: Float[torch.Tensor, "batch epochs freq frames channels"]) -> Float[torch.Tensor, "batch features"]:
        """Compute SleepTransformer features from spectrogram inputs."""
        if x.ndim != 5:
            raise ValueError(f"Expected spectrograms shaped [B, L, F, T, C], got {tuple(x.shape)}.")
        B, L, F, T, D = x.shape
        expected_shape = (self.epoch_seq_len, self.ndim, self.frame_seq_len, self.n_channels)
        if (L, F, T, D) != expected_shape:
            raise ValueError(f"Expected spectrogram dimensions {expected_shape} ([L, F, T, C]), got {(L, F, T, D)}.")
        x_ep = rearrange(x, "batch epochs freq frames channels -> (batch epochs) frames (freq channels)")
        x_ep, _ = self.epoch_transformer(x_ep)
        x_ep = x_ep.view(B, L, -1)
        x_seq = self.sequence_transformer(x_ep)

        sequence_start = (self.epoch_seq_len - self.sequence_len) // 2
        return x_seq[:, sequence_start:sequence_start + self.sequence_len].reshape(B, -1)

    def feature_dim(self) -> int:
        """Return the dimensionality of the produced feature vector."""
        return self._feature_dim

    def input_spec(self) -> tuple[tuple[int, ...], dict[str, int | str]]:
        """Describe the raw BTC input shape expected by ``forward``."""
        return (
            (1, self.ts_len, self.n_channels),
            {"layout": "BTC", "ts_len": self.ts_len, "n_channels": self.n_channels},
        )

    def compute(self, x: Float[torch.Tensor, "batch epochs freq frames channels"]) -> Float[torch.Tensor, "batch steps classes"]:
        features = self.encode(x)
        if self.fc is None or self.classes is None:
            raise ValueError("SleepTransformer classification requires classes to be set.")
        expected = self.sequence_len * self.frm_input_dim
        if features.ndim != 2 or features.shape[-1] != expected:
            raise ValueError(f"Expected SleepTransformer embeddings shaped [B, {expected}], got {tuple(features.shape)}.")
        return self.fc(features.view(features.shape[0], self.sequence_len, self.frm_input_dim))

