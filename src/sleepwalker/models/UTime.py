"""Configurable U-Time style models for classification and sequence output."""

import math

import pandas as pd
import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import nn

from sleepwalker.models.BaseModel import BaseModel, ClassifierModel, EmbeddingModel


class ChannelWiseNormalization(nn.Module):
    """Normalize each channel independently across the time axis."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_channels))
        self.beta = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: Float[torch.Tensor, "batch channels time"]) -> Float[torch.Tensor, "batch channels time"]:
        # x has shape (batch_size, num_channels, time_steps)
        mean = x.mean(dim=2, keepdim=True)
        var = x.var(dim=2, keepdim=True, unbiased=False)
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma.view(1, -1, 1) * x_normalized + self.beta.view(1, -1, 1)

class Conv1dLayerNorm(nn.Module):
    """Apply ``LayerNorm`` to a ``Conv1d`` tensor by permuting dimensions."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)

    def forward(self, x: Float[torch.Tensor, "batch channels time"]) -> Float[torch.Tensor, "batch channels time"]:
        # Permute to [batch_size, length, channels] for LayerNorm
        x = x.permute(0, 2, 1)
        x = self.layer_norm(x)
        # Permute back to [batch_size, channels, length]
        return x.permute(0, 2, 1)

class DepthwiseSeparableConv1d(nn.Module):
    """Implement a depthwise-separable 1D convolution."""

    def __init__(self, in_channels: int, out_channels: int, *, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = True) -> None:
        super().__init__()

        # Depthwise convolution: one filter per input channel
        self.depthwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias
        )

        # Pointwise (1x1) convolution: mixes channels
        self.pointwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=bias
        )

    def forward(self, x: Float[torch.Tensor, "batch in_channels time"]) -> Float[torch.Tensor, "batch out_channels out_time"]:
        x = self.depthwise(x)
        return self.pointwise(x)

class ConvBlock(nn.Module):
    """Stack two 1D convolutions with optional normalization and dropout."""

    def __init__(self, in_channels: int, out_channels: int, *, activation: str, norm: str, dropout_p: float, kernel_size: int, conv: str) -> None:
        super().__init__()
        if activation == "relu":
            self.act = nn.ReLU()
        elif activation == "elu":
            self.act = nn.ELU()

        if norm == "batch":
            self.norm1 = nn.BatchNorm1d(out_channels)
            self.norm2 = nn.BatchNorm1d(out_channels)
        elif norm == "channel":
            self.norm1 = ChannelWiseNormalization(out_channels)
            self.norm2 = ChannelWiseNormalization(out_channels)
        elif norm == "layer":
            self.norm1 = Conv1dLayerNorm(out_channels)
            self.norm2 = Conv1dLayerNorm(out_channels)
        else:
            self.norm1 = None
            self.norm2 = None

        if dropout_p is not None and 0 < dropout_p < 1.0:
            self.dropout = nn.Dropout1d(p=dropout_p)
        else:
            self.dropout = None

        # Note: For (reasonable) kernel_sizes we use padding=kernel_size//2, because then the length of the time series is exactly reconstructed.
        # For example, given a 1x5x6600 input, this recreates a 1x?x6600 output before applying the mean and FC layers.
        # This is a purely empirical observation for a few different network configurations. Different values for padding are possible (and might be beneficial, dunno tbh).
        if conv == "depthwise":
            self.conv1 = DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size//2)
            self.conv2 = DepthwiseSeparableConv1d(out_channels, out_channels, kernel_size=kernel_size, padding=kernel_size//2)
        else:
            self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size//2)
            self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=kernel_size//2)

    def forward(self, x: Float[torch.Tensor, "batch in_channels time"]) -> Float[torch.Tensor, "batch out_channels out_time"]:
        x = self.conv1(x)
        if self.norm1:
            x = self.norm1(x)
        x = self.act(x)

        x = self.conv2(x)
        if self.norm2:
            x = self.norm2(x)
        x = self.act(x)

        if self.dropout:
            x = self.dropout(x)

        return x

class Encoder(nn.Module):
    """Encode a sequence while storing skip connections for the decoder."""

    def __init__(self, in_channels: int, n_channels: list[int], *, maxpool: list[int], activation: str, norm: str, dropout_p: float, kernel_size: list[int], conv: str) -> None:
        super().__init__()
        layers = []
        self.pools = []

        for i in range(len(n_channels)-1):
            if conv == "depthwise-first" and i == 0:
                layers.append(ConvBlock(n_channels[i], n_channels[i+1], activation=activation, norm=norm, dropout_p=dropout_p, kernel_size=kernel_size[i], conv="depthwise"))
            else:
                layers.append(ConvBlock(n_channels[i], n_channels[i+1], activation=activation, norm=norm, dropout_p=dropout_p, kernel_size=kernel_size[i], conv=conv))
            self.pools.append(nn.MaxPool1d(maxpool[i]))

        self.enc_blocks = nn.ModuleList(layers)

    def forward(self, x: Float[torch.Tensor, "batch channels time"]) -> tuple[Float[torch.Tensor, "batch width tokens"], list[Float[torch.Tensor, "batch _ _"]]]:
        connections = []
        for block, pool in zip(self.enc_blocks, self.pools):
            x = block(x)
            connections.append(x)
            x = pool(x)
            if x.shape[-1] < 1:
                raise ValueError("Encoder output is empty after pooling. Reduce the pooling size or number of layers.")
        return x, connections

class Decoder(nn.Module):
    """Decode bottleneck features back to the input resolution."""

    def __init__(self, n_channels: list[int], *, upsample: list[int], activation: str, norm: str, dropout_p: float, kernel_size: list[int], conv: str) -> None:
        super().__init__()
        self.upsample = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        rev_kernel_size = list(reversed(kernel_size))
        rev_n_channels = list(reversed(n_channels))
        rev_upsample = list(reversed(upsample))

        for i in range(len(rev_n_channels) - 1):
            self.upsample.append(torch.nn.Upsample(scale_factor=rev_upsample[i], mode="nearest"))

            if conv == "depthwise-first" and i == (len(rev_n_channels) - 2):
                self.dec_blocks.append(ConvBlock(2*rev_n_channels[i], rev_n_channels[i+1], activation=activation, norm=norm, dropout_p=dropout_p, kernel_size=rev_kernel_size[i], conv="depthwise"))
            else:
                self.dec_blocks.append(ConvBlock(2*rev_n_channels[i], rev_n_channels[i+1], activation=activation, norm=norm, dropout_p=dropout_p, kernel_size=rev_kernel_size[i], conv=conv))

    def forward(self, x: Float[torch.Tensor, "batch width tokens"], connections: list[Float[torch.Tensor, "batch _ _"]]) -> Float[torch.Tensor, "batch out_channels time"]:
        connections = list(reversed(connections))

        for upsample, dec_block, conn in zip(self.upsample, self.dec_blocks, connections):
            x = upsample(x)
            output_size = conn.size(2)

            if x.size(2) != output_size:
                diff = output_size - x.size(2)
                x = F.pad(x, (0, diff))  # Apply zero padding to the end of the dimension

            x = torch.cat([x, conn], dim=1)
            x = dec_block(x)

        return x

class UTime(BaseModel, EmbeddingModel, ClassifierModel):
    """Build a configurable U-Time style model.

    This implementation supports both pooled classification and per-epoch
    sequence output depending on whether ``epoch_len`` is configured. Current
    training scripts use it as a flexible architecture family rather than as a
    strict reproduction of a single published configuration.

    Args:
        ts_len: Expected input length in samples.
        n_channels: Number of input channels in each window.
        sampling_frequency: Sampling interval such as ``"10ms"`` or a numeric
            sampling frequency in Hz.
        classes: Optional class labels. When omitted, the model exposes
            features only.
        activation: Activation used inside convolution blocks.
        norm: Normalization mode for convolution blocks.
        channel: Base channel count or explicit per-layer channel sizes.
        n_layers: Number of encoder/decoder levels when ``channel`` is not
            passed as a list.
        maxpool: Pooling factor per level or a scalar repeated across levels.
        dropout_p: Dropout probability for convolution blocks.
        kernel: Kernel size per level or a scalar repeated across levels.
        mlp_size: Output feature size for pooled classification mode.
        conv: Convolution implementation variant.
        epoch_len: Duration pooled into each sequence output. This is the
            per-step prediction resolution, not the input-window duration or
            complete labelled target span. Sequence mode covers
            ``sequence_len * epoch_len`` centered within the decoded input.
    """
    def __init__(self,  # noqa: C901
        *,
        ts_len: int,
        n_channels: int,
        sampling_frequency: int | str,
        classes: list[str] | None = None,
        activation: str = "relu",
        norm: str = "channel",
        channel: int | list[int] = 32,
        n_layers: int | None = None,
        maxpool: int | list[int] = 4,
        dropout_p: float = 0.2,
        kernel: int | list[int] = 5,
        mlp_size: int = 32,
        conv: str = "regular",
        epoch_len: str | None = None,
        preprocessors: list[nn.Module] | None = None,
        sequence_len: int = 1,
        ) -> None:
        super().__init__(preprocessors=preprocessors)

        self.classes = list(classes) if classes is not None else None
        self.ts_len = ts_len
        self.n_channels = n_channels
        self.fs = pd.to_timedelta(1.0 / float(sampling_frequency), unit="s") if isinstance(sampling_frequency, (int, float)) else pd.to_timedelta(sampling_frequency)
        self.mlp_size = mlp_size
        self.sequence_len = int(sequence_len)
        if self.sequence_len < 1:
            raise ValueError("sequence_len must be at least 1.")
        if activation not in {"relu", "elu"}:
            raise ValueError(f"Unknown activation: {activation}")
        if norm not in {"batch", "channel", "layer", None}:
            raise ValueError(f"Unknown normalization mode: {norm}")
        if conv not in {"regular", "depthwise", "depthwise-first"}:
            raise ValueError(f"Unknown convolution mode: {conv}")

        if isinstance(channel, list):
            if n_layers is not None and n_layers != len(channel):
                raise ValueError(f"n_layers={n_layers} does not match the {len(channel)} configured channel levels.")
            n_layers = len(channel)
        elif n_layers is None:
            n_layers = 4

        if isinstance(maxpool, int):
            maxpool = [maxpool for _ in range(n_layers)]

        if isinstance(kernel, int):
            kernel = [kernel for _ in range(n_layers)]

        if isinstance(channel, int):
            channel = [channel * 2 ** i for i in range(n_layers)]

        if len(kernel) != len(maxpool) or len(kernel) != len(channel):
            raise ValueError(f"UTime requires one kernel and pooling factor per channel level, got channels={len(channel)}, kernels={len(kernel)}, pools={len(maxpool)}.")

        channel = [self.n_channels] + channel

        self.epoch_len_str = epoch_len
        if self.epoch_len_str is not None:
            self.epoch_len_s = pd.to_timedelta(self.epoch_len_str).total_seconds()
            samples_per_epoch = self.epoch_len_s / self.fs.total_seconds()
            rounded_samples = round(samples_per_epoch)
            if samples_per_epoch <= 0 or not math.isclose(samples_per_epoch, rounded_samples, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"epoch_len={epoch_len} does not contain an integer number of samples at interval {self.fs}.")
            self.samples_per_epoch = int(rounded_samples)
            self.avg_pool = nn.AvgPool1d(kernel_size=self.samples_per_epoch, stride=self.samples_per_epoch)
        else:
            self.epoch_len_s = None
            self.samples_per_epoch = None

        # TODO ADD dilation size
        self.encoder = Encoder(self.n_channels, channel, maxpool=maxpool, activation=activation, norm=norm, dropout_p=dropout_p, kernel_size=kernel, conv=conv)
        self.bottleneck = ConvBlock(channel[-1], channel[-1], activation=activation, norm=norm, dropout_p=dropout_p, kernel_size=kernel[-1], conv="depthwise" if conv == "depthwise" else "regular")
        self.decoder = Decoder(channel, upsample=maxpool, activation=activation, norm=norm, dropout_p=dropout_p, kernel_size=kernel, conv=conv)

        if self.epoch_len_s is None:
            if self.classes is not None:
                self.fc = nn.Linear(mlp_size, self.sequence_len * len(self.classes))
            else:
                self.fc = None
            self.final_conv = nn.Conv1d(channel[0], mlp_size, kernel_size=1)
            self._feature_dim = mlp_size
        else:
            self.final_conv = nn.Conv1d(channel[0], mlp_size, kernel_size=1)
            self.fc = nn.Linear(mlp_size, len(self.classes)) if self.classes is not None else None
            output_samples = self.sequence_len * self.samples_per_epoch
            if self.ts_len is not None and output_samples > self.ts_len:
                raise ValueError(f"sequence_len={self.sequence_len} and epoch_len={epoch_len} require {output_samples} samples, but ts_len={self.ts_len}.")
            self._feature_dim = self.sequence_len * mlp_size

    def encode(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch features"]:
        """Compute pooled or sequence-aligned features from raw windows.

        Args:
            x: Input tensor shaped ``[batch, time, channels]``.

        Returns:
            A pooled feature tensor for classification mode or a flattened
            sequence representation when ``epoch_len`` is configured. In
            sequence mode, each output averages one ``epoch_len`` interval and
            the complete output span is centered in the input context.

        Raises:
            ValueError: If the time axis cannot be segmented into epochs.
        """
        B, T, D = x.shape
        if D != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} input channels, got {D}.")
        x = x.swapaxes(1, 2)

        x, connections = self.encoder(x)
        bottleneck_embeddings = self.bottleneck(x)
        x = self.decoder(bottleneck_embeddings, connections)
        x = self.final_conv(x)

        if self.samples_per_epoch is not None:
            output_samples = self.sequence_len * self.samples_per_epoch
            if output_samples > x.shape[-1]:
                raise ValueError(f"UTime needs {output_samples} decoded samples for sequence output, but produced {x.shape[-1]}.")
            start = (x.shape[-1] - output_samples) // 2
            x = x[..., start:start + output_samples]
            x = self.avg_pool(x)
            x = rearrange(x, "batch features steps -> batch (steps features)")
        else:
            x = x.mean(dim=2)
        return x

    def feature_dim(self) -> int:
        """Return the feature size exposed by :meth:`encode`."""
        return self._feature_dim

    def input_spec(self) -> tuple[tuple[int, ...], dict[str, int | str]]:
        """Describe the raw BTC input shape expected by ``forward``."""
        return (
            (1, self.ts_len, self.n_channels),
            {"layout": "BTC", "ts_len": self.ts_len, "n_channels": self.n_channels},
        )

    def compute(self, x: Float[torch.Tensor, "batch time channels"]) -> Float[torch.Tensor, "batch steps classes"]:
        features = self.encode(x)
        if self.classes is None:
            raise ValueError("UTime classification requires classes to be set.")
        if self.samples_per_epoch is not None:
            expected = self.sequence_len * self.mlp_size
            if features.ndim != 2 or features.shape[-1] != expected:
                raise ValueError(f"Expected UTime embeddings shaped [B, {expected}], got {tuple(features.shape)}.")
            if self.fc is None:
                raise ValueError("UTime classification requires classes to be set.")
            return self.fc(features.view(features.shape[0], self.sequence_len, self.mlp_size))
        if self.fc is None:
            raise ValueError("UTime classification requires classes to be set.")
        if features.ndim != 2 or features.shape[-1] != self.mlp_size:
            raise ValueError(f"Expected UTime embeddings shaped [B, {self.mlp_size}], got {tuple(features.shape)}.")
        return self.fc(features).view(features.shape[0], self.sequence_len, len(self.classes))
