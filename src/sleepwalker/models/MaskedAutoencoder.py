from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from einops import rearrange
from jaxtyping import Float, Int

from sleepwalker.models.preprocessors.Normalize import Normalize
from sleepwalker.models.preprocessors.WindowedSpectrogram import WindowedSpectrogram
from sleepwalker.models.utils import SinusoidalPositionalEncoding


class MaskedAutoencoder(nn.Module):

    def __init__(
        self,
        *,
        token_size: int = 300,
        window_size: int = 100,
        window_step_size: int = 50,
        enc_heads: int = 8,
        enc_depth: int = 8,
        enc_dim: int = 256,
        enc_dropout: float = 0.1,
        enc_mlp_ratio: int = 4,
        dec_heads: int = 4,
        dec_depth: int = 4,
        dec_dim: int = 128,
        dec_dropout: float = 0.1,
        dec_mlp_ratio: int = 4,
        mask_fraction: float = 0.5,
        groups: Mapping[str, Any] | None = None,
        normalize: bool = False,
    ) -> None:
        super().__init__()

        if not groups:
            groups = {'FEAT' : []}

        if normalize:
            self.preprocessors = nn.ModuleDict({
                modality:
                nn.ModuleList([
                    WindowedSpectrogram(hop_length=window_step_size, win_length=window_size, token_length=token_size),
                    Normalize(stat_dims=(1,3))  # pyright: ignore[reportArgumentType]
                ])
                for modality in groups.keys()
            })
        else:
            self.preprocessors = nn.ModuleDict({
                modality:
                nn.ModuleList([
                    WindowedSpectrogram(hop_length=window_step_size, win_length=window_size, token_length=token_size),
                ])
                for modality in groups.keys()
            })

        self.token_size = token_size
        self.window_size = window_size
        self.window_step_size = window_step_size
        self.mask_fraction = mask_fraction
        self.normalize = normalize

        self.enc_heads = enc_heads
        self.enc_depth = enc_depth
        self.enc_dim = enc_dim
        self.enc_dropout = enc_dropout
        self.enc_mlp_ratio = enc_mlp_ratio
        self.dec_heads = dec_heads
        self.dec_depth = dec_depth
        self.dec_dim = dec_dim
        self.dec_dropout = dec_dropout
        self.dec_mlp_ratio = dec_mlp_ratio

        # Project inputs into unified transformer embedding space (and project back, later)
        F = self.window_size//2 + 1
        self.input_projection = nn.ModuleDict({modality: nn.Linear(F, self.enc_dim) for modality in groups})
        self.output_projection = nn.ModuleDict({modality: nn.Linear(self.dec_dim, F) for modality in groups})

        # Define positional encodings
        self.encoder_positional_encoding = SinusoidalPositionalEncoding(dim=self.enc_dim)
        self.decoder_positional_encoding = SinusoidalPositionalEncoding(dim=self.dec_dim)

        # Define transformer encoder and decoder pipelines
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.enc_dim,
            nhead=self.enc_heads,
            dim_feedforward=int(self.enc_dim * self.enc_mlp_ratio),
            dropout=self.enc_dropout,
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=self.enc_depth, enable_nested_tensor=False)
        self.encoder_norm = nn.LayerNorm(enc_dim)

        dec_layer = nn.TransformerEncoderLayer(
            d_model=self.dec_dim,
            nhead=self.dec_heads,
            dim_feedforward=int(self.dec_dim * self.dec_mlp_ratio),
            dropout=self.dec_dropout,
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=self.dec_depth, enable_nested_tensor=False)
        self.decoder_norm = nn.LayerNorm(dec_dim)
        self.enc_to_dec_projection = nn.Linear(self.enc_dim, self.dec_dim)

        # Define tokens
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.dec_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def apply_preprocessors(self, x: torch.Tensor, modality: str, up: int | None = None) -> torch.Tensor:
        steps = self.preprocessors[modality]
        up = len(steps) if up is None else up  # pyright: ignore[reportArgumentType]
        if up < 0 or up > len(steps):  # pyright: ignore[reportArgumentType]
            raise ValueError(f"up must be between 0 and {len(steps)}, got {up}.")  # pyright: ignore[reportArgumentType]
        for p in steps[:up]:
            x = p(x)
        return x

    def input_spec(self) -> tuple[()]:
        return ()

    def get_hyperparameters(self) -> dict[str, Any]:
        return {
            'token_size': self.token_size,
            'window_size': self.window_size,
            'window_step_size': self.window_step_size,
            'mask_fraction': self.mask_fraction,
            'enc_heads': self.enc_heads,
            'enc_depth': self.enc_depth,
            'enc_dim': self.enc_dim,
            'enc_dropout': self.enc_dropout,
            'enc_mlp_ratio': self.enc_mlp_ratio,
            'dec_heads': self.dec_heads,
            'dec_depth': self.dec_depth,
            'dec_dim': self.dec_dim,
            'dec_dropout': self.dec_dropout,
            'dec_mlp_ratio': self.dec_mlp_ratio,
            'normalize': self.normalize,
        }

    # TODO: At the moment, we concatenate the channel dimension to the batch dimension, meaning we cut out different timesteps per channel
    def random_mask(self, B: int, N: int, device: torch.device | str) -> tuple[Int[torch.Tensor, "batch kept"], Int[torch.Tensor, "batch masked"]]:
        rand_indices = torch.stack([torch.randperm(N) for _ in range(B)], 0).to(device)
        to_keep = int((1-self.mask_fraction)*N)
        ids_keep = rand_indices[:, :to_keep]
        ids_discard = rand_indices[:, to_keep:]

        return ids_keep, ids_discard

    def feature_dim(self) -> int:
        # TODO: Correct?
        return self.window_size//2 + 1

    def embed(self, x: Float[torch.Tensor, "batch freq tokens channels"], modality: str) -> Float[torch.Tensor, "batch tokens width channels"]:
        return self.encode(x, modality)

    def encode(self, x: Float[torch.Tensor, "batch freq tokens channels"], modality: str) -> Float[torch.Tensor, "batch tokens width channels"]:
        # Project into transformer space
        B, _, N, D = x.shape
        x = rearrange(x, 'B F N D -> (B D) N F')
        x = self.input_projection[modality](x)
        x = x + self.encoder_positional_encoding.pe[1:N+1].unsqueeze(0)

        z = self.encoder(x)
        z = self.encoder_norm(z)
        return rearrange(z, '(B D) N F -> B N F D', D=D, B=B)

    def forward(self, x: Float[torch.Tensor, "batch freq tokens channels"], modality: str) -> tuple[Float[torch.Tensor, "batch freq tokens channels"], Float[torch.Tensor, "batch 1 tokens channels"]]:
        return self.reconstruct(x, modality)

    def reconstruct(self, x: Float[torch.Tensor, "batch freq tokens channels"], modality: str) -> tuple[Float[torch.Tensor, "batch freq tokens channels"], Float[torch.Tensor, "batch 1 tokens channels"]]:
        # Project into transformer space
        B, _, N, D = x.shape
        x = rearrange(x, 'B F N D -> (B D) N F')
        x = self.input_projection[modality](x)
        x = x + self.encoder_positional_encoding.pe[1:N+1].unsqueeze(0)

        # Apply masking (one mask per batch item, shared across channels)
        ids_keep, ids_discard = self.random_mask(B, N, x.device)
        ids_keep_bd = ids_keep.repeat_interleave(D, dim=0)
        ids_discard_bd = ids_discard.repeat_interleave(D, dim=0)
        _B = torch.arange(B*D)[:, None] # Indexing helper
        x = x[_B, ids_keep_bd]

        # Create mask (for later)
        _Bb = torch.arange(B)[:, None]
        mask = torch.zeros((B, N)).to(x.device)
        mask[_Bb, ids_discard] = 1

        z = self.encoder(x)
        z = self.encoder_norm(z)
        dec_keep = self.enc_to_dec_projection(z)

        # Create full tokens again, filling dropped-out tokens with masking token
        dec_tokens = torch.zeros(B*D, N, self.dec_dim).to(z.device)
        dec_tokens[_B, ids_keep_bd] = dec_keep
        dec_tokens[_B, ids_discard_bd] = self.mask_token.expand(B*D, ids_discard_bd.shape[-1], -1)

        dec_tokens = self.decoder_positional_encoding(dec_tokens)
        dec_tokens = self.decoder(dec_tokens)
        dec_tokens = self.decoder_norm(dec_tokens)

        # This projection can be channel-specific. For now, we have just one
        dec_tokens = rearrange(dec_tokens, '(B D) N dec_dim -> B N D dec_dim', B=B, D=D)
        patches = self.output_projection[modality](dec_tokens)
        patches = rearrange(patches, 'B N D F -> B F N D')
        mask = mask.unsqueeze(1).unsqueeze(-1).expand(B, 1, N, D)

        return patches, mask
