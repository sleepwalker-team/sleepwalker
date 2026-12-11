"""Base model and model capability interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

import torch
from jaxtyping import Float
from torch import nn


class EmbeddingModel(ABC):
    """Capability for models that expose one embedding vector per sample. List it after ``BaseModel``, which supplies the inherited members below."""

    preprocessors: nn.ModuleList

    @abstractmethod
    def apply_preprocessors(self, x: torch.Tensor | dict[str, torch.Tensor], up: int | None = None) -> Any:
        ...

    @abstractmethod
    def input_spec(self) -> tuple[tuple[int, ...], dict[str, Any]]:
        ...

    def features(self, x: torch.Tensor) -> Float[torch.Tensor, "batch features"]:
        """Apply preprocessors and return embeddings."""
        return self.encode(self.apply_preprocessors(x))

    @abstractmethod
    def encode(self, x: Float[torch.Tensor, "batch ..."]) -> Float[torch.Tensor, "batch features"]:
        """Return embeddings for an already-preprocessed tensor."""
        ...

    @abstractmethod
    def feature_dim(self) -> int:
        ...


class ClassifierModel:
    """Marker for models whose normal ``nn.Module`` output is classification logits."""


class BaseModel(nn.Module):
    """Apply model preprocessors before one model-specific computation."""

    preprocessors: nn.ModuleList

    def __init__(self, preprocessors: Iterable[nn.Module] | None = None) -> None:
        super().__init__()
        self.preprocessors = nn.ModuleList([] if preprocessors is None else list(preprocessors))

    def apply_preprocessors(self, x: torch.Tensor | dict[str, torch.Tensor], up: int | None = None) -> Any:
        up = len(self.preprocessors) if up is None else up
        if up < 0 or up > len(self.preprocessors):
            raise ValueError(f"up must be between 0 and {len(self.preprocessors)}, got {up}.")
        for step in self.preprocessors[:up]:
            x = step(x)
        return x

    def forward(self, x: torch.Tensor | dict[str, torch.Tensor]) -> Any:
        """Apply preprocessors exactly once and execute the model."""
        return self.compute(self.apply_preprocessors(x))

    def compute(self, x: Any) -> Any:
        """Execute the model on an already-preprocessed tensor."""
        raise NotImplementedError(f"{self.__class__.__name__} must implement compute().")

    def input_spec(self) -> tuple[tuple[int, ...], dict[str, Any]]:  # pragma: no cover - abstract
        """Describe the positional input shape expected by ``forward``.

        Returns:
            A tuple ``(shape, meta)`` where ``shape`` is directly usable as a
            torchinfo-style input shape and ``meta`` carries semantic details
            such as layout and channel/time dimensions.

        Notes:
            ``shape`` should include the batch dimension and must describe what
            :meth:`forward` actually expects, which may differ from the raw
            dataset window when a model-specific adaptation is applied before
            feature extraction.

            ``meta`` should normally include at least:
            - ``layout``: tensor axis convention such as ``"BTC"``
            - ``ts_len``: time-axis length expected by the model
            - ``n_channels``: effective number of input channels
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement input_spec() before it can be packaged."
        )
