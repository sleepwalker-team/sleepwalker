"""Exchangeable probability composition with task-specific correction heads."""

from copy import deepcopy
from typing import Any

import torch
from jaxtyping import Float
from torch import nn

from sleepwalker.models.BaseModel import BaseModel, ClassifierModel


class ProbabilityCompositionModel(BaseModel, ClassifierModel):
    """Compose experts using the paper's simultaneous probability corrections.

    For each task v, return z_v + r_v(concat(q_u aligned to v, u != v)).
    Native logits remain the reference and each task owns its correction head.

    Construction receives tensor shapes and ready-to-use resamplers. Package
    loading, timestamps, and dataset construction belong to deployment.composition.
    """

    def __init__(self, *, experts: dict[str, nn.Module], input_shapes: dict[str, Any], native_lengths: dict[str, int], outputs: dict[str, Any], output_resamplers: dict[str, Any], resamplers: dict[str, Any], regime: str, context_init_std: float = 0.005) -> None:
        super().__init__()
        if regime not in {"frozen", "task-local", "joint"}:
            raise ValueError("regime must be frozen, task-local, or joint.")
        if len(experts) < 2 or any(set(mapping) != set(experts) for mapping in (input_shapes, native_lengths, outputs, output_resamplers, resamplers)):
            raise ValueError("Probability composition requires at least two experts and matching input/output keys.")
        if context_init_std < 0:
            raise ValueError("context_init_std must be non-negative.")
        self.regime = regime
        self.expert_names = list(experts)
        self.experts = torch.nn.ModuleDict(experts)
        self.input_shapes = dict(input_shapes)
        self.native_lengths = dict(native_lengths)
        self.outputs = deepcopy(outputs)
        self.output_resamplers = torch.nn.ModuleDict(output_resamplers)
        self.resamplers = torch.nn.ModuleDict({target: torch.nn.ModuleDict(sources) for target, sources in resamplers.items()})
        self.correction_heads = torch.nn.ModuleDict()
        for target in self.expert_names:
            if set(resamplers[target]) != set(experts) - {target}:
                raise ValueError(f"Expert '{target}' requires one resampler per other expert.")
            context_dim = sum(len(outputs[source]["classes"]) for source in self.expert_names if source != target)
            head = torch.nn.Linear(context_dim, len(outputs[target]["classes"]))
            with torch.no_grad():
                head.weight.normal_(mean=0, std=context_init_std)
                head.bias.zero_()
            self.correction_heads[target] = head
        if self.regime == "frozen":
            self.experts.requires_grad_(False)
            self.experts.eval()

    def train(self, mode: bool = True) -> "ProbabilityCompositionModel":
        super().train(mode)
        if self.regime == "frozen":
            self.experts.eval()
        return self

    def input_spec(self) -> tuple:  # pyright: ignore[reportIncompatibleMethodOverride]
        return self.input_shapes, {"layout": "mapping", "inputs": list(self.expert_names)}

    def compute(self, x: dict[str, Float[torch.Tensor, "batch _ _ _"]]) -> dict[str, Float[torch.Tensor, "batch _ _"]]:  # pyright: ignore[reportIncompatibleMethodOverride]
        if set(x) != set(self.expert_names):
            raise ValueError(f"Probability composition expected inputs {self.expert_names}, got {sorted(x)}.")
        logits, probabilities = {}, {}
        for name, expert in self.experts.items():
            values = x[name]
            if tuple(values.shape[1:]) != tuple(self.input_shapes[name][1:]):
                raise ValueError(f"Expert '{name}' expected input {self.input_shapes[name]}, got {tuple(values.shape)}.")
            batch, calls = values.shape[:2]
            native = expert(values.reshape(batch * calls, *values.shape[2:]))
            expected = (batch * calls, self.native_lengths[name], len(self.outputs[name]["classes"]))
            if tuple(native.shape) != expected:
                raise ValueError(f"Expert '{name}' returned logits shaped {tuple(native.shape)}, expected {expected}.")
            native = native.reshape(batch, calls * self.native_lengths[name], expected[-1])
            logits[name] = self.output_resamplers[name](native)
            probability = native.softmax(dim=-1)
            probabilities[name] = probability if self.regime == "joint" else probability.detach()
        return {
            target: logits[target] + self.correction_heads[target](torch.cat([
                self.resamplers[target][source](probabilities[source]) for source in self.expert_names if source != target
            ], dim=-1))
            for target in self.expert_names
        }

    def communication_scalars(self) -> int:
        return sum(output["sequence_len"] * sum(len(self.outputs[source]["classes"]) for source in self.expert_names if source != target) for target, output in self.outputs.items())
