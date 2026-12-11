"""Execute model contracts over a common prediction envelope.

The dataset template is the executable input contract; output_contract records
ordered classes and the physical interval represented by each prediction.
Composition schedules native calls and aligns their probabilities in time.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from sleepwalker.contract import validate_output_contract
from sleepwalker.datasets.Basedataset import BaseDataset
from sleepwalker.datasets.PairedDataset import PairedDataset
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.deployment.package import PackagedModel
from sleepwalker.models.ProbabilityCompositionModel import ProbabilityCompositionModel


def time_delta(value: str) -> pd.Timedelta:
    return value if isinstance(value, pd.Timedelta) else pd.to_timedelta(value)


class TimeSeriesResampler(torch.nn.Module):
    """Align regular intervals using nearest centers or overlap-weighted means.

    Memory scales with prediction counts, independent of timestamp precision.
    """

    indices: torch.Tensor

    def __init__(self, source: tuple[int, int, int], target: tuple[int, int, int]) -> None:
        """Both timelines are given as ``(start, step, count)`` in nanoseconds."""
        super().__init__()
        source_start, source_step, source_count = source
        target_start, target_step, target_count = target
        if min(source_step, source_count, target_step, target_count) <= 0:
            raise ValueError("Prediction steps and counts must be positive.")
        offset = target_start - source_start
        if offset < 0 or offset + target_step * target_count > source_step * source_count:
            raise ValueError("Source predictions do not cover the required receiver timeline.")
        self.nearest = source_step >= target_step
        self.ratio = target_step / source_step
        if self.nearest:
            indices = (2 * offset + (2 * torch.arange(target_count) + 1) * target_step) // (2 * source_step)
            fractions = torch.empty(0)
        else:
            boundaries = offset + torch.arange(target_count + 1) * target_step
            indices = boundaries // source_step
            fractions = (boundaries % source_step).to(torch.float64) / source_step
        self.register_buffer("indices", indices.long(), persistent=False)
        self.register_buffer("fractions", fractions, persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.nearest:
            return values.index_select(1, self.indices)
        integral = torch.cat([values.new_zeros(values.shape[0], 1, values.shape[2]), values.cumsum(dim=1, dtype=torch.float64)], dim=1)
        boundaries = integral.index_select(1, self.indices)
        boundaries = boundaries + values.index_select(1, self.indices.clamp_max(values.shape[1] - 1)) * self.fractions[None, :, None]
        return (boundaries.diff(dim=1) / self.ratio).to(values.dtype)


def compose_experts(*, packages: dict[str, PackagedModel | str | Path], output_contract: dict[str, Any], dataset: BaseDataset, regime: str, context_init_std: float = 0.005, take_ownership: bool = False) -> PackagedModel:
    """Compose packaged experts under their native input and output contracts.

    Each output uses classes, sequence_len, step, and offset. The dataset
    supplies the anchor stride; expert packages supply native input preparation.
    In-memory packages require take_ownership=True: their modules become owned
    by this composition and freezing/training changes them. Pass paths to load
    independent modules, or explicitly deepcopy a package before transferring it.
    """
    if not take_ownership and any(isinstance(value, PackagedModel) for value in packages.values()):
        raise ValueError("In-memory experts require take_ownership=True; use paths for independent models.")
    validate_output_contract(output_contract)
    if output_contract["type"] != "multitask":
        raise ValueError("Composition requires a multitask output contract.")
    outputs = deepcopy(output_contract["tasks"])
    if set(packages) != set(outputs) or len(packages) < 2:
        raise ValueError("Composition requires at least two packages with matching output keys.")
    loaded = {name: PackagedModel.load(value) if isinstance(value, (str, Path)) else value for name, value in packages.items()}
    native = {}
    output_grids = {}
    for name, package in loaded.items():
        if not isinstance(package, PackagedModel) or package.task != name:
            raise ValueError(f"Expert '{name}' must be a package with the same task name.")
        contract = package.output_contract
        if contract is None or contract.get("type") != "single-head-multiclass":
            raise ValueError("Each composition expert must expose one single-head multiclass task.")
        validate_output_contract(contract)
        if contract["classes"] != outputs[name]["classes"]:
            raise ValueError(f"Expert '{name}' changes class order in the composed output.")
        native[name] = contract
        output_grids[name] = (int(time_delta(outputs[name]["offset"]).value), int(time_delta(outputs[name]["step"]).value), outputs[name]["sequence_len"])

    required_start = min(start for start, step, count in output_grids.values())
    required_end = max(start + step * count for start, step, count in output_grids.values())
    input_offsets, timelines, output_resamplers = {}, {}, {}
    for name, contract in native.items():
        output = outputs[name]
        native_step = int(time_delta(contract["step"]).value)
        output_step = int(time_delta(output["step"]).value)
        native_span = contract["sequence_len"] * native_step
        output_span = output["sequence_len"] * output_step
        offset = int(time_delta(output["offset"]).value)
        if native_step == output_step and contract["sequence_len"] >= output["sequence_len"]:
            anchor = offset - ((contract["sequence_len"] - output["sequence_len"]) // 2) * native_step
        else:
            if (output_span - native_span) % 2:
                raise ValueError("Centered expert alignment must resolve to whole nanoseconds.")
            anchor = offset + (output_span - native_span) // 2
        first_call = (required_start - anchor) // native_span
        last_call = -((anchor - required_end) // native_span) - 1
        call_starts = [anchor + call * native_span for call in range(first_call, last_call + 1)]
        input_offsets[name] = [start - int(time_delta(contract["offset"]).value) for start in call_starts]
        timelines[name] = (call_starts[0], native_step, len(call_starts) * contract["sequence_len"])
        output_resamplers[name] = TimeSeriesResampler(timelines[name], output_grids[name])

    resamplers = {
        target: {source: TimeSeriesResampler(timelines[source], grid) for source in loaded if source != target}
        for target, grid in output_grids.items()
    }
    inputs: dict[str, UnlabelledDataset] = {}
    for name, package in loaded.items():
        if isinstance(package.dataset, PairedDataset):
            raise ValueError(f"Package '{name}' is itself a composition and cannot be composed again.")
        inputs[name] = package.dataset.clone()
    paired = PairedDataset(inputs, base=dataset, input_offsets=input_offsets)
    model = ProbabilityCompositionModel(
        experts={name: package.model for name, package in loaded.items()},
        input_shapes=paired.input_spec(),
        native_lengths={name: contract["sequence_len"] for name, contract in native.items()},
        outputs={name: {"classes": list(output["classes"]), "sequence_len": output["sequence_len"]} for name, output in outputs.items()},
        output_resamplers=output_resamplers, resamplers=resamplers, regime=regime, context_init_std=context_init_std,
    )
    return PackagedModel(name="composition", model=model, dataset=paired.to_unlabelled(), output_contract=output_contract)
