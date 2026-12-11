"""Turn annotation timelines into training and evaluation targets.

prepare_target is the only public entry point. It reads the output contract,
so labels and predictions always describe the same time intervals. Ambiguous
windows are rejected rather than force-assigned; configuration errors raise.
"""

import random
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from jaxtyping import Bool, Float


def passes_filters(target: pd.DataFrame, filters: list[dict[str, Any]] | None) -> bool:
    """Return whether a target window satisfies all configured filters.

    `filters` is a list of dicts with:
    - `columns`: label columns inspected together
    - `percentage`: threshold in `[0, 1]`
    - `mode`:
      - `"min"` keeps the sample only if the fraction of timesteps where any
        of `columns` is active is at least `percentage`
      - `"max"` keeps the sample only if that fraction is at most
        `percentage`

    Examples
    --------
    Require at least 50% sleep:
    `{"columns": ["n1", "n2", "n3", "rem"], "percentage": 0.5, "mode": "min"}`

    Reject windows with any artifact or movement:
    `{"columns": ["artifact", "movement"], "percentage": 0.0, "mode": "max"}`
    """
    if filters is None:
        return True

    for spec in filters:
        value = float(target.reindex(columns=list(spec["columns"]), fill_value=0).any(axis=1).mean())
        threshold = float(spec.get("percentage", 0.0))
        if threshold < 0.0:
            raise ValueError("Threshold cannot be negative.")
        mode = spec.get("mode", "max")

        if mode == "min":
            if value < threshold:
                return False
        elif mode == "max":
            if value > threshold:
                return False
        else:
            raise ValueError(f"Unknown filter mode '{mode}'.")

    return True


def build_multiclass_sequence(target: pd.DataFrame, target_classes: Sequence[str], percentage: float, sequence_len: int, soft_boundaries: bool = False) -> Float[torch.Tensor, "steps classes"] | None:
    """Split one target window into contiguous categorical sequence steps."""
    if sequence_len < 1:
        raise ValueError("sequence_len must be at least 1.")
    if len(target) % sequence_len != 0:
        raise ValueError(f"Target length {len(target)} is not divisible by sequence_len={sequence_len}.")

    target_classes = list(target_classes)
    if len(target_classes) == 0:
        raise ValueError("target_classes must not be empty.")

    step_len = len(target) // sequence_len
    present_classes = [label for label in target_classes if label in target.columns]
    fallback_classes = [label for label in target_classes if label not in target.columns]
    values = target.reindex(columns=present_classes, fill_value=0).to_numpy(copy=False).reshape(sequence_len, step_len, len(present_classes))
    sequence_target = np.zeros((sequence_len, len(target_classes)), dtype=np.float32)

    if soft_boundaries:
        activity = values > 0
        if np.any(activity.sum(axis=2) > 1):
            return None

        coverage = activity.mean(axis=1)
        for column_idx, label in enumerate(present_classes):
            sequence_target[:, target_classes.index(label)] = coverage[:, column_idx]

        uncovered = (~activity.any(axis=2)).mean(axis=1)
        if len(fallback_classes) == 1:
            sequence_target[:, target_classes.index(fallback_classes[0])] = uncovered
        elif len(fallback_classes) > 1 or np.any(uncovered > 0):
            return None

        sequence_target = torch.from_numpy(sequence_target)
        if not torch.isclose(sequence_target.sum(dim=1), torch.ones(sequence_len), atol=1e-5).all():
            return None
        return sequence_target

    freq = pd.to_timedelta(target.index.freq).total_seconds()  # pyright: ignore[reportAttributeAccessIssue]
    threshold = np.float32(step_len * freq * percentage)
    durations = (np.nansum(values, axis=1) * freq).astype(np.float32)
    active = durations >= threshold
    active_count = active.sum(axis=1)
    if np.any(active_count > 1):
        return None

    for column_idx, label in enumerate(present_classes):
        sequence_target[:, target_classes.index(label)] = active[:, column_idx]

    unresolved = active_count == 0
    if np.any(unresolved):
        if len(fallback_classes) != 1:
            return None
        sequence_target[unresolved, target_classes.index(fallback_classes[0])] = 1.0
    return torch.from_numpy(sequence_target)


def build_sequence_mask(target: pd.DataFrame, sequence_len: int, step_mask: dict[str, Any]) -> Bool[torch.Tensor, " steps"]:
    """Mark sequence steps whose configured labels cover enough of the step."""
    unknown = set(step_mask) - {"columns", "percentage"}
    if unknown:
        raise ValueError(f"Unknown step_mask fields: {sorted(unknown)}.")
    columns = list(step_mask.get("columns", []))
    if len(columns) == 0:
        raise ValueError("step_mask.columns must not be empty.")
    percentage = float(step_mask.get("percentage", 0.5))
    if not 0.0 <= percentage <= 1.0:
        raise ValueError("step_mask.percentage must be between 0 and 1.")
    if len(target) % sequence_len != 0:
        raise ValueError(f"Target length {len(target)} is not divisible by sequence_len={sequence_len}.")

    step_len = len(target) // sequence_len
    values = target.reindex(columns=columns, fill_value=0).to_numpy(copy=False).reshape(sequence_len, step_len, len(columns))
    activity = np.not_equal(values, 0) & pd.notna(values)
    coverage = activity.any(axis=2).mean(axis=1)
    return torch.from_numpy(coverage >= percentage)



def select_interval(labels: pd.DataFrame, start: pd.Timestamp, span: pd.Timedelta) -> pd.DataFrame | None:
    """Select [start, start + span) by timestamp, or None if it is not fully annotated."""
    if labels.empty:
        return None
    frequency = labels.index.freq or pd.infer_freq(labels.index)  # pyright: ignore[reportArgumentType, reportAttributeAccessIssue]
    if frequency is None:
        raise ValueError("Target selection requires a regular time index.")
    frequency = pd.to_timedelta(frequency)
    first, count = (start - labels.index[0]) / frequency, span / frequency
    if not float(first).is_integer() or not float(count).is_integer():
        raise ValueError("The output offset and span must contain whole annotation samples.")
    first, count = int(first), int(count)
    if first < 0 or first + count > len(labels):
        return None
    return labels.iloc[first:first + count]


def annotation_coverage(target: pd.DataFrame, sequence_len: int, labels: Sequence[str]) -> Float[torch.Tensor, "steps labels"]:
    """Measure each annotation label's coverage in every output step."""
    if len(target) % sequence_len != 0:
        raise ValueError(f"Annotation length {len(target)} is not divisible by sequence_len={sequence_len}.")
    step_len = len(target) // sequence_len
    values = target.reindex(columns=labels, fill_value=0).to_numpy(dtype=np.float32)  # pyright: ignore[reportArgumentType]
    return torch.from_numpy(values.reshape(sequence_len, step_len, len(labels)).mean(axis=1))


def output_interval(labels: pd.DataFrame, time: pd.Timestamp, spec: dict[str, Any]) -> pd.DataFrame | None:
    """Select the annotations belonging to one output around an anchor."""
    return select_interval(labels, time + pd.to_timedelta(spec["offset"]), pd.to_timedelta(spec["step"]) * spec["sequence_len"])


def build_output_target(labels: pd.DataFrame, time: pd.Timestamp, spec: dict[str, Any], use_filters: bool = True) -> tuple[Float[torch.Tensor, "steps classes"], Bool[torch.Tensor, " steps"]] | None:
    """Return (class probabilities, step mask) for one output, or None to reject it."""
    interval = output_interval(labels, time, spec)
    if interval is None or (use_filters and not passes_filters(interval, spec.get("filters"))):
        return None
    sequence_len = spec["sequence_len"]
    # An absent column is the fallback class for uncovered time.
    values = build_multiclass_sequence(interval.drop(columns=[spec.get("default")], errors="ignore"), target_classes=spec["classes"], percentage=spec.get("percentage", 0.5), sequence_len=sequence_len, soft_boundaries=spec.get("soft_boundaries", False))
    if values is None:
        return None
    step_mask = spec.get("step_mask")
    mask = torch.ones(sequence_len, dtype=torch.bool) if step_mask is None else build_sequence_mask(interval, sequence_len=sequence_len, step_mask=step_mask)
    return values, mask


def output_annotation(labels: pd.DataFrame, time: pd.Timestamp, spec: dict[str, Any], annotation_labels: list[str]) -> Float[torch.Tensor, "steps labels"]:
    """Return annotation coverage per output step, zero where labels are unavailable."""
    interval = output_interval(labels, time, spec)
    if interval is None:
        return torch.zeros((spec["sequence_len"], len(annotation_labels)), dtype=torch.float32)
    return annotation_coverage(interval, spec["sequence_len"], annotation_labels)


def build_multitask_target(labels: pd.DataFrame, time: pd.Timestamp, tasks: dict[str, Any], allow_invalid: bool = False) -> tuple[Float[torch.Tensor, "tasks steps classes"], Bool[torch.Tensor, "tasks steps"]] | None:
    """Pad every task's target and mask into shared tensors; None rejects the window."""
    max_steps = max(spec["sequence_len"] for spec in tasks.values())
    max_classes = max(len(spec["classes"]) for spec in tasks.values())
    values = torch.zeros((len(tasks), max_steps, max_classes), dtype=torch.float32)
    masks = torch.zeros((len(tasks), max_steps), dtype=torch.bool)
    for index, spec in enumerate(tasks.values()):
        built = build_output_target(labels, time, spec)
        if built is None:
            if not allow_invalid:
                return None
            continue
        values[index, :spec["sequence_len"], :len(spec["classes"])], masks[index, :spec["sequence_len"]] = built
    return values, masks


def keep_for_balancing(values: Float[torch.Tensor, "tasks steps classes"], masks: Bool[torch.Tensor, "tasks steps"], tasks: dict[str, Any], class_cnts: dict[str, dict[str, float]]) -> bool:
    """Randomly drop windows that contain only overrepresented classes."""
    keep_probability = 1.0
    for index, (task, spec) in enumerate(tasks.items()):
        counts = class_cnts.get(task)
        if counts is None:
            continue
        counts = [float(counts.get(label, 0.0)) for label in spec["classes"]]
        if sum(counts) <= 0:
            continue
        probabilities = [max(count / sum(counts), 1e-12) for count in counts]
        steps = values[index, :spec["sequence_len"], :len(spec["classes"])].argmax(dim=-1)
        for label_index in steps[masks[index, :spec["sequence_len"]]].tolist():
            keep_probability = min(keep_probability, min(probabilities) / probabilities[label_index])
    return random.random() <= keep_probability


def prepare_multitask_target(target: pd.DataFrame, target_extra: pd.DataFrame | None, time: pd.Timestamp, tasks: dict[str, Any], annotation_labels: list[str] | None, class_cnts: dict[str, Any] | None, allow_invalid: bool) -> dict[str, Any] | None:
    built = build_multitask_target(target, time, tasks, allow_invalid)
    if built is None:
        return None
    values, masks = built
    if class_cnts and not keep_for_balancing(values, masks, tasks, class_cnts):
        return None
    item = {"target": values, "target_mask": masks}
    if annotation_labels:
        item["annotation"] = torch.zeros((*masks.shape, len(annotation_labels)), dtype=torch.float32)
        for index, spec in enumerate(tasks.values()):
            item["annotation"][index, :spec["sequence_len"]] = output_annotation(target, time, spec, annotation_labels)
    extra = build_multitask_target(target_extra, time, tasks) if target_extra is not None else None
    if extra is not None:
        item["target_extra"], item["target_extra_mask"] = extra
    return item


def prepare_single_target(target: pd.DataFrame, target_extra: pd.DataFrame | None, time: pd.Timestamp, spec: dict[str, Any], annotation_labels: list[str] | None, allow_invalid: bool) -> dict[str, Any] | None:
    built = build_output_target(target, time, spec)
    if built is not None and built[1].any():
        values, mask = built
        item = {"target": values}
        if spec.get("step_mask") is not None or allow_invalid:
            item["target_mask"] = mask
        extra = build_output_target(target_extra, time, spec, use_filters=False) if target_extra is not None else None
        if extra is not None:
            item["target_extra"] = extra[0]
    elif allow_invalid:
        item = {"target": torch.zeros((spec["sequence_len"], len(spec["classes"])), dtype=torch.float32), "target_mask": torch.zeros(spec["sequence_len"], dtype=torch.bool)}
    else:
        return None
    if annotation_labels:
        item["annotation"] = output_annotation(target, time, spec, annotation_labels)
    return item


def prepare_target(target: pd.DataFrame, target_extra: pd.DataFrame | None = None, patient: str | None = None, time: pd.Timestamp | None = None, *, output_contract: dict[str, Any], annotation_labels: list[str] | None = None, class_cnts: dict[str, Any] | None = None, allow_invalid: bool = False, window_start: pd.Timestamp | None = None, window_end: pd.Timestamp | None = None) -> dict[str, Any] | None:
    """Build the labels of one window from the contract that also defines its predictions.

    Args:
        target: Annotation timeline with one binary column per label.
        target_extra: Optional timeline of a second annotator, interpreted independently.
        patient: Unused; part of the dataset callback signature.
        time: Window anchor. Output offsets count from here.
        output_contract: Classes, timing and annotation policy of each output.
        annotation_labels: Labels whose coverage is returned as ``annotation``.
        class_cnts: Per-task class counts used to thin out frequent classes.
        allow_invalid: Keep unresolved windows and mark them in ``target_mask``.
            Evaluation uses this; training rejects such windows.
        window_start, window_end: Requested signal window. Outputs must lie inside it.

    Returns:
        ``target`` and, where applicable, ``target_mask``, ``annotation``,
        ``target_extra`` and ``target_extra_mask``; or None to reject the window.
    """
    if target is None:
        return None
    if time is None:
        raise ValueError("prepare_target requires the window anchor as time.")
    multitask = output_contract["type"] == "multitask"
    tasks = output_contract["tasks"] if multitask else {"output": output_contract}
    for task, spec in tasks.items():
        start = time + pd.to_timedelta(spec["offset"])
        end = start + pd.to_timedelta(spec["step"]) * spec["sequence_len"]
        if (window_start is not None and start < window_start) or (window_end is not None and end > window_end):
            raise ValueError(f"Labels for '{task}' cover [{start - time}, {end - time}) around the anchor, outside the signal window [{window_start - time}, {window_end - time}).")
    if multitask:
        return prepare_multitask_target(target, target_extra, time, tasks, annotation_labels, class_cnts, allow_invalid)
    return prepare_single_target(target, target_extra, time, output_contract, annotation_labels, allow_invalid)
