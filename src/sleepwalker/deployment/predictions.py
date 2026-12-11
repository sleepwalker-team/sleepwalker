"""Convert classification outputs and optional labels into long-form prediction tables."""

from typing import Any

import pandas as pd
import torch
from jaxtyping import Float


def add_evaluation_columns(frame: pd.DataFrame, batch: dict[str, Any], selection: tuple[Any, ...], annotation_labels: list[str] | None) -> pd.DataFrame:
    """Attach available ground truth, validity masks, and annotations to prediction rows."""
    if "target" in batch:
        frame["target"] = batch["target"][selection].argmax(dim=-1).reshape(-1).tolist()
    if "target_mask" in batch:
        frame["valid"] = batch["target_mask"][selection].reshape(-1).to(dtype=torch.bool).tolist()
    else:
        frame["valid"] = True
    if "annotation" in batch:
        if annotation_labels is None:
            raise ValueError("annotation_labels are required when a prediction batch contains annotations.")
        annotations = batch["annotation"][selection].reshape(-1, batch["annotation"].shape[-1])
        if annotations.shape[1] != len(annotation_labels):
            raise ValueError(f"Expected {len(annotation_labels)} annotation columns, got {annotations.shape[1]}.")
        for label_idx, label in enumerate(annotation_labels):
            frame[f"annotation__{label}"] = annotations[:, label_idx].tolist()
    return frame


def format_task_predictions(task: str, contract: dict[str, Any], *, batch: dict[str, Any], outputs: Float[torch.Tensor, "batch steps classes"], selection: tuple[Any, ...], annotation_labels: list[str] | None = None) -> pd.DataFrame:
    classes = list(contract["classes"])
    sequence_len = int(contract["sequence_len"])
    expected = (len(batch["patient"]), sequence_len, len(classes))
    if tuple(outputs.shape) != expected:
        raise ValueError(f"Expected logits shaped {expected}, got {tuple(outputs.shape)}.")

    probabilities = torch.softmax(outputs.detach().cpu(), dim=-1)
    patients = [str(patient) for patient in batch["patient"]]
    times = list(batch["time"])
    step_resolution = pd.to_timedelta(contract["step"])
    target_offset = pd.to_timedelta(contract["offset"])
    prediction_indices = probabilities.argmax(dim=-1).reshape(-1).tolist()
    frame = pd.DataFrame({
        "patient": [patient for patient in patients for _ in range(sequence_len)],
        "task": str(task),
        "time": [pd.Timestamp(time) + target_offset + step_idx * step_resolution for time in times for step_idx in range(sequence_len)],
        "prediction_idx": prediction_indices,
        "prediction": [classes[index] for index in prediction_indices],
    })
    flat_probabilities = probabilities.reshape(-1, len(classes))
    for class_idx, class_name in enumerate(classes):
        frame[f"prob__{class_name}"] = flat_probabilities[:, class_idx].tolist()
    return add_evaluation_columns(frame, batch, selection, annotation_labels)


def format_prediction_batch(contract: dict[str, Any], batch: dict[str, Any], outputs: Float[torch.Tensor, "batch steps classes"] | dict[str, Float[torch.Tensor, "batch _ _"]], annotation_labels: list[str] | None = None) -> pd.DataFrame:
    contract_type = contract.get("type")
    if contract_type == "single-head-multiclass":
        if contract.get("task") is None:
            raise ValueError("A single-head classification contract must include task when formatting predictions.")
        if isinstance(outputs, dict):
            raise TypeError("A single-head model must return one logits tensor, not a mapping.")
        return format_task_predictions(contract["task"], contract, batch=batch, outputs=outputs, selection=(...,), annotation_labels=annotation_labels)
    if contract_type == "multitask":
        frames = []
        for task_idx, (task, output) in enumerate(contract["tasks"].items()):
            selection = (slice(None), task_idx, slice(0, output["sequence_len"]))
            frames.append(format_task_predictions(task, output, batch=batch, outputs=outputs[task], selection=selection, annotation_labels=annotation_labels))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    raise ValueError(f"Unsupported classification contract type {contract_type!r}.")
