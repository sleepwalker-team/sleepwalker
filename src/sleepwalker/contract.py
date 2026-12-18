"""Output contract shared by training, evaluation, composition, and packaging.

A single-head contract has type='single-head-multiclass' plus classes,
sequence_len, step, and offset. A multitask contract has type='multitask' and
an ordered tasks mapping containing those same per-output fields.

step is the duration of ONE prediction. offset is where the first prediction
starts, counted from the window anchor. It is independent of the dataset's
offset_left and offset_right, which only choose the signal around that anchor.
Optional default, percentage, soft_boundaries, step_mask, and filters describe
annotation interpretation. They travel with the model. Losses and optimization
settings are separate trainer arguments. Validation never changes the mapping.
"""

from typing import Any

import pandas as pd


def validate_output_contract(contract: dict[str, Any]) -> None:
    """Reject malformed geometry or evaluation policy; do not infer or rewrite it."""
    if not isinstance(contract, dict):
        raise TypeError("output_contract must be a mapping.")
    if contract.get("type") == "single-head-multiclass":
        outputs = [contract]
    elif contract.get("type") == "multitask" and contract.get("tasks"):
        outputs = contract["tasks"].values()
    else:
        raise ValueError("Expected a single-head-multiclass or non-empty multitask output contract.")
    for output in outputs:
        required = {"classes", "sequence_len", "step", "offset"}
        if required - output.keys():
            raise ValueError(f"Output contract is missing {sorted(required - output.keys())}.")
        if not output["classes"] or len(set(output["classes"])) != len(output["classes"]):
            raise ValueError("Output classes must be non-empty and unique.")
        if type(output["sequence_len"]) is not int or output["sequence_len"] < 1:
            raise ValueError("Output sequence_len must be a positive integer.")
        if pd.isna(pd.to_timedelta(output["step"])) or pd.to_timedelta(output["step"]) <= pd.Timedelta(0):
            raise ValueError("Output step must be positive.")
        if pd.isna(pd.to_timedelta(output["offset"])):
            raise ValueError("Output offset must be a valid duration.")
        if output.get("default") is not None and output["default"] not in output["classes"]:
            raise ValueError("Output default must be a declared class.")
        if not 0 < output.get("percentage", 0.5) <= 1:
            raise ValueError("Output percentage must be in (0, 1].")


def assert_single_dataset_compatible(expected_dataset: Any, actual_dataset: Any) -> None:
    expected_inputs = list(expected_dataset.get_input_channels())
    actual_inputs = list(actual_dataset.get_input_channels())
    if actual_inputs != expected_inputs:
        raise ValueError(f"Expected logical input channels {expected_inputs}, got {actual_inputs}.")
    for attribute in ["sample_frequency", "resample_type", "offset_left", "offset_right", "stride"]:
        expected = str(getattr(expected_dataset, attribute))
        actual = str(getattr(actual_dataset, attribute))
        if actual != expected:
            raise ValueError(f"Expected dataset {attribute}={expected}, got {actual}.")


def validate_model_input(model: Any, dataset: Any) -> None:
    """Validate model input geometry against its supplying dataset."""
    shape, meta = model.input_spec()
    if isinstance(shape, dict):
        if not hasattr(dataset, "input_spec"):
            raise TypeError("A mapping-input model requires a paired dataset.")
        expected_shape = dataset.input_spec()
        if shape != expected_shape:
            raise ValueError(f"Model inputs {shape} do not match packaged dataset inputs {expected_shape}.")
        if meta.get("layout") != "mapping":
            raise ValueError(f"Mapping-input models must declare layout='mapping', got {meta.get('layout')!r}.")
    else:
        expected_shape = (1, dataset.get_timeseries_len(), len(dataset.get_input_channels()))
        if tuple(shape) != expected_shape:
            raise ValueError(f"Model input {tuple(shape)} does not match packaged dataset input {expected_shape}.")
        if meta.get("layout") != "BTC":
            raise ValueError(f"Packaged models must use BTC inputs, got {meta.get('layout')!r}.")
        if "input_channels" in meta and list(meta["input_channels"]) != list(dataset.get_input_channels()):
            raise ValueError(f"Model expects input channels {list(meta['input_channels'])}, but the packaged dataset provides {list(dataset.get_input_channels())}.")
        if "sampling_frequency" in meta and float(meta["sampling_frequency"]) != float(dataset.sample_frequency):
            raise ValueError(f"Model expects sampling_frequency={meta['sampling_frequency']}, but the packaged dataset provides {dataset.sample_frequency}.")


