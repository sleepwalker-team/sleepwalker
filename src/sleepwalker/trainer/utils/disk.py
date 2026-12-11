"""Helpers for jsonl artifacts."""

import json
import os
import pickle
from pathlib import Path
from typing import Any

import cloudpickle
import numpy as np
import pandas as pd
import torch


class NumpyEncoder(json.JSONEncoder):
    """Encode the scalar/container types commonly written by experiments."""

    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, pd.Timedelta):
            return str(o)
        if isinstance(o, pd.Timestamp):
            return o.isoformat()
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, set):
            return sorted(o)
        return super().default(o)


def json_ready(value: Any) -> Any:
    """Return ``value`` normalized with the repository JSON encoder."""
    return json.loads(json.dumps(value, cls=NumpyEncoder))


def read_jsonl(filename: str) -> pd.DataFrame:
    """Read newline-delimited JSON records into a DataFrame."""
    with open(filename, encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    return pd.DataFrame(data)


def append_to_jsonl(filename: str, record: dict[str, Any]) -> None:
    """Append one JSON record to a `.jsonl` artifact file.

    Args:
        filename: Artifact stem without the `.jsonl` suffix.
        record: Mapping to serialize. Common NumPy and pandas scalar types are
            normalized through a custom encoder.
    """
    with open(f"{filename}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, cls=NumpyEncoder) + "\n")


def write_json(path: str | Path, value: Any, *, overwrite: bool = False) -> Path:
    """Atomically write one canonical JSON artifact."""
    output = Path(path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, cls=NumpyEncoder)
            handle.write("\n")
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return output


class CloudpickleAdapter:
    __name__ = "cloudpickle"
    Pickler = cloudpickle.Pickler
    Unpickler = pickle.Unpickler
    dump = staticmethod(cloudpickle.dump)
    dumps = staticmethod(cloudpickle.dumps)
    load = staticmethod(pickle.load)
    loads = staticmethod(pickle.loads)


def load_checkpoint(path: str | os.PathLike, map_location: str | torch.device | None = None) -> dict[str, Any]:
    """Load model, trainer state, and explicit run metadata from one payload."""
    checkpoint = torch.load(path, map_location=map_location, pickle_module=CloudpickleAdapter, weights_only=False)
    if not isinstance(checkpoint, dict) or set(checkpoint) != {"trainer", "model", "metadata"}:
        raise TypeError("Expected a checkpoint containing trainer, model, and metadata.")
    trainer, model = checkpoint["trainer"], checkpoint["model"]
    trainer.validate_training_state(model)
    return checkpoint
