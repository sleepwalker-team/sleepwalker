"""Runs one model in a subprocess, so cancelling can kill it and its memory is freed afterwards."""

import json
from pathlib import Path
import sys
import traceback

import torch

from sleepwalker.core.signal import read_edf_meta
from sleepwalker.deployment.package import PackagedModel


class MissingChannelError(Exception):
    pass


def predict(request: dict, output: Path) -> None:
    if request["version"] != 1:
        raise ValueError("Unsupported worker protocol.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    package_path = Path(request["package_path"])
    manifest = json.loads((package_path / "manifest.json").read_text(encoding="utf-8"))
    if request["sha256"] is not None and manifest["sha256"] != request["sha256"]:
        raise ValueError("Package changed since this job started; start the job again.")
    package = PackagedModel.load(package_path, map_location=request["device"])
    try:
        # Sleepwalker's own rule for which signal feeds each input, checked before any data is prepared.
        package.dataset.select_channels(read_edf_meta(request["edf_path"])["signals"])
    except ValueError as exc:
        raise MissingChannelError(str(exc)) from exc
    # The package decides how it runs on one recording.
    frame = package.predict_patient(request["edf_path"], device=request["device"], batch_size=request["batch_size"], progress=False)
    if frame.empty:
        raise ValueError("No prediction windows were produced.")
    frame.to_csv(output / "predictions.csv", index=False)


def main() -> None:
    request_path = Path(sys.argv[1])
    response = {"version": 1, "ok": False}
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        predict(request, request_path.parent)
        response["ok"] = True
    except MissingChannelError as exc:
        response["code"] = "MISSING_REQUIRED_CHANNEL"
        response["detail"] = str(exc)
    except (MemoryError, torch.OutOfMemoryError):
        traceback.print_exc()
        response["code"] = "RESOURCE_EXHAUSTED"
    except (OSError, KeyError, TypeError, ValueError):
        traceback.print_exc()
        response["code"] = "MODEL_INCOMPATIBLE"
    except Exception:
        traceback.print_exc()
        response["code"] = "INFERENCE_FAILED"
    (request_path.parent / "response.json").write_text(json.dumps(response), encoding="utf-8")
    if not response["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
