"""Available models: whatever valid packages currently lie in the model directory.

 Each lookup reads the directory, which makes a new package usable without a restart. Only
manifest JSON is read here; weights are never deserialized in the API process.
"""

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from sleepwalker.contract import validate_output_contract
from sleepwalker.deployment.package import FORMAT_VERSION

from ..results.predictions import PredictionKind, background_class

logger = logging.getLogger(__name__)


class InvalidModelPackageError(Exception):
    pass


class UnsupportedModelPackageError(InvalidModelPackageError):
    pass


@dataclass(frozen=True)
class ModelInfo: #describes model without loading weights. could use PackagedModel in sw, but then we load all weights for every model
    id: str #from manifest.json
    name: str #name for user/UI
    task: str
    classes: tuple[str, ...]
    input_channels: tuple[str, ...]
    output_resolution: float
    package_path: Path
    output_kind: PredictionKind = PredictionKind.EPOCH
    channel_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    payload_sha256: str | None = None

    def provenance(self) -> dict:
        """Describe exactly this package; the ID alone stays the same across retrainings."""
        metadata = {"id": self.id, "name": self.name, "task": self.task, "classes": list(self.classes), "output_kind": self.output_kind.value, "output_resolution": self.output_resolution, "input_channels": list(self.input_channels)}
        if self.payload_sha256 is not None:
            metadata["version"] = f"sha256:{self.payload_sha256}"
        return metadata


def read_model_manifest(package_path: Path) -> ModelInfo:
    """Describe a package from the manifest sleepwalker wrote with it (PackagedModel.save); weights stay unloaded."""
    try:
        manifest = json.loads((package_path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != FORMAT_VERSION:
            raise InvalidModelPackageError(f"Unsupported model package format: {package_path.name}")
        contract = manifest["output_contract"]
        validate_output_contract(contract)
        if contract.get("type") != "single-head-multiclass":
            raise UnsupportedModelPackageError(f"Only single-head packages are supported: {package_path.name}")

        classes = tuple(contract["classes"])
        # Aliases are no manifest field of their own; they come from the training config the package was saved with.
        aliases = {channel["logical_name"]: tuple(channel["physical_names"]) for channel in manifest["config"]["data"]["channels"]}
        resolution = pd.to_timedelta(contract["step"]).total_seconds()
        return ModelInfo(id=manifest["name"], name=manifest["name"], task=manifest["task"], classes=classes, input_channels=tuple(manifest["input_channels"]), output_resolution=resolution, package_path=package_path, channel_aliases=aliases, payload_sha256=manifest["sha256"], output_kind=PredictionKind.EVENT if background_class(classes) else PredictionKind.EPOCH)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise InvalidModelPackageError(f"Invalid model metadata: {package_path.name}") from exc


class ModelCatalog:
    """Finds models in `directory`'s subfolders; `models` adds fixed entries for tests."""

    def __init__(self, directory: Path | None = None, models: Iterable[ModelInfo] = ()) -> None:
        if directory is not None and not directory.is_dir():
            raise ValueError(f"Model directory does not exist: {directory}")
        self.directory = directory
        self._fixed = {model.id: model for model in models}
        self._reported: set[Path] = set() #paths from models with warnings (just for log hygiene)

    def get(self, model_id: str) -> ModelInfo | None:
        return self.load_models().get(model_id)

    def list(self) -> list[ModelInfo]:
        return sorted(self.load_models().values(), key=lambda model: model.id)

    def load_models(self) -> dict[str, ModelInfo]:
        models = dict(self._fixed)
        newest: dict[str, int] = {}
        for manifest in sorted(self.directory.glob("*/manifest.json")) if self.directory else ():
            package = manifest.parent.resolve()
            try:
                model = read_model_manifest(package)
                modified = manifest.stat().st_mtime_ns
            except (InvalidModelPackageError, OSError) as exc:
                self.report_once(package, exc)
                continue
            self._reported.discard(package)
            # A retrained package may reuse the name of an older one: the newest wins.
            if modified >= newest.get(model.id, -1):
                newest[model.id] = modified
                models[model.id] = model
        return models

    def report_once(self, package: Path, exc: Exception) -> None:
        # Lookups are frequent, and a package may just be in the middle of being copied.
        if package not in self._reported:
            self._reported.add(package)
            logger.warning("Skipping model package %s: %s", package, exc)
