import hashlib
import json
import tempfile

import pytest

from sleepwalker.deployment.package import FORMAT_VERSION


@pytest.fixture(autouse=True)
def isolate_default_server_storage(tmp_path, monkeypatch):
    # TemporaryStorage defaults to <tempdir>/sleepwalker; point that at this test's own folder.
    root = tmp_path / "default-server-storage"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))


@pytest.fixture
def make_model_package(tmp_path):
    def create(name="test-model", *, task="sleep", step="30s"):
        path = tmp_path / name
        path.mkdir()
        payload = b"test payload; never deserialized by metadata tests"
        (path / "model.pt").write_bytes(payload)
        metadata = {
            "format_version": FORMAT_VERSION, "name": name, "task": task,
            "payload": "model.pt", "sha256": hashlib.sha256(payload).hexdigest(),
            "output_contract": {"type": "single-head-multiclass", "classes": ["wake", "n1"], "sequence_len": 1, "step": step, "offset": "0s"},
            "input_channels": ["eeg"],
            "config": {"data": {"channels": [{"logical_name": "eeg", "physical_names": ["C3-M2", "C4-M1"]}]}},
        }
        (path / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
        return path, metadata
    return create
