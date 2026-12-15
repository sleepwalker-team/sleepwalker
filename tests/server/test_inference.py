import importlib.util
import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from pyedflib import highlevel

from sleepwalker.server.api.schemas import SessionState
from sleepwalker.server.app import create_app
from sleepwalker.server.core.jobs import JobCancelledError, JobExecutionError, JobExecutor, JobPhase, JobService, JobState
from sleepwalker.server.core.sessions import Session, SessionService
from sleepwalker.server.core.storage import TemporaryStorage
from sleepwalker.server.inference import runner as runner_module
from sleepwalker.server.inference.catalog import InvalidModelPackageError, ModelCatalog, ModelInfo, UnsupportedModelPackageError, read_model_manifest
from sleepwalker.server.inference.runner import PackageInferenceRunner, SubprocessInferenceClient
from sleepwalker.server.recording.relabel import channel_renames, read_edf_labels, relabel_edf
from sleepwalker.server.results.predictions import PredictionKind, PredictionStore, intervals
from tests.server.utils import edf_meta, wait_for_job


def make_model(model_id="sleep-model", **changes):
    return replace(ModelInfo(id=model_id, name=model_id, task="sleep", classes=("wake", "n1"), input_channels=("eeg",), output_resolution=30, package_path=Path("/models") / model_id, channel_aliases={"eeg": ("EEG",)}), **changes)


def save_manifest(path, metadata):
    (path / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")


def write_edf(path, labels):
    headers = highlevel.make_signal_headers(labels, dimension="uV", sample_frequency=100, physical_min=-2, physical_max=2)
    highlevel.write_edf(str(path), [np.sin(np.arange(1000) / (10 + index)) for index in range(len(labels))], headers)
    return path


# Catalog

def test_read_model_manifest_without_loading_payload(make_model_package):
    path, metadata = make_model_package()
    before = (path / "model.pt").read_bytes()
    model = read_model_manifest(path)
    assert model == make_model("test-model", package_path=path, channel_aliases={"eeg": ("C3-M2", "C4-M1")}, payload_sha256=metadata["sha256"])
    assert model.output_kind == PredictionKind.EPOCH
    assert model.provenance()["version"] == f"sha256:{metadata['sha256']}"
    assert (path / "model.pt").read_bytes() == before


@pytest.mark.parametrize(("classes", "kind"), [(["wake", "n1"], PredictionKind.EPOCH), (["no_arousal", "arousal"], PredictionKind.EVENT), (["apnea", "hypopnea", "regular breathing"], PredictionKind.EVENT)])
def test_manifest_detects_event_tasks_by_their_background_class(make_model_package, classes, kind):
    path, metadata = make_model_package()
    metadata["classification"]["classes"] = classes
    save_manifest(path, metadata)
    assert read_model_manifest(path).output_kind == kind


@pytest.mark.parametrize(("sequence_len", "target_resolution", "expected"), [(1, "30s", 30), (40, "40s", 1), (8, "40s", 5), (8, "80s", 10)])
def test_manifest_uses_resolution_per_output_step(make_model_package, sequence_len, target_resolution, expected):
    path, _ = make_model_package(sequence_len=sequence_len, target_resolution=target_resolution)
    assert read_model_manifest(path).output_resolution == expected


# Contract details (classes, resolution, payload) are validated by sleepwalker when it saves a package.
@pytest.mark.parametrize("change", [
    {"config": None}, {"classification": None},
    {"classification": {"type": "unknown"}}, {"classification": {"sequence_len": None}}, {"classification": {"target_resolution": "not a duration"}},
    "{broken", "[]", "null",
])
def test_manifest_rejects_invalid_metadata(make_model_package, change):
    path, metadata = make_model_package()
    if isinstance(change, str):
        (path / "manifest.json").write_text(change, encoding="utf-8")
    else:
        for key, value in change.items():
            metadata[key] = metadata[key] | value if isinstance(value, dict) else value
        save_manifest(path, metadata)
    with pytest.raises(InvalidModelPackageError):
        read_model_manifest(path)


def test_catalog_reads_model_subdirectories_and_skips_joint_and_broken_packages(make_model_package, tmp_path, caplog):
    catalog = ModelCatalog(tmp_path)
    assert catalog.list() == []
    make_model_package("z")
    make_model_package("a")
    joint, metadata = make_model_package("joint")
    metadata["classification"] = {"type": "multitask", "tasks": {}}
    save_manifest(joint, metadata)
    broken, _ = make_model_package("broken")
    (broken / "manifest.json").write_text("{}")
    (tmp_path / "old.swmodel").write_bytes(b"retired format")
    (tmp_path / "notes.txt").write_text("not a model")

    assert [model.id for model in catalog.list()] == ["a", "z"]
    assert [model.id for model in catalog.list()] == ["a", "z"]
    assert "Only single-head packages are supported: joint" in caplog.text
    assert caplog.text.count("Skipping model package") == 2
    with pytest.raises(UnsupportedModelPackageError):
        read_model_manifest(joint)
    with pytest.raises(ValueError, match="Model directory does not exist"):
        ModelCatalog(tmp_path / "missing")


def test_catalog_uses_newest_package_of_a_retrained_model(make_model_package, tmp_path):
    older, metadata = make_model_package("2026-11-01")
    newer, _ = make_model_package("2026-11-02")
    metadata["name"] = "2026-11-02"
    save_manifest(older, metadata)
    os.utime(older / "manifest.json", ns=(1, 1))
    assert ModelCatalog(tmp_path).get("2026-11-02").package_path == newer.resolve()


def test_models_endpoints() -> None:
    sleep = make_model("model-a", name="Sleep Stage Model", task="sleep_stage", classes=("wake", "n1", "n2", "n3", "rem"), channel_aliases={})
    arousal = make_model("model-z", name="Arousal Model", task="arousal", classes=("no_arousal", "arousal"), output_resolution=0.1, channel_aliases={})
    with TestClient(create_app(model_catalog=ModelCatalog(models=[arousal, sleep]))) as client:
        listed = client.get("/api/v1/models")
        single = client.get("/api/v1/models/model-a")
        missing = client.get("/api/v1/models/unknown")

    assert listed.json() == {"models": [
        {"id": "model-a", "name": "Sleep Stage Model", "task": "sleep_stage", "classes": ["wake", "n1", "n2", "n3", "rem"], "input_channels": ["eeg"], "channel_aliases": {"eeg": ["eeg"]}, "output_kind": "epoch", "output_resolution": 30.0},
        {"id": "model-z", "name": "Arousal Model", "task": "arousal", "classes": ["no_arousal", "arousal"], "input_channels": ["eeg"], "channel_aliases": {"eeg": ["eeg"]}, "output_kind": "epoch", "output_resolution": 0.1},
    ]}
    assert single.status_code == 200 and single.json() == listed.json()["models"][0]
    assert missing.status_code == 404
    assert missing.json() == {"error": {"code": "MODEL_NOT_FOUND", "message": "Model not found.", "details": None}}


# Starting inference over HTTP

class RecordingRunner:
    def __init__(self) -> None:
        self.session_id, self.model_ids, self.channel_map = None, [], None

    def run(self, session, models, report_progress, check_cancelled, channel_map=None) -> None:
        self.session_id, self.model_ids, self.channel_map = session.id, [model.id for model in models], channel_map
        check_cancelled()
        report_progress(JobPhase.PREPROCESSING, None, "Preparing EDF data")
        report_progress(JobPhase.INFERENCE, 0.5, "Running inference")


class FailingRunner:
    def run(self, _session, models, _report_progress, _check_cancelled, channel_map=None) -> None:
        raise JobExecutionError(code="MODEL_INCOMPATIBLE", message="Model is incompatible with the recording.", details={"model_id": models[0].id})


def ready_session(service, signals=("EEG",), state=SessionState.READY):
    session = service.create(source_files=[])
    session.state, session.edf = state, edf_meta(list(signals), sample_rate=100)
    return session


def start(client, session_id, models, channel_map=None):
    return client.post(f"/api/v1/sessions/{session_id}/inference", json={"models": models} | ({"channel_map": channel_map} if channel_map else {}))


@pytest.mark.parametrize("runner", [RecordingRunner(), FailingRunner()], ids=["succeeds", "fails"])
def test_start_inference_queues_a_job_that_runs_in_the_background(runner) -> None:
    sessions, jobs = SessionService(), JobService()
    session = ready_session(sessions, ["C3-M2"])
    model = make_model(channel_aliases={"eeg": ("C3-M2", "C4-M1")})
    with TestClient(create_app(model_catalog=ModelCatalog(models=[model]), job_service=jobs, session_service=sessions, inference_runner=runner)) as client:
        response = start(client, session.id, [model.id])
        wait_for_job(client, response.json()["id"])

    assert response.status_code == 202 and response.json()["state"] == "queued"
    job = jobs.get(response.json()["id"])
    assert (job.session_id, job.type) == (session.id, "inference")
    if isinstance(runner, RecordingRunner):
        assert job.state == JobState.SUCCEEDED and (runner.session_id, runner.model_ids) == (session.id, [model.id])
    else:
        assert job.state == JobState.FAILED and job.error.code == "MODEL_INCOMPATIBLE"


@pytest.mark.parametrize(("case", "status", "code"), [
    ("unknown session", 404, "SESSION_NOT_FOUND"),
    ("unknown model", 404, "MODEL_NOT_FOUND"),
    ("no models", 400, "INVALID_REQUEST"),
    ("same model twice", 400, "INVALID_REQUEST"),
    ("not ready", 409, "INVALID_SESSION_STATE"),
    ("active job", 409, "JOB_ALREADY_RUNNING"),
    ("no compute", 503, "COMPUTE_UNAVAILABLE"),
])
def test_start_inference_rejects_invalid_requests(case, status, code) -> None:
    sessions, jobs = SessionService(), JobService()
    session = ready_session(sessions, state=SessionState.CREATED if case == "not ready" else SessionState.READY)
    first, second = make_model(), make_model("second-sleep-model")
    models = {"unknown model": ["unknown"], "no models": [], "same model twice": [first.id, first.id]}.get(case, [first.id])
    active = jobs.create(session.id, "inference") if case == "active job" else None
    runner = None if case == "no compute" else RecordingRunner()
    with TestClient(create_app(model_catalog=ModelCatalog(models=[first, second]), job_service=jobs, session_service=sessions, inference_runner=runner)) as client:
        response = start(client, "unknown" if case == "unknown session" else session.id, models)

    assert response.status_code == status and response.json()["error"]["code"] == code
    details = {
        "unknown model": {"model_id": "unknown"},
        "not ready": {"state": "created"},
        "active job": {"job_id": active.id if active else None, "state": "queued"},
    }
    if case in details:
        assert response.json()["error"]["details"] == details[case]


def test_start_inference_accepts_several_models_of_one_task() -> None:
    sessions, runner = SessionService(), RecordingRunner()
    session = ready_session(sessions)
    first, second = make_model(), make_model("second-sleep-model")
    with TestClient(create_app(model_catalog=ModelCatalog(models=[first, second]), session_service=sessions, inference_runner=runner)) as client:
        response = start(client, session.id, [first.id, second.id])
        assert wait_for_job(client, response.json()["id"])["state"] == "succeeded"
    assert runner.model_ids == [first.id, second.id]


def test_start_inference_uses_channel_map_for_unmatched_inputs() -> None:
    sessions, runner = SessionService(), RecordingRunner()
    session = ready_session(sessions, ["EEG Fpz-Cz", "EEG Pz-Oz"])
    model = make_model(channel_aliases={"eeg": ("C3-M2", "C4-M1")})
    with TestClient(create_app(session_service=sessions, model_catalog=ModelCatalog(models=[model]), inference_runner=runner)) as client:
        response = start(client, session.id, [model.id], {model.id: {"eeg": "EEG Fpz-Cz"}})
        wait_for_job(client, response.json()["id"])
    assert response.status_code == 202 and runner.channel_map == {model.id: {"eeg": "EEG Fpz-Cz"}}


@pytest.mark.parametrize(("inputs", "channel_map"), [
    (("eeg",), {"other-model": {"eeg": "EEG Fpz-Cz"}}),
    (("eeg",), {"sleep-model": {}}),
    (("eeg",), {"sleep-model": {"eeg": "EEG Fpz-Cz", "eog": "EEG Pz-Oz"}}),
    (("eeg",), {"sleep-model": {"eeg": "missing signal"}}),
    (("eeg", "eog"), {"sleep-model": {"eeg": "EEG Fpz-Cz", "eog": "EEG Fpz-Cz"}}),
])
def test_start_inference_rejects_invalid_channel_map(inputs, channel_map) -> None:
    sessions, runner = SessionService(), RecordingRunner()
    session = ready_session(sessions, ["EEG Fpz-Cz", "EEG Pz-Oz"])
    model = make_model(input_channels=inputs, channel_aliases={"eeg": ("C3-M2",), "eog": ("E1-M2",)})
    with TestClient(create_app(session_service=sessions, model_catalog=ModelCatalog(models=[model]), inference_runner=runner)) as client:
        response = start(client, session.id, [model.id], channel_map)
    assert response.status_code == 400 and runner.session_id is None


def test_inference_jobs_wait_queued_and_run_one_after_another() -> None:
    sessions = SessionService()
    queued = [ready_session(sessions) for _ in range(2)]
    model = make_model()
    release, order = Event(), []

    class BlockingRunner:
        def run(self, session, models, report_progress, check_cancelled, channel_map=None):
            order.append(session.id)
            release.wait(10)

    with TestClient(create_app(model_catalog=ModelCatalog(models=[model]), session_service=sessions, inference_runner=BlockingRunner())) as client:
        first, second = (start(client, session.id, [model.id]).json()["id"] for session in queued)
        while client.get(f"/api/v1/jobs/{first}").json()["state"] != "running":
            time.sleep(0.01)
        # The API still answers while the first job holds the queue.
        assert client.get(f"/api/v1/jobs/{second}").json()["state"] == "queued"
        release.set()
        assert wait_for_job(client, second)["state"] == "succeeded"
    assert order == [session.id for session in queued]


# Runner: checks and stores worker output

def runner_session(path):
    now = datetime.now(timezone.utc)
    return Session(id="sess-test", created_at=now, last_accessed_at=now, expires_at=now, source_files=[path], state=SessionState.READY, edf=edf_meta(duration=690))


def prediction_frame():
    return pd.DataFrame({"time": ["2025-01-01 00:05:00", "2025-01-01 00:05:30"], "task": ["sleep", "sleep"], "valid": [True, True], "prob__wake": [0.9, 0.1], "prob__n1": [0.1, 0.9]})


class FakeClient:
    def __init__(self, frame=None):
        self.frame = prediction_frame() if frame is None else frame
        self.calls = []

    def predict(self, model, edf_path, *, device, batch_size, check_cancelled):
        check_cancelled()
        self.calls.append((model.package_path, edf_path, device, batch_size))
        return self.frame


def test_runner_stores_predictions_with_correct_interval_boundaries(tmp_path):
    model, session, client, store = make_model(), runner_session(tmp_path / "recording.edf"), FakeClient(), PredictionStore()
    progress = []
    PackageInferenceRunner(store, batch_size=16, prediction_client=client).run(session, [model], lambda *args: progress.append(args), lambda: None)
    [result] = store.list_for_session(session.id)
    assert result.kind == PredictionKind.EPOCH
    assert result.frame["time"].tolist() == [315, 345]
    assert client.frame["time"].tolist() == ["2025-01-01 00:05:00", "2025-01-01 00:05:30"]
    assert list(intervals(result, session.edf["start"])[["start", "end", "label"]].itertuples(index=False, name=None)) == [(300, 330, "wake"), (330, 360, "n1")]
    assert client.calls == [(model.package_path, session.source_files[0], "cpu", 16)]
    assert result.model == model.provenance()
    assert [phase for phase, _, _ in progress] == [JobPhase.INFERENCE]


@pytest.mark.parametrize("bad_case", ["empty", "missing_class", "nan_probability", "bad_time", "duplicate_time"])
def test_runner_rejects_incompatible_output_without_publishing(tmp_path, bad_case):
    frame = prediction_frame()
    if bad_case == "empty":
        frame = pd.DataFrame()
    elif bad_case == "missing_class":
        frame = frame.drop(columns="prob__n1")
    elif bad_case == "nan_probability":
        frame.loc[0, "prob__wake"] = float("nan")
    elif bad_case == "bad_time":
        frame.loc[0, "time"] = "not a time"
    else:
        frame.loc[1, "time"] = frame.loc[0, "time"]
    store = PredictionStore()
    with pytest.raises(JobExecutionError) as error:
        PackageInferenceRunner(store, prediction_client=FakeClient(frame)).run(runner_session(tmp_path / "recording.edf"), [make_model()], lambda *_: None, lambda: None)
    assert error.value.code == "MODEL_INCOMPATIBLE"
    assert store.list_for_session("sess-test") == []


def test_runner_keeps_results_of_other_models_when_one_fails(tmp_path):
    class FailingFirstClient(FakeClient):
        def predict(self, model, *args, **kwargs):
            if model.id == "failing":
                raise JobExecutionError("INFERENCE_FAILED", "Failed")
            return super().predict(model, *args, **kwargs)

    working, failing = make_model(), make_model("failing", task="arousal")
    session, store = runner_session(tmp_path / "recording.edf"), PredictionStore()
    with pytest.raises(JobExecutionError) as error:
        PackageInferenceRunner(store, prediction_client=FailingFirstClient()).run(session, [failing, working], lambda *_: None, lambda: None)
    assert error.value.code == "INFERENCE_FAILED"
    assert error.value.details == {"model_id": "failing", "failed_models": ["failing"]}
    assert [result.model_id for result in store.list_for_session("sess-test")] == [working.id]


def test_runner_discards_results_if_cancelled_during_worker(tmp_path):
    cancelled = False

    class CancellingClient(FakeClient):
        def predict(self, *args, **kwargs):
            nonlocal cancelled
            cancelled = True
            kwargs["check_cancelled"]()

    def check_cancelled():
        if cancelled:
            raise JobCancelledError

    store = PredictionStore()
    with pytest.raises(JobCancelledError):
        PackageInferenceRunner(store, prediction_client=CancellingClient()).run(runner_session(tmp_path / "recording.edf"), [make_model()], lambda *_: None, check_cancelled)
    assert store.list_for_session("sess-test") == []


def test_runner_keeps_one_prediction_per_model_run(tmp_path):
    (tmp_path / "session").mkdir()
    edf = write_edf(tmp_path / "session" / "recording.edf", ["EEG Fpz-Cz", "C3-M2"])
    first, second = make_model(channel_aliases={"eeg": ("C3-M2",)}), make_model("second-sleep-model", channel_aliases={"eeg": ("C3-M2",)})
    session, store = runner_session(edf), PredictionStore()
    runner = PackageInferenceRunner(store, prediction_client=FakeClient())
    runner.run(session, [first, second], lambda *_: None, lambda: None)
    runner.run(session, [first], lambda *_: None, lambda: None, channel_map={first.id: {"eeg": "EEG Fpz-Cz"}})

    results = store.list_for_session(session.id)
    assert [result.model_id for result in results] == [first.id, second.id, first.id]
    assert len({result.id for result in results}) == 3 and {result.task for result in results} == {"sleep"}
    assert [result.model.get("channel_map") for result in results] == [None, None, {"eeg": "EEG Fpz-Cz"}]


def test_runner_rejects_missing_edf_and_invalid_batch_size(tmp_path):
    session = runner_session(tmp_path / "recording.ndb")
    session.edf = None
    client = FakeClient()
    with pytest.raises(JobExecutionError):
        PackageInferenceRunner(PredictionStore(), prediction_client=client).run(session, [make_model()], lambda *_: None, lambda: None)
    assert client.calls == []
    for batch_size in (0, -1):
        with pytest.raises(ValueError, match="batch size"):
            PackageInferenceRunner(PredictionStore(), prediction_client=client, batch_size=batch_size)


def test_runner_gives_the_worker_a_relabeled_copy_and_records_the_mapping(tmp_path):
    (tmp_path / "session").mkdir()
    edf = write_edf(tmp_path / "session" / "recording.edf", ["EEG Fpz-Cz", "C4-M1"])
    model, session, seen = make_model(channel_aliases={"eeg": ("C3-M2", "C4-M1")}), runner_session(edf), {}

    class InspectingClient(FakeClient):
        def predict(self, model, edf_path, **kwargs):
            seen["path"], seen["labels"] = edf_path, read_edf_labels(edf_path)
            return super().predict(model, edf_path, **kwargs)

    store = PredictionStore()
    PackageInferenceRunner(store, prediction_client=InspectingClient()).run(session, [model], lambda *args: None, lambda: None, channel_map={model.id: {"eeg": "EEG Fpz-Cz"}})
    assert seen["labels"][:2] == ["C3-M2", "unused 0"]
    assert seen["path"] != edf and not seen["path"].exists()
    assert read_edf_labels(edf)[:2] == ["EEG Fpz-Cz", "C4-M1"]
    assert [result.model for result in store.list_for_session(session.id)] == [{**model.provenance(), "channel_map": {"eeg": "EEG Fpz-Cz"}}]


# Relabeled EDF copy for a channel mapping

def test_relabel_changes_only_the_header_labels(tmp_path):
    edf = write_edf(tmp_path / "source.edf", ["EEG Fpz-Cz", "C4-M1", "EOG horizontal"])
    target = tmp_path / "relabeled.edf"
    relabel_edf(edf, target, {"EEG Fpz-Cz": "C3-M2"})
    # pyedflib writes EDF+, which adds an annotation signal.
    assert read_edf_labels(target) == ["C3-M2", "C4-M1", "EOG horizontal", "EDF Annotations"]
    source, copy = edf.read_bytes(), target.read_bytes()
    labels = slice(256, 256 + 4 * 16)
    assert len(source) == len(copy) and source[:labels.start] == copy[:labels.start] and source[labels.stop:] == copy[labels.stop:]
    signals, headers, _ = highlevel.read_edf(str(target))
    assert [header["label"] for header in headers] == ["C3-M2", "C4-M1", "EOG horizontal"]
    assert np.array_equal(signals, highlevel.read_edf(str(edf))[0])


@pytest.mark.parametrize("renames", [{"EEG Fpz-Cz": "a label longer than 16"}, {"EEG Fpz-Cz": "C3–M2"}, {"EEG Fpz-Cz": "C4-M1"}, {"unknown": "C3-M2"}])
def test_relabel_rejects_labels_it_cannot_write(tmp_path, renames):
    edf = write_edf(tmp_path / "source.edf", ["EEG Fpz-Cz", "C4-M1", "EOG horizontal"])
    with pytest.raises(ValueError):
        relabel_edf(edf, tmp_path / "relabeled.edf", renames)


def test_mapped_signal_gets_first_package_name_and_competitors_are_renamed():
    renames = channel_renames(["EEG Fpz-Cz", "C4-M1", "EOG horizontal"], {"eeg": ("C3-M2", "C4-M1")}, {"eeg": "EEG Fpz-Cz"})
    assert renames == {"EEG Fpz-Cz": "C3-M2", "C4-M1": "unused 0"}


# Worker process

@pytest.fixture
def worker_module(monkeypatch):
    # The worker imports the framework. Stub only those imports here; exercise its real error handling without loading any model.
    deployment = ModuleType("sleepwalker.deployment")
    deployment.load_packaged_model = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, deployment.__name__, deployment)
    spec = importlib.util.spec_from_file_location("inference_worker_under_test", Path(runner_module.__file__).with_name("worker.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("error", "code"), [
    (None, None),
    (MemoryError("private allocator details"), "RESOURCE_EXHAUSTED"),
    (torch.OutOfMemoryError("private CUDA allocator details"), "RESOURCE_EXHAUSTED"),
    (RuntimeError("out of memory is only untrusted error text"), "INFERENCE_FAILED"),
    (RuntimeError("private framework failure"), "INFERENCE_FAILED"),
    (ValueError("private model contract"), "MODEL_INCOMPATIBLE"),
    (OSError("private disk error"), "MODEL_INCOMPATIBLE"),
])
def test_worker_returns_typed_results_without_private_details(worker_module, tmp_path, monkeypatch, error, code):
    request_path = tmp_path / "request.json"
    request_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["inference_worker.py", str(request_path)])

    def predict(_request, _output):
        if error:
            raise error

    monkeypatch.setattr(worker_module, "predict", predict)
    if error:
        with pytest.raises(SystemExit) as exit_error:
            worker_module.main()
        assert exit_error.value.code == 1
    else:
        worker_module.main()
    assert json.loads((tmp_path / "response.json").read_text()) == ({"version": 1, "ok": False, "code": code} if error else {"version": 1, "ok": True})


@pytest.fixture
def stub_worker(tmp_path, monkeypatch):
    def create(body):
        path = tmp_path / "stub_worker.py"
        path.write_text(
            "import json, os, subprocess, sys, time\nfrom pathlib import Path\n"
            "request_path = Path(sys.argv[1])\nroot = request_path.parent\n"
            "request = json.loads(request_path.read_text())\n" + body,
            encoding="utf-8",
        )
        monkeypatch.setattr(runner_module, "WORKER_PATH", path)
    return create


@pytest.fixture
def worker_temporary_paths(tmp_path, monkeypatch):
    paths = []
    original = runner_module.TemporaryDirectory

    def create(**kwargs):
        directory = original(dir=tmp_path, **kwargs)
        paths.append(Path(directory.name))
        return directory

    monkeypatch.setattr(runner_module, "TemporaryDirectory", create)
    return paths


def test_client_passes_request_and_cleans_transport_files(make_model_package, tmp_path, stub_worker, worker_temporary_paths):
    path, _ = make_model_package()
    stub_worker(
        "assert request['batch_size'] == 4 and request['device'] == 'cpu'\n"
        "assert request['edf_path'].endswith('recording with spaces.edf')\n"
        "(root / 'predictions.csv').write_text('time,task,valid,prob__wake,prob__n1\\n2025-01-01 00:05:00,sleep,True,0.9,0.1\\n')\n"
        "(root / 'response.json').write_text(json.dumps({'version': 1, 'ok': True}))\n"
    )
    frame = SubprocessInferenceClient().predict(read_model_manifest(path), tmp_path / "recording with spaces.edf", device="cpu", batch_size=4, check_cancelled=lambda: None)
    assert (frame["task"].tolist(), frame["prob__wake"].tolist()) == (["sleep"], [0.9])
    assert len(worker_temporary_paths) == 1 and not worker_temporary_paths[0].exists()


@pytest.mark.parametrize("outcome", ["typed_error", "crash", "killed", "unknown_code", "invalid_json", "invalid_csv"])
def test_client_hides_worker_errors_and_cleans_files(make_model_package, tmp_path, stub_worker, worker_temporary_paths, outcome):
    path, _ = make_model_package()
    code = "print('private/patient/path and internal traceback', file=sys.stderr)\n" + {
        "typed_error": "(root / 'response.json').write_text(json.dumps({'version': 1, 'ok': False, 'code': 'MODEL_INCOMPATIBLE'}))\nsys.exit(1)\n",
        "crash": "sys.exit(2)\n",
        "killed": "os.kill(os.getpid(), 9)\n",
        "unknown_code": "(root / 'response.json').write_text(json.dumps({'version': 1, 'ok': False, 'code': 'UNTRUSTED_CODE'}))\nsys.exit(1)\n",
        "invalid_json": "(root / 'response.json').write_text('broken')\n",
        "invalid_csv": "(root / 'response.json').write_text(json.dumps({'version': 1, 'ok': True}))\n(root / 'predictions.csv').write_text('')\n",
    }[outcome]
    stub_worker(code)
    with pytest.raises(JobExecutionError) as error:
        SubprocessInferenceClient().predict(read_model_manifest(path), tmp_path / "recording.edf", device="cpu", batch_size=1, check_cancelled=lambda: None)
    assert error.value.code == ("MODEL_INCOMPATIBLE" if outcome == "typed_error" else "COMPUTE_UNAVAILABLE")
    assert "private/patient" not in str(error.value)
    assert all(not path.exists() for path in worker_temporary_paths)


def test_worker_resource_error_reaches_public_job_status(make_model_package, tmp_path, stub_worker, worker_temporary_paths):
    path, _ = make_model_package()
    model = read_model_manifest(path)
    stub_worker(
        "print('private/patient/path and allocator details', file=sys.stderr)\n"
        "(root / 'response.json').write_text(json.dumps({'version': 1, 'ok': False, 'code': 'RESOURCE_EXHAUSTED', 'message': 'private details'}))\n"
        "sys.exit(1)\n"
    )
    service = JobService()
    job = service.create(session_id="sess-test", job_type="inference")
    JobExecutor(service).execute(job.id, lambda _progress, check_cancelled: SubprocessInferenceClient().predict(model, tmp_path / "recording.edf", device="cpu", batch_size=1, check_cancelled=check_cancelled))
    with TestClient(create_app(job_service=service, temporary_storage=TemporaryStorage(tmp_path / "server-storage"))) as client:
        response = client.get(f"/api/v1/jobs/{job.id}")
        events = client.get(f"/api/v1/jobs/{job.id}/events")

    assert response.json()["state"] == "failed"
    assert response.json()["error"] == {"code": "RESOURCE_EXHAUSTED", "message": "Inference could not be completed because compute memory was exhausted.", "details": {"model_id": model.id}}
    assert '"code":"RESOURCE_EXHAUSTED"' in events.text
    assert "private" not in response.text and "private" not in events.text
    assert all(not path.exists() for path in worker_temporary_paths)


def test_cancellation_stops_worker_and_its_child_process(make_model_package, tmp_path, stub_worker, worker_temporary_paths):
    path, _ = make_model_package()
    marker, heartbeat = tmp_path / "processes.json", tmp_path / "child-heartbeat"
    child_code = f"import time\nfrom pathlib import Path\npath = Path({str(heartbeat)!r})\nwhile True:\n path.write_text(str(time.monotonic_ns()))\n time.sleep(0.01)\n"
    stub_worker(
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
        f"Path({str(marker)!r}).write_text(json.dumps([os.getpid(), child.pid]))\n"
        "time.sleep(60)\n"
    )
    started = time.monotonic()

    def check_cancelled():
        if marker.exists() and heartbeat.exists():
            raise JobCancelledError
        assert time.monotonic() - started < 5, "Stub worker did not start"

    with pytest.raises(JobCancelledError):
        SubprocessInferenceClient().predict(read_model_manifest(path), tmp_path / "recording.edf", device="cpu", batch_size=1, check_cancelled=check_cancelled)
    # Do not inspect /proc/<pid>: a sandbox may expose host /proc but use a different PID namespace. A stopped heartbeat proves the child stopped.
    time.sleep(0.1)
    last_heartbeat = heartbeat.read_text()
    time.sleep(0.15)
    assert heartbeat.read_text() == last_heartbeat
    assert all(not path.exists() for path in worker_temporary_paths)
