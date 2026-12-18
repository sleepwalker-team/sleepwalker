import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pyedflib import highlevel

from sleepwalker.server.app import create_app, create_local_app, run_in_thread
from sleepwalker.server.core.jobs import JobError, JobExecutor, JobPhase, JobService, JobState
from sleepwalker.server.core.lifecycle import SessionCleanupService, run_session_job
from sleepwalker.server.core.sessions import SessionService
from sleepwalker.server.core.storage import TemporaryStorage
from sleepwalker.server.inference.runner import PackageInferenceRunner
from sleepwalker.server.results.annotations import AnnotationService
from sleepwalker.server.results.exports import Export, ExportService, ExportState
from sleepwalker.server.results.predictions import PredictionResult, PredictionStore

DATA_DIR = Path(__file__).parents[1] / "data"
START = datetime(2026, 10, 12, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def session_api(tmp_path):
    service = SessionService()
    storage = TemporaryStorage(tmp_path / "uploads")
    with TestClient(create_app(session_service=service, temporary_storage=storage)) as client:
        yield client, service, storage


def upload(client, name, content):
    return client.post("/api/v1/sessions", files=[("files", (name, content, "application/octet-stream"))])


def prediction(session_id, model_id="model-a"):
    return PredictionResult(session_id=session_id, model_id=model_id, task="sleep_stage", classes=("wake", "n1"), resolution=30.0, frame=pd.DataFrame({"prediction": ["wake"]}))


def cleanup_service(sessions, jobs, storage, **stores):
    return SessionCleanupService(session_service=sessions, job_service=jobs, storage=storage, prediction_store=stores.get("predictions", PredictionStore()), annotation_service=stores.get("annotations", AnnotationService()), export_service=stores.get("exports", ExportService(storage, PredictionStore(), AnnotationService())))


# App wiring and storage

def test_create_app_wiring(tmp_path, make_model_package) -> None:
    assert create_app().state.model_catalog.list() == []
    make_model_package("sleep-model")
    app = create_local_app(tmp_path, device="cpu", batch_size=16)
    runner = app.state.inference_runner
    assert app.state.model_catalog.get("sleep-model") is not None
    assert isinstance(runner, PackageInferenceRunner) and runner.prediction_store is app.state.prediction_store
    assert (runner.device, runner.batch_size) == ("cpu", 16)


def test_app_cleans_expired_sessions_on_startup() -> None:
    times = iter([START, START + timedelta(hours=3)])
    sessions = SessionService(ttl=timedelta(hours=2), clock=lambda: next(times))
    session = sessions.create(source_files=[])
    with TestClient(create_app(session_service=sessions)):
        assert sessions.peek(session.id) is None


def test_startup_removes_orphan_sessions_but_keeps_known_and_unrelated_files(tmp_path) -> None:
    storage = TemporaryStorage(tmp_path / "uploads")
    app = create_app(temporary_storage=storage)
    known = app.state.session_service.create([])
    known_directory = storage.root / known.id
    known_directory.mkdir()
    orphan = storage.write_json_export(f"sess_{uuid4()}", "export-test", {"test": True})
    note = storage.root / "notes" / "note.txt"
    note.parent.mkdir()
    note.write_text("keep", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    link = storage.root / f"sess_{uuid4()}"
    link.symlink_to(outside, target_is_directory=True)

    with TestClient(app):
        assert not orphan.exists() and known_directory.exists()
        assert note.read_text(encoding="utf-8") == "keep"
        assert link.is_symlink() and outside.exists()


def test_restart_reclaims_previous_server_temporary_session(tmp_path) -> None:
    root = tmp_path / "uploads"
    first = create_app(temporary_storage=TemporaryStorage(root))
    with TestClient(first):
        session = first.state.session_service.create([])
        path = first.state.temporary_storage.write_json_export(session.id, "export-test", {"test": True})
    assert path.exists()

    second = create_app(temporary_storage=TemporaryStorage(root))
    with TestClient(second):
        assert second.state.session_service.list() == [] and not path.exists()


def test_second_server_cannot_claim_live_storage_and_lock_is_released(tmp_path) -> None:
    storage = TemporaryStorage(tmp_path / "uploads")
    first, second = create_app(temporary_storage=storage), create_app(temporary_storage=TemporaryStorage(storage.root))
    with TestClient(first):
        session = first.state.session_service.create([])
        path = storage.write_json_export(session.id, "export-test", {"test": True})
        with pytest.raises(RuntimeError, match="already used"):
            with TestClient(second):
                pass
        assert path.exists()
    with TestClient(second):
        assert not path.exists()


def test_orphan_cleanup_requires_exclusive_ownership(tmp_path) -> None:
    storage = TemporaryStorage(tmp_path / "uploads")
    path = storage.write_json_export(f"sess_{uuid4()}", "export-test", {"test": True})
    with pytest.raises(RuntimeError, match="ownership"):
        storage.cleanup_orphan_sessions(set())
    assert path.exists()


def test_shutdown_waits_for_running_cleanup_before_releasing_ownership() -> None:
    async def scenario():
        started, release, completed = Event(), Event(), Event()

        def cleanup():
            started.set()
            assert release.wait(timeout=3.0)
            completed.set()

        task = asyncio.create_task(run_in_thread(cleanup))
        assert await asyncio.to_thread(started.wait, 1.0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert completed.is_set()

    asyncio.run(scenario())


# Expiry

def test_access_renews_only_sessions_that_have_not_expired() -> None:
    times = iter([START, START + timedelta(hours=2), START + timedelta(minutes=30), START + timedelta(hours=3), START + timedelta(hours=4, seconds=1)])
    service = SessionService(ttl=timedelta(hours=2), clock=lambda: next(times))
    renewed, expired = service.create(source_files=[]), service.create(source_files=[])

    assert service.get(renewed.id) is renewed
    assert (renewed.last_accessed_at, renewed.expires_at) == (START + timedelta(minutes=30), START + timedelta(hours=2, minutes=30))
    assert service.list_expired() == [renewed]
    assert service.get(expired.id) is None
    assert (expired.last_accessed_at, expired.expires_at) == (START + timedelta(hours=2), START + timedelta(hours=4))


def test_expired_session_remains_accessible_while_job_is_active() -> None:
    now = START
    jobs = JobService()
    service = SessionService(clock=lambda: now, active_job_check=jobs.has_active_job)
    session = service.create([])
    jobs.create(session.id, "inference")
    now += timedelta(hours=3)
    assert service.get(session.id) is session and session.expires_at == now + service.ttl


@pytest.mark.parametrize("state", [JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED])
def test_job_completion_starts_a_fresh_session_deadline(state) -> None:
    now = START
    service = SessionService(clock=lambda: now)
    jobs = JobService(on_completion=service.renew_after_job)
    service.active_job_check = jobs.has_active_job
    session = service.create([])
    job = jobs.create(session.id, "inference")
    now += timedelta(hours=3)
    if state == JobState.CANCELLED:
        jobs.request_cancel(job.id)
        jobs.mark_cancelled(job.id)
    else:
        jobs.mark_running(job.id, JobPhase.INFERENCE, "Running")
        jobs.mark_succeeded(job.id) if state == JobState.SUCCEEDED else jobs.mark_failed(job.id, JobError("INFERENCE_FAILED", "failed"))

    assert session.expires_at == now + service.ttl and session.last_accessed_at == session.created_at
    assert service.get(session.id) is session


def test_completed_job_does_not_resurrect_explicitly_deleted_session() -> None:
    service = SessionService()
    jobs = JobService(on_completion=service.renew_after_job)
    session = service.create([])
    job = jobs.create(session.id, "inference")
    service.delete(session.id)
    jobs.request_cancel(job.id)
    jobs.mark_cancelled(job.id)
    assert service.get(session.id) is None


def test_get_rechecks_deadline_if_job_finishes_during_activity_check() -> None:
    now = START
    service = SessionService(clock=lambda: now)
    jobs = JobService(on_completion=service.renew_after_job)
    session = service.create([])
    job = jobs.create(session.id, "inference")
    jobs.mark_running(job.id, JobPhase.INFERENCE, "Running")
    now += timedelta(hours=3)

    def complete_and_check(session_id):
        jobs.mark_succeeded(job.id)
        return jobs.has_active_job(session_id)

    service.active_job_check = complete_and_check
    assert service.get(session.id) is session


def test_cleanup_removes_expired_session_but_keeps_session_with_active_job(tmp_path) -> None:
    times = iter([START, START, START + timedelta(hours=3)])
    sessions = SessionService(ttl=timedelta(hours=2), clock=lambda: next(times))
    jobs, predictions, annotations = JobService(), PredictionStore(), AnnotationService()
    storage = TemporaryStorage(tmp_path / "uploads")
    removable, protected = sessions.create(source_files=[]), sessions.create(source_files=[])
    (storage.root / removable.id).mkdir()
    (storage.root / removable.id / "recording.edf").write_bytes(b"test")
    (storage.root / protected.id).mkdir()
    predictions.add(prediction(removable.id))
    annotations.set_label(session_id=removable.id, task="sleep_stage", start=0.0, label="wake")
    completed = jobs.create(session_id=removable.id, job_type="inference")
    jobs.mark_running(completed.id, phase=JobPhase.LOADING, message="Loading")
    jobs.mark_succeeded(completed.id)
    jobs.create(session_id=protected.id, job_type="inference")

    assert cleanup_service(sessions, jobs, storage, predictions=predictions, annotations=annotations).cleanup_expired() == [removable.id]
    assert sessions.peek(removable.id) is None and jobs.get(completed.id) is None
    assert predictions.list_for_session(removable.id) == [] and annotations.list_edits(removable.id) == []
    assert not (storage.root / removable.id).exists()
    assert sessions.peek(protected.id) is protected and (storage.root / protected.id).exists()


def test_cleanup_rechecks_deadline_when_job_finishes_during_cleanup(tmp_path, monkeypatch) -> None:
    now = START
    sessions = SessionService(clock=lambda: now)
    jobs = JobService(on_completion=sessions.renew_after_job)
    sessions.active_job_check = jobs.has_active_job
    session = sessions.create([])
    job = jobs.create(session.id, "inference")
    jobs.mark_running(job.id, JobPhase.INFERENCE, "Running")
    now += timedelta(hours=3)
    original_check = jobs.has_active_job

    def finish_then_check(session_id):
        jobs.mark_succeeded(job.id)
        return original_check(session_id)

    monkeypatch.setattr(jobs, "has_active_job", finish_then_check)
    assert cleanup_service(sessions, jobs, TemporaryStorage(tmp_path / "uploads")).cleanup_expired() == []
    assert sessions.peek(session.id) is session


def test_cancelled_job_finalizes_requested_session_delete(tmp_path) -> None:
    sessions, jobs = SessionService(), JobService()
    storage = TemporaryStorage(tmp_path / "uploads")
    session = sessions.create(source_files=[])
    (storage.root / session.id).mkdir()
    job = jobs.create(session.id, "inference")
    cleanup = cleanup_service(sessions, jobs, storage)
    calls = []

    cleanup.request_delete(session.id)
    run_session_job(job.id, session.id, lambda *_: calls.append(True), JobExecutor(jobs), cleanup)
    assert not calls and jobs.get(job.id) is None and not (storage.root / session.id).exists()


def test_cleanup_removes_export_metadata_and_file(tmp_path) -> None:
    sessions = SessionService()
    storage = TemporaryStorage(tmp_path / "uploads")
    exports = ExportService(storage, PredictionStore(), AnnotationService())
    session = sessions.create(source_files=[])
    path = storage.write_json_export(session.id, "export-test", {"test": True})
    exports.add(Export(id="export-test", session_id=session.id, job_id="job-test", state=ExportState.READY, mode="results", created_at=session.created_at, expires_at=session.expires_at, size=path.stat().st_size, path=path))

    assert cleanup_service(sessions, JobService(), storage, exports=exports).delete_session(session.id) is True
    assert exports.get("export-test") is None and not path.exists()


# HTTP

def test_session_lifecycle_for_valid_edf(session_api):
    client, service, storage = session_api
    edf_path = DATA_DIR / "signals_01.edf"
    created = upload(client, edf_path.name, edf_path.read_bytes())
    assert created.status_code == 201
    created = created.json()
    session_id = created["id"]

    assert created["last_accessed_at"] == created["created_at"]
    assert (created["state"], created["duration"], created["recording_start"], created["predictions"]) == ("ready", 3600.0, "2025-01-01T00:00:00", [])
    assert "signals" not in created
    assert client.get(f"/api/v1/sessions/{session_id}/signals").json()["signals"] == [
        {"id": "EEG", "label": "EEG", "unit": "uV", "sample_rate": 200.0},
        {"id": "EOG", "label": "EOG", "unit": "uV", "sample_rate": 100.0},
        {"id": "EMG", "label": "EMG", "unit": "uV", "sample_rate": 100.0},
    ]
    assert (storage.root / session_id / edf_path.name).is_file()

    retrieved = client.get(f"/api/v1/sessions/{session_id}").json()
    assert retrieved["expires_at"] > created["expires_at"] and retrieved["last_accessed_at"] >= created["last_accessed_at"]
    assert retrieved | {"expires_at": created["expires_at"], "last_accessed_at": created["last_accessed_at"]} == created

    assert client.delete(f"/api/v1/sessions/{session_id}").status_code == 204
    assert service.peek(session_id) is None and not (storage.root / session_id).exists()
    missing = client.get(f"/api/v1/sessions/{session_id}")
    assert missing.status_code == 404
    assert missing.json() == {"error": {"code": "SESSION_NOT_FOUND", "message": "Session not found.", "details": None}}


def test_get_session_lists_every_prediction_with_its_model(tmp_path) -> None:
    service = SessionService()
    session = service.create(source_files=[])
    predictions = PredictionStore()
    model = {"id": "sleep-model", "name": "sleep-model", "version": "sha256:abc"}
    first = replace(prediction(session.id, "sleep-model"), model=model)
    again = replace(first, id="pred-again", model=model | {"channel_map": {"eeg": "C4-M1"}})
    predictions.add(first)
    predictions.add(again)

    with TestClient(create_app(session_service=service, temporary_storage=TemporaryStorage(tmp_path / "uploads"), prediction_store=predictions)) as client:
        body = client.get(f"/api/v1/sessions/{session.id}").json()

    assert body["state"] == "created" and "models" not in body
    task = {"task": "sleep_stage", "kind": "epoch", "classes": ["wake", "n1"], "background_class": None, "resolution": 30.0}
    assert body["predictions"] == [{"id": first.id, "model": model, **task}, {"id": "pred-again", "model": again.model, **task}]


def test_session_reports_patient_fields_only_as_stated_in_the_edf(session_api, tmp_path):
    client, _, _ = session_api
    path = tmp_path / "patient.edf"
    header = highlevel.make_header(startdate=datetime(2025, 3, 1, 22, 0), sex="F", birthdate="15 jun 1971")
    highlevel.write_edf(str(path), [np.zeros(100)], [highlevel.make_signal_header("EEG", sample_frequency=10)], header=header)
    assert upload(client, path.name, path.read_bytes()).json()["patient"] == {"sex": "F", "age": 53}
    assert upload(client, "signals_01.edf", (DATA_DIR / "signals_01.edf").read_bytes()).json()["patient"] == {}


def test_delete_session_removes_predictions(tmp_path) -> None:
    service = SessionService()
    session = service.create(source_files=[])
    predictions = PredictionStore()
    predictions.add(prediction(session.id))
    with TestClient(create_app(session_service=service, temporary_storage=TemporaryStorage(tmp_path / "uploads"), prediction_store=predictions)) as client:
        assert client.delete(f"/api/v1/sessions/{session.id}").status_code == 204
    assert predictions.list_for_session(session.id) == []


def test_delete_session_waits_for_active_job_before_removing_files(tmp_path) -> None:
    service, jobs = SessionService(), JobService()
    session = service.create(source_files=[])
    storage = TemporaryStorage(tmp_path / "uploads")
    directory = storage.root / session.id
    directory.mkdir()
    job = jobs.create(session.id, "inference")
    app = create_app(session_service=service, temporary_storage=storage, job_service=jobs)

    with TestClient(app) as client:
        assert client.delete(f"/api/v1/sessions/{session.id}").status_code == 204
    assert service.peek(session.id) is None and job.state == JobState.CANCELLING and directory.exists()

    jobs.mark_cancelled(job.id)
    assert app.state.session_cleanup_service.finalize_pending_deletion(session.id) is True
    assert jobs.get(job.id) is None and not directory.exists()


@pytest.mark.parametrize(("name", "content", "message"), [
    ("broken.edf", b"not an EDF file", None),
    ("recording.nif", b"native Nox data", "export other formats such as Nox studies as EDF"),
    ("recording.ndf", b"native Nox data", "export other formats such as Nox studies as EDF"),
])
def test_invalid_study_is_rejected_and_cleaned_up(session_api, name, content, message):
    client, service, storage = session_api
    response = upload(client, name, content)
    assert response.status_code == 422 and response.json()["error"]["code"] == "INVALID_STUDY"
    assert message is None or message in response.json()["error"]["message"]
    assert not service._sessions and {path.name for path in storage.root.iterdir()} == {".server.lock"}


def test_missing_files_returns_invalid_request_error(session_api):
    client, service, storage = session_api
    response = client.post("/api/v1/sessions")
    error = response.json()["error"]
    assert response.status_code == 400 and (error["code"], error["message"]) == ("INVALID_REQUEST", "Request validation failed.")
    assert error["details"]["errors"]
    assert not service._sessions and {path.name for path in storage.root.iterdir()} == {".server.lock"}


def test_file_too_large_removes_session_and_temporary_files(tmp_path) -> None:
    service = SessionService()
    storage = TemporaryStorage(tmp_path / "uploads", max_file_size_bytes=4)
    with TestClient(create_app(session_service=service, temporary_storage=storage)) as client:
        response = upload(client, "recording.edf", b"12345")
    assert response.status_code == 413
    assert response.json() == {"error": {"code": "FILE_TOO_LARGE", "message": "Uploaded file exceeds the maximum allowed size.", "details": {"filename": "recording.edf", "max_size_bytes": 4}}}
    assert not service._sessions and {path.name for path in storage.root.iterdir()} == {".server.lock"}


def test_internal_error_is_hidden_and_session_is_cleaned_up(tmp_path, monkeypatch):
    service = SessionService()
    storage = TemporaryStorage(tmp_path / "uploads")

    async def fail_to_save_files(*_args, **_kwargs):
        raise RuntimeError("internal implementation detail")

    monkeypatch.setattr(storage, "save_files", fail_to_save_files)
    with TestClient(create_app(session_service=service, temporary_storage=storage), raise_server_exceptions=False) as client:
        response = upload(client, "study.edf", b"EDF data")
    assert response.status_code == 500
    assert response.json() == {"error": {"code": "INTERNAL_ERROR", "message": "An unexpected server error occurred.", "details": None}}
    assert "implementation detail" not in response.text
    assert not service._sessions and {path.name for path in storage.root.iterdir()} == {".server.lock"}
