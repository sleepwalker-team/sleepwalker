import hashlib
import json
import shutil
import stat
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import partial
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sleepwalker.server.app import create_app
from sleepwalker.server.core.jobs import JobExecutor, JobService, JobState
from sleepwalker.server.core.lifecycle import run_session_job
from sleepwalker.server.core.sessions import Session, SessionService, SessionState
from sleepwalker.server.core.storage import TemporaryStorage
from sleepwalker.server.inference.catalog import ModelInfo
from sleepwalker.server.recording.study import read_study
from sleepwalker.server.results.annotations import AnnotationService
from sleepwalker.server.results.exports import Export, ExportService, ExportState, ResultExportOptions
from sleepwalker.server.results.predictions import PredictionKind, PredictionResult, PredictionStore
from sleepwalker.server.results.workspace import InvalidWorkspaceError, WorkspaceLimits, inspect_workspace
from tests.server.utils import edf_meta

DATA_DIR = Path(__file__).parents[1] / "data"
CREATED = datetime(2025, 1, 1, tzinfo=timezone.utc)


def session(source=Path("record.edf")) -> Session:
    return Session(id="sess-test", created_at=CREATED, expires_at=CREATED + timedelta(hours=2), last_accessed_at=CREATED, source_files=[source], state=SessionState.READY, edf=edf_meta(duration=60.0))


def sleep_result(session_id="sess-test", kind=PredictionKind.EPOCH, model_id="sleep-model", task="sleep_stage", classes=("wake", "n1"), probabilities=(0.8, 0.2)):
    return PredictionResult(session_id=session_id, model_id=model_id, task=task, classes=classes, resolution=30.0, frame=pd.DataFrame({"time": [15.0]} | {f"prob__{label}": [p] for label, p in zip(classes, probabilities)}), kind=kind)


def export_service(tmp_path, **kwargs) -> ExportService:
    return ExportService(TemporaryStorage(tmp_path / "uploads"), PredictionStore(), AnnotationService(), **kwargs)


def run_export(service, current, mode="results", operation=None):
    jobs = JobService()
    job = jobs.create(current.id, "export")
    export = service.create(current, job.id, mode=mode)
    completed = JobExecutor(jobs).execute(job.id, operation(jobs, job, export) if operation else partial(service.run, export, current, ResultExportOptions()))
    service.finalize(export.id, completed)
    return export, completed


def ready_session(service: SessionService):
    current = service.create(source_files=[])
    current.state, current.edf = SessionState.READY, edf_meta(duration=60.0)
    return current


# JSON result document

def test_builds_portable_result_payload_with_predictions_and_annotations(tmp_path) -> None:
    predictions, annotations = PredictionStore(), AnnotationService()
    predictions.add(replace(sleep_result(), model={"id": "sleep-model", "version": "sha256:abc"}))
    edit = annotations.set_label("sess-test", "sleep_stage", 0.0, "n1")
    payload = ExportService(TemporaryStorage(tmp_path), predictions, annotations, clock=lambda: datetime(2025, 1, 2, 12, 0, tzinfo=timezone.utc)).build_payload(session())

    assert (payload["format"], payload["version"], payload["exported_at"]) == ("sleepwalker-results", 1, "2025-01-02T12:00:00Z")
    assert payload["session"] == {
        "id": "sess-test", "created_at": "2025-01-01T00:00:00Z", "expires_at": "2025-01-01T02:00:00Z", "duration": 60.0,
        "recording_start": "2025-01-01T00:00:00", "patient": {}, "signals": [{"id": "EEG", "label": "EEG", "unit": "uV", "sample_rate": 200.0}],
    }
    result = predictions.list_for_session("sess-test")[0]
    assert payload["models"] == [{"id": "sleep-model", "version": "sha256:abc"}]
    assert payload["predictions"] == [{
        "id": result.id, "model_id": "sleep-model", "model": {"id": "sleep-model", "version": "sha256:abc"}, "task": "sleep_stage", "kind": "epoch", "classes": ["wake", "n1"], "resolution": 30.0,
        "predictions": [{"start": 0.0, "end": 30.0, "label": "wake", "probabilities": {"wake": 0.8, "n1": 0.2}}],
        "corrected": [{"start": 0.0, "end": 30.0, "label": "n1", "source": "human"}],
    }]
    assert payload["corrections"] == [{"id": edit.id, "session_id": "sess-test", "operation": "set_label", "created_at": edit.created_at.isoformat().replace("+00:00", "Z"), "task": "sleep_stage", "start": 0.0, "label": "n1"}]


def test_result_payload_can_omit_probabilities_and_sections(tmp_path) -> None:
    predictions = PredictionStore()
    predictions.add(sleep_result(model_id="arousal-model", task="arousal", classes=("no_arousal", "arousal"), probabilities=(0.1, 0.9)))
    service = ExportService(TemporaryStorage(tmp_path), predictions, AnnotationService())

    task = service.build_payload(session(), ResultExportOptions(probabilities=False))["predictions"][0]
    assert task["predictions"] == [{"start": 0.0, "end": 30.0, "label": "arousal"}]
    assert task["corrected"] == [{"start": 0.0, "end": 30.0, "label": "arousal", "source": "model"}]
    assert set(service.build_payload(session(), ResultExportOptions(predictions=False, corrections=False, metadata=False))) == {"format", "version", "exported_at"}


# Export jobs

def test_cancelled_export_does_not_leave_a_download(tmp_path) -> None:
    service, calls = export_service(tmp_path), []

    def operation(jobs, job, export):
        jobs.request_cancel(job.id)
        return lambda *_: calls.append(True)

    export, cancelled = run_export(service, session(), operation=operation)
    assert not calls and cancelled.state == JobState.CANCELLED
    assert (export.state, export.path, export.size) == (ExportState.CANCELLED, None, None)


@pytest.mark.parametrize("kind", list(PredictionKind))
def test_workspace_contains_sources_results_history_and_checksums(tmp_path, kind) -> None:
    service = export_service(tmp_path)
    source = tmp_path / "record.edf"
    source.write_bytes(b"original study bytes")
    current = session(source)
    model = ModelInfo(id="sleep-model", name="Sleep Stage Model", task="sleep_stage", classes=("wake", "n1"), input_channels=("eeg",), output_resolution=30.0, output_kind=kind, package_path=tmp_path / "sleep-model.swmodel").provenance()
    result = replace(sleep_result(kind=kind), model=model)
    service.prediction_store.add(result)
    annotations = service.annotation_service
    edit = annotations.set_label(current.id, "sleep_stage", 0.0, "n1")
    reverted = annotations.revert(current.id, edit.id)
    annotations.set_label("sess-other", "sleep_stage", 0.0, "wake")

    export, _ = run_export(service, current, mode="workspace")
    assert export.state == ExportState.READY and export.path.name.endswith(".sleepwalker.zip")
    with ZipFile(export.path) as archive:
        assert set(archive.namelist()) == {"manifest.json", "study/source/record.edf", "predictions/0000.json", "annotations/edits.json"}
        manifest = json.loads(archive.read("manifest.json"))
        assert (manifest["format"], manifest["format_version"]) == ("sleepwalker", 2)
        assert manifest["source_files"] == ["study/source/record.edf"]
        assert manifest["prediction_files"] == {result.id: "predictions/0000.json"} and "models" not in manifest
        assert set(manifest["checksums"]) == set(archive.namelist()) - {"manifest.json"}
        for name, checksum in manifest["checksums"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == checksum
        assert archive.read("study/source/record.edf") == source.read_bytes()

        task = json.loads(archive.read("predictions/0000.json"))
        assert (task["id"], task["kind"], task["model_id"]) == (result.id, kind.value, "sleep-model")
        assert task["predictions"][0]["probabilities"] == {"wake": 0.8, "n1": 0.2}
        assert "events" not in task and "corrected" not in task
        edits = json.loads(archive.read("annotations/edits.json"))
        assert [item["id"] for item in edits] == [edit.id, reverted.id] and edits[1]["reverted_edit_id"] == edit.id
        assert task["model"] == model and "package_path" not in task["model"]

    payload = service.build_payload(current)
    assert ("events" in payload["predictions"][0]) == (kind == PredictionKind.EVENT) and "corrected" in payload["predictions"][0]
    assert payload["models"] == [model]
    assert "corrected" not in service.build_payload(current, ResultExportOptions(corrections=False))["predictions"][0]
    assert "models" not in service.build_payload(current, ResultExportOptions(metadata=False))


def test_workspace_cancel_during_copy_removes_partial_archive(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("sleepwalker.server.core.storage.UPLOAD_CHUNK_SIZE", 4)
    service = export_service(tmp_path)
    source = tmp_path / "record.edf"
    source.write_bytes(b"original study bytes")
    current = session(source)

    def operation(jobs, job, export):
        checks = []

        def run(report_progress, check_cancelled):
            def cancel_during_copy():
                checks.append(True)
                if len(checks) == 6:
                    jobs.request_cancel(job.id)
                check_cancelled()

            service.run(export, current, ResultExportOptions(), report_progress, cancel_during_copy)
        return run

    export, cancelled = run_export(service, current, mode="workspace", operation=operation)
    assert cancelled.state == JobState.CANCELLED and export.state == ExportState.CANCELLED
    assert list((service.storage.root / current.id / "exports").iterdir()) == []
    assert source.read_bytes() == b"original study bytes"


def test_workspace_failure_with_missing_source_has_safe_job_error(tmp_path) -> None:
    export, failed = run_export(export_service(tmp_path), session(tmp_path / "missing.edf"), mode="workspace")
    assert failed.state == JobState.FAILED and failed.error.code == "EXPORT_FAILED"
    assert str(tmp_path) not in failed.error.message
    assert (export.state, export.path) == (ExportState.FAILED, None)


def test_export_finalization_tolerates_completed_session_cleanup(tmp_path) -> None:
    service, current = export_service(tmp_path), session()
    jobs = JobService()
    job = jobs.create(current.id, "export")
    export = service.create(current, job.id)
    completed = JobExecutor(jobs).execute(job.id, partial(service.run, export, current, ResultExportOptions()))
    service.storage.delete_session(current.id)
    service.delete_session(current.id)
    assert service.finalize(export.id, completed) is None
    assert not (service.storage.root / current.id).exists()


# Export endpoints

def test_result_export_lifecycle_and_download(tmp_path) -> None:
    sessions = SessionService()
    current = ready_session(sessions)
    with TestClient(create_app(session_service=sessions, temporary_storage=TemporaryStorage(tmp_path / "uploads"))) as client:
        created = client.post(f"/api/v1/sessions/{current.id}/exports", json={"mode": "results", "include": {"predictions": True, "probabilities": True, "corrections": True, "metadata": True}})
        assert created.status_code == 202 and created.json()["state"] == "queued"
        status = client.get(f"/api/v1/exports/{created.json()['id']}")
        download = client.get(f"/api/v1/exports/{created.json()['id']}/download")

    assert status.json()["state"] == "ready" and status.json()["size"] > 0
    assert download.status_code == 200 and download.headers["content-type"] == "application/json"
    body = download.json()
    assert (body["format"], body["session"]["id"], body["predictions"], body["corrections"]) == ("sleepwalker-results", current.id, [], [])


def test_workspace_download_and_session_delete(tmp_path) -> None:
    sessions = SessionService()
    current = ready_session(sessions)
    current.source_files = [tmp_path / "record.edf"]
    current.source_files[0].write_bytes(b"test recording")
    storage = TemporaryStorage(tmp_path / "uploads")

    with TestClient(create_app(session_service=sessions, temporary_storage=storage)) as client:
        export_id = client.post(f"/api/v1/sessions/{current.id}/exports", json={"mode": "workspace"}).json()["id"]
        status = client.get(f"/api/v1/exports/{export_id}").json()
        assert (status["state"], status["mode"]) == ("ready", "workspace")
        download = client.get(f"/api/v1/exports/{export_id}/download")
        assert download.headers["content-type"] == "application/zip" and ".sleepwalker.zip" in download.headers["content-disposition"]
        with ZipFile(BytesIO(download.content)) as archive:
            assert archive.read("study/source/record.edf") == b"test recording"

        assert client.delete(f"/api/v1/sessions/{current.id}").status_code == 204
        assert client.get(f"/api/v1/exports/{export_id}").status_code == 404
        assert client.get(f"/api/v1/exports/{export_id}/download").status_code == 404
    assert not (storage.root / current.id).exists()


@pytest.mark.parametrize("payload", [{}, {"mode": "pdf"}, {"mode": "workspace", "include": {"metadata": False}}, {"mode": "workspace", "include": {"probabilities": False}}])
def test_export_rejects_unknown_mode_or_incomplete_workspace(payload) -> None:
    sessions = SessionService()
    current = ready_session(sessions)
    with TestClient(create_app(session_service=sessions)) as client:
        response = client.post(f"/api/v1/sessions/{current.id}/exports", json=payload)
    assert response.status_code == 400 and response.json()["error"]["code"] == "INVALID_REQUEST"


def test_export_endpoints_reject_unknown_or_busy_targets() -> None:
    sessions, jobs = SessionService(), JobService()
    current = ready_session(sessions)
    active = jobs.create(current.id, "inference")
    app = create_app(session_service=sessions, job_service=jobs)
    app.state.export_service.add(Export(id="export-test", session_id="sess-test", job_id="job-test", state=ExportState.QUEUED, mode="results", created_at=CREATED, expires_at=CREATED))

    with TestClient(app) as client:
        unknown_session = client.post("/api/v1/sessions/sess-unknown/exports", json={"mode": "results"})
        busy = client.post(f"/api/v1/sessions/{current.id}/exports", json={"mode": "results"})
        unknown_export = client.get("/api/v1/exports/export-unknown")
        not_ready = client.get("/api/v1/exports/export-test/download")

    assert (unknown_session.status_code, unknown_session.json()["error"]["code"]) == (404, "SESSION_NOT_FOUND")
    assert busy.status_code == 409
    assert busy.json()["error"] == {"code": "JOB_ALREADY_RUNNING", "message": "Session already has an active job.", "details": {"job_id": active.id, "state": "queued"}}
    assert (unknown_export.status_code, unknown_export.json()["error"]["code"]) == (404, "EXPORT_NOT_FOUND")
    assert not_ready.status_code == 409
    assert not_ready.json()["error"] == {"code": "EXPORT_NOT_READY", "message": "Export is not ready for download.", "details": {"state": "queued"}}


# Workspace import

def bundle(tmp_path, kind=PredictionKind.EPOCH, *, epoch_start=0.0, epoch_resolution=30.0, model_event=None, redo=False, runs=1):
    storage = TemporaryStorage(tmp_path / "export")
    app = create_app(temporary_storage=storage)
    current = app.state.session_service.create([])
    current.state, current.source_files = SessionState.READY, [DATA_DIR / "signals_01.edf"]
    current.edf = read_study(current.source_files)
    task = "sleep_stage" if kind == PredictionKind.EPOCH else "arousal"
    resolution = epoch_resolution if kind == PredictionKind.EPOCH else 1.0
    model = {"id": "model-test", "name": "Model test", "task": task, "classes": ["negative", "positive"], "output_kind": kind.value, "output_resolution": resolution, "version": "sha256:abc"}
    # Prediction IDs are named after the task, so tests can name model events; further runs of the same model get a suffix.
    for run in range(runs):
        app.state.prediction_store.add(PredictionResult(
            session_id=current.id, model_id="model-test", task=task, classes=("negative", "positive"), resolution=resolution, kind=kind, model=model, id=task if run == 0 else f"{task}-{run + 1}",
            frame=pd.DataFrame({"time": [epoch_start + epoch_resolution / 2], "prob__negative": [0.1], "prob__positive": [0.9]}),
        ))
    annotations = app.state.annotation_service
    if kind == PredictionKind.EPOCH:
        edit = annotations.set_label(current.id, task, epoch_start, "negative")
        undo = annotations.revert(current.id, edit.id)
        if redo:
            annotations.revert(current.id, undo.id)
    else:
        edit = annotations.add_event(current.id, task, 12.0, 18.0, "positive")
        annotations.revert(current.id, annotations.delete_event(current.id, task, edit.event_id).id)
        if model_event:
            annotations.delete_event(current.id, task, model_event)

    documents, sources = app.state.export_service.build_workspace_documents(current)
    path = storage.write_workspace_export(current.id, "export-test", documents, sources, lambda: None)
    return path, current, app.state.export_service.build_payload(current)


def alter_bundle(path, target, change, update_checksums=True):
    with ZipFile(path) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    change(contents)
    if update_checksums:
        manifest = json.loads(contents["manifest.json"])
        manifest["checksums"] = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items() if name != "manifest.json"}
        contents["manifest.json"] = json.dumps(manifest).encode()
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    return target


def edit_json(contents, name, change):
    document = json.loads(contents[name])
    change(document)
    contents[name] = json.dumps(document).encode()


def edit_bundle(tmp_path, source, name, change):
    return alter_bundle(source, tmp_path / "altered.zip", lambda contents: edit_json(contents, name, change))


def prepare_import(tmp_path, workspace):
    app = create_app(temporary_storage=TemporaryStorage(tmp_path / "import"))
    current = app.state.session_service.create([])
    current.state = SessionState.PROCESSING
    directory = app.state.temporary_storage.root / current.id
    directory.mkdir()
    path = directory / "workspace.zip"
    shutil.copyfile(workspace, path)
    app.state.workspace_import_service.inspect(path)
    return app, current, app.state.job_service.create(current.id, "import"), path


def run_import(app, current, job, path, check_cancelled=None):
    def operation(report_progress, cancelled):
        app.state.workspace_import_service.run(current, path, report_progress, check_cancelled(cancelled) if check_cancelled else cancelled)

    run_session_job(job.id, current.id, operation, app.state.job_executor, app.state.session_cleanup_service, success_message="Import completed", on_finished=partial(app.state.workspace_import_service.finalize, current))


def imported(tmp_path, workspace):
    app, current, job, path = prepare_import(tmp_path, workspace)
    run_import(app, current, job, path)
    return app, current, job


def without_human_ids(predictions):
    """Human event IDs are reassigned on import."""
    return [{**task, "corrected": [{k: v for k, v in e.items() if k != "id" or e["source"] == "model"} for e in task["corrected"]]} for task in predictions]


@pytest.mark.parametrize("kind", list(PredictionKind))
def test_workspace_round_trip_restores_results_and_remaps_annotation_references(tmp_path, kind):
    workspace, original, payload = bundle(tmp_path, kind)
    app, current, job, path = prepare_import(tmp_path, workspace)
    run_import(app, current, job, path)

    assert (job.state, job.message, current.state) == (JobState.SUCCEEDED, "Import completed", SessionState.READY)
    assert current.id != original.id and current.created_at > original.created_at
    assert current.edf["start"] == original.edf["start"]
    assert current.source_files[0].read_bytes() == original.source_files[0].read_bytes()
    assert not path.exists()
    restored = app.state.export_service.build_payload(current)
    assert without_human_ids(restored["predictions"]) == without_human_ids(payload["predictions"])
    edits = restored["corrections"]
    assert {edit["id"] for edit in payload["corrections"]}.isdisjoint(edit["id"] for edit in edits)
    assert {edit["session_id"] for edit in edits} == {current.id}
    assert edits[-1]["reverted_edit_id"] == edits[-2]["id"]
    snapshot = app.state.annotation_service.snapshot(current.id)
    if kind == PredictionKind.EPOCH:
        assert snapshot.labels == []
    else:
        assert edits[0]["event_id"] == edits[1]["event_id"] != payload["corrections"][0]["event_id"]
        assert len(snapshot.events) == 1
    assert app.state.model_catalog.list() == []


def test_workspace_keeps_restored_edits_and_deleted_model_events(tmp_path):
    app, current, job = imported(tmp_path, bundle(tmp_path, redo=True)[0])
    assert job.state == JobState.SUCCEEDED and len(app.state.annotation_service.snapshot(current.id).labels) == 1

    # The only interval, 14.5-15.5 s, is a model event.
    app, current, job = imported(tmp_path / "events", bundle(tmp_path / "events", PredictionKind.EVENT, model_event="model:arousal:14500")[0])
    assert job.state == JobState.SUCCEEDED
    assert [edit.event_id for edit in app.state.annotation_service.snapshot(current.id).deleted_events] == ["model:arousal:14500"]


@pytest.mark.parametrize(("start", "resolution"), [(35.0, 10.0), (25.0, 5.0), (300.0, 30.0)])
def test_workspace_round_trip_preserves_shifted_epoch_edits(tmp_path, start, resolution):
    workspace, _, payload = bundle(tmp_path, epoch_start=start, epoch_resolution=resolution)
    app, current, job = imported(tmp_path, workspace)
    assert job.state == JobState.SUCCEEDED, job.error
    restored = app.state.export_service.build_payload(current)
    assert without_human_ids(restored["predictions"]) == without_human_ids(payload["predictions"])
    assert [edit["start"] for edit in restored["corrections"] if edit["operation"] == "set_label"] == [start]
    assert app.state.annotation_service.snapshot(current.id).labels == []


def test_workspace_canonicalizes_roundoff_in_epoch_edits(tmp_path):
    workspace = edit_bundle(tmp_path, bundle(tmp_path, epoch_start=35, epoch_resolution=10)[0], "annotations/edits.json", lambda edits: edits[0].update(start=35.0000001))
    app, current, job = imported(tmp_path, workspace)
    assert job.state == JobState.SUCCEEDED, job.error
    assert app.state.annotation_service.list_edits(current.id)[0].start == 35.0


@pytest.mark.parametrize("mutation", ["checksum", "probabilities", "revert-reference", "unknown model event"] + [f"epoch edit at {start}" for start in (0.0, 30.0, 35.1, 40.0, 45.0)])
def test_invalid_workspace_data_fails_job_and_removes_restored_data(tmp_path, mutation):
    if mutation == "unknown model event":
        source = bundle(tmp_path, PredictionKind.EVENT, model_event="model:arousal:14500")[0]
    else:
        source = bundle(tmp_path, epoch_start=35, epoch_resolution=10)[0] if mutation.startswith("epoch") else bundle(tmp_path)[0]

    def change(contents):
        if mutation == "checksum":
            contents["study/source/signals_01.edf"] = b"corrupt recording"
        elif mutation == "probabilities":
            edit_json(contents, "predictions/0000.json", lambda data: data["predictions"][0]["probabilities"].pop("positive"))
        elif mutation == "revert-reference":
            edit_json(contents, "annotations/edits.json", lambda data: data[-1].update(reverted_edit_id="edit-missing"))
        elif mutation == "unknown model event":
            edit_json(contents, "annotations/edits.json", lambda edits: edits[-1].update(event_id="model:arousal:99000"))
        else:
            edit_json(contents, "annotations/edits.json", lambda edits: edits[0].update(start=float(mutation.rsplit(" ", 1)[1])))

    app, current, job = imported(tmp_path, alter_bundle(source, tmp_path / "altered.zip", change, mutation != "checksum"))
    assert (job.state, job.error.code, current.state) == (JobState.FAILED, "INVALID_BUNDLE", SessionState.FAILED)
    assert current.source_files == []
    assert app.state.prediction_store.list_for_session(current.id) == [] and app.state.annotation_service.list_edits(current.id) == []
    assert not (app.state.temporary_storage.root / current.id).exists()


@pytest.mark.parametrize("name", ["../outside.edf", "/outside.edf", "study/../outside.edf", "study\\source\\x.edf", "missing member"])
def test_workspace_rejects_unsafe_or_incomplete_archives(tmp_path, name):
    workspace = bundle(tmp_path)[0]
    change = (lambda contents: contents.pop("annotations/edits.json")) if name == "missing member" else (lambda contents: contents.update({name: b"unsafe"}))
    with pytest.raises(InvalidWorkspaceError):
        inspect_workspace(alter_bundle(workspace, tmp_path / "altered.zip", change), WorkspaceLimits())
    assert not (tmp_path / "outside.edf").exists()
    with pytest.raises(InvalidWorkspaceError, match="uncompressed size"):
        inspect_workspace(workspace, WorkspaceLimits(max_total_bytes=1024))


def test_workspace_rejects_symlink_entry(tmp_path):
    path = tmp_path / "symlink.zip"
    entry = ZipInfo("study/source/link.edf")
    entry.create_system = 3
    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(path, "w") as archive:
        archive.writestr(entry, "../../outside.edf")
    with pytest.raises(InvalidWorkspaceError):
        inspect_workspace(path, WorkspaceLimits())


def test_cancelled_import_cleans_up_partially_extracted_sources(tmp_path):
    app, current, job, path = prepare_import(tmp_path, bundle(tmp_path)[0])
    source_path = app.state.temporary_storage.root / current.id / "source" / "signals_01.edf"
    checks = []

    def cancel_during_extraction(check_cancelled):
        def check():
            if source_path.exists():
                checks.append(True)
                if len(checks) == 2:
                    app.state.job_service.request_cancel(job.id)
            check_cancelled()
        return check

    run_import(app, current, job, path, cancel_during_extraction)
    assert (job.state, current.state) == (JobState.CANCELLED, SessionState.FAILED)
    assert not source_path.exists() and not path.exists()


def test_session_deletion_cancels_import_and_removes_job_and_files(tmp_path):
    app, current, job, path = prepare_import(tmp_path, bundle(tmp_path)[0])
    assert app.state.session_cleanup_service.request_delete(current.id) is True
    run_import(app, current, job, path)
    assert app.state.job_service.get(job.id) is None and app.state.session_service.peek(current.id) is None
    assert not path.exists()


def test_empty_workspace_restores_study_without_models_or_annotations(tmp_path):
    def change(contents):
        contents.pop("predictions/0000.json")
        contents["annotations/edits.json"] = b"[]"
        edit_json(contents, "manifest.json", lambda data: data.update(prediction_files={}))

    app, current, job = imported(tmp_path, alter_bundle(bundle(tmp_path)[0], tmp_path / "empty.zip", change))
    assert (job.state, current.state, current.edf["duration_s"]) == (JobState.SUCCEEDED, SessionState.READY, 3600.0)
    assert app.state.prediction_store.list_for_session(current.id) == [] and app.state.annotation_service.list_edits(current.id) == []


def test_import_preserves_original_model_for_reexport(tmp_path):
    workspace = edit_bundle(tmp_path, bundle(tmp_path)[0], "predictions/0000.json", lambda prediction: prediction["model"].update(name="Original model", version="v1"))
    app, current, job = imported(tmp_path, workspace)
    assert job.state == JobState.SUCCEEDED
    model = app.state.export_service.build_workspace_documents(current)[0]["predictions/0000.json"]["model"]
    assert (model["name"], model["version"]) == ("Original model", "v1")


def test_workspace_with_several_runs_of_one_model_round_trips(tmp_path):
    workspace, _, payload = bundle(tmp_path, PredictionKind.EVENT, model_event="model:arousal-2:14500", runs=2)
    app, current, job = imported(tmp_path, workspace)
    assert job.state == JobState.SUCCEEDED, job.error
    restored = app.state.export_service.build_payload(current)
    assert [prediction["id"] for prediction in restored["predictions"]] == ["arousal", "arousal-2"]
    assert without_human_ids(restored["predictions"]) == without_human_ids(payload["predictions"])
    # The deleted model event belongs to the second run only.
    assert ["model:arousal:14500" in [entry.get("id") for entry in prediction["corrected"]] for prediction in restored["predictions"]] == [True, False]


def test_long_import_renews_expiry_before_job_completion(tmp_path, monkeypatch):
    app, current, job, path = prepare_import(tmp_path, bundle(tmp_path)[0])
    current.expires_at = current.created_at - timedelta(seconds=1)
    mark_succeeded = app.state.job_service.mark_succeeded

    def complete_and_cleanup(job_id, message):
        completed = mark_succeeded(job_id, message)
        assert app.state.session_cleanup_service.cleanup_expired() == []
        return completed

    monkeypatch.setattr(app.state.job_service, "mark_succeeded", complete_and_cleanup)
    run_import(app, current, job, path)
    assert current.state == SessionState.READY and app.state.session_service.get(current.id) is current


def test_import_http_lifecycle_and_repeated_imports(tmp_path):
    workspace, original, expected = bundle(tmp_path, PredictionKind.EVENT)
    ids, edit_ids = [], []
    with TestClient(create_app(temporary_storage=TemporaryStorage(tmp_path / "http-import"))) as client:
        for _ in range(2):
            created = client.post("/api/v1/sessions/import", files={"bundle": (workspace.name, workspace.read_bytes(), "application/zip")})
            assert created.status_code == 202 and created.json()["type"] == "import"
            session_id = created.json()["session_id"]
            ids.append(session_id)
            assert client.get(f"/api/v1/jobs/{created.json()['id']}").json()["state"] == "succeeded"
            restored = client.get(f"/api/v1/sessions/{session_id}").json()
            assert (restored["state"], restored["duration"]) == ("ready", original.edf["duration_s"])
            assert client.get(f"/api/v1/sessions/{session_id}/predictions/arousal").json()["predictions"] == expected["predictions"][0]["predictions"]
            assert client.get(f"/api/v1/sessions/{session_id}/signals/EEG?start=0&end=1&max_points=10").status_code == 200
            corrections = client.get(f"/api/v1/sessions/{session_id}/corrections").json()
            assert (len(corrections["edits"]), len(corrections["events"]), corrections["labels"]) == (3, 1, [])
            edit_ids.append({edit["edit_id"] for edit in corrections["edits"]})
            exported = client.post(f"/api/v1/sessions/{session_id}/exports", json={"mode": "workspace"})
            assert exported.status_code == 202 and client.get(f"/api/v1/exports/{exported.json()['id']}").json()["state"] == "ready"

    assert ids[0] != ids[1] and edit_ids[0].isdisjoint(edit_ids[1])


@pytest.mark.parametrize(("case", "status", "code"), [("not a zip", 400, "INVALID_BUNDLE"), ("newer version", 422, "UNSUPPORTED_FORMAT_VERSION"), ("too large", 413, "FILE_TOO_LARGE")])
def test_import_http_rejects_invalid_uploads_and_cleans_up(tmp_path, case, status, code):
    storage = TemporaryStorage(tmp_path / "uploads", **({"max_file_size_bytes": 4} if case == "too large" else {}))
    content = b"not a zip" if case != "newer version" else edit_bundle(tmp_path, bundle(tmp_path)[0], "manifest.json", lambda data: data.update(format_version=3)).read_bytes()
    app = create_app(temporary_storage=storage)
    with TestClient(app) as client:
        response = client.post("/api/v1/sessions/import", files={"bundle": ("upload.zip", content, "application/zip")})
    assert response.status_code == status and response.json()["error"]["code"] == code
    assert app.state.session_service.list() == []
    assert {path.name for path in storage.root.iterdir()} == {".server.lock"}
