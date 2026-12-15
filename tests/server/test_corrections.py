from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sleepwalker.server.app import create_app
from sleepwalker.server.core.sessions import SessionService, SessionState
from sleepwalker.server.results.annotations import AnnotationEditNotFoundError, AnnotationService
from sleepwalker.server.results.predictions import PredictionKind, PredictionResult, PredictionStore
from tests.server.utils import edf_meta

AROUSAL = dict(task="arousal", classes=("no_arousal", "arousal"), kind=PredictionKind.EVENT)
DESATURATION = dict(task="desaturation", classes=("desaturation", "no desaturation"), resolution=10, starts=(35.0, 55.0))


def correction_app(*, task="sleep_stage", classes=("wake", "n1", "n2", "n3", "rem"), kind=PredictionKind.EPOCH, resolution=30.0, starts=(0.0, 30.0, 60.0, 90.0)):
    sessions = SessionService()
    session = sessions.create(source_files=[])
    session.state, session.edf = SessionState.READY, edf_meta(duration=120.0)
    store = PredictionStore()
    frame = pd.DataFrame({"time": [start + resolution / 2 for start in starts]} | {f"prob__{label}": [float(index == 0)] * len(starts) for index, label in enumerate(classes)})
    store.add(PredictionResult(session_id=session.id, model_id=f"{task}-model", task=task, classes=classes, resolution=resolution, frame=frame, kind=kind, id=task))
    annotations = AnnotationService()
    return create_app(session_service=sessions, prediction_store=store, annotation_service=annotations), session, annotations


# Edit list

def test_snapshot_keeps_history_and_resolved_state_consistent() -> None:
    service = AnnotationService()
    label = service.set_label("sess-test", "sleep_stage", 30.0, "n2")
    event = service.add_event("sess-test", "arousal", 12.0, 18.0, "arousal")
    snapshot = service.snapshot("sess-test")
    service.set_label("sess-test", "sleep_stage", 30.0, "n3")
    service.delete_event("sess-test", "arousal", event.event_id)

    assert (snapshot.edits, snapshot.labels, snapshot.events) == ([label, event], [label], [event])
    current = service.snapshot("sess-test")
    assert len(current.edits) == 4 and current.labels[0].label == "n3" and current.events == []
    assert [edit.event_id for edit in current.deleted_events] == [event.event_id]


def test_reverting_a_revert_restores_the_edit_until_it_is_reverted_again() -> None:
    service = AnnotationService()
    label = service.set_label("sess-test", "sleep_stage", 30.0, "n3")
    undo = service.revert("sess-test", label.id)
    redo = service.revert("sess-test", undo.id)
    assert service.snapshot("sess-test").labels == [label]
    with pytest.raises(AnnotationEditNotFoundError):
        service.revert("sess-test", undo.id)

    service.revert("sess-test", label.id)
    assert service.snapshot("sess-test").labels == []
    service.revert("sess-test", redo.id)
    assert service.snapshot("sess-test").labels == []


def test_deleting_a_session_removes_only_its_edits() -> None:
    service = AnnotationService()
    service.set_label("sess-test", "sleep_stage", 0.0, "wake")
    other = service.set_label("sess-other", "sleep_stage", 0.0, "n1")
    assert service.delete_session("sess-test") == 1
    assert service.list_edits("sess-test") == [] and service.list_edits("sess-other") == [other]


# Epoch labels

def test_label_history_resolves_without_changing_model_predictions() -> None:
    app, session, _ = correction_app()
    store = app.state.prediction_store
    result = store.get(session.id, "sleep_stage")
    store.delete_session(session.id)
    store.add(replace(result, frame=pd.DataFrame({"time": [45.0], "prob__wake": [0.05], "prob__n1": [0.05], "prob__n2": [0.8], "prob__n3": [0.05], "prob__rem": [0.05]})))
    url = f"/api/v1/sessions/{session.id}/corrections"

    with TestClient(app) as client:
        assert client.get(url).json() == {"edits": [], "labels": [], "events": [], "deleted_events": []}
        original = client.get(f"/api/v1/sessions/{session.id}/predictions/sleep_stage").json()
        first = client.post(url, json={"operation": "set_label", "task": "sleep_stage", "start": 30.0, "label": "n1"})
        assert first.status_code == 201 and first.json()["edit_id"].startswith("edit_") and first.json()["operation"] == "set_label"
        first = first.json()
        second = client.post(url, json={"operation": "set_label", "task": "sleep_stage", "start": 30.0, "label": "n3"}).json()
        assert client.get(url).json() == {"edits": [first, second], "labels": [second], "events": [], "deleted_events": []}

        revert_second = client.post(url, json={"operation": "revert", "edit_id": second["edit_id"]}).json()
        assert client.get(url).json()["labels"] == [first]
        revert_first = client.post(url, json={"operation": "revert", "edit_id": first["edit_id"]}).json()
        resolved = client.get(url).json()
        assert resolved["labels"] == [] and resolved["edits"] == [first, second, revert_second, revert_first]
        assert client.get(f"/api/v1/sessions/{session.id}/predictions/sleep_stage").json() == original
        assert original["predictions"][0]["label"] == "n2"


@pytest.mark.parametrize("start", [35.0, 35.0000001, 34.9999999, 55.0])
def test_set_label_accepts_actual_shifted_epochs_and_stores_canonical_start(start):
    app, session, annotations = correction_app(**DESATURATION)
    original = app.state.prediction_store.get(session.id, "desaturation").frame.copy()
    with TestClient(app) as client:
        response = client.post(f"/api/v1/sessions/{session.id}/corrections", json={"operation": "set_label", "task": "desaturation", "start": start, "label": "desaturation"})
    expected = 35.0 if start < 40 else 55.0
    assert response.status_code == 201, response.text
    assert response.json()["start"] == annotations.snapshot(session.id).labels[0].start == expected
    pd.testing.assert_frame_equal(app.state.prediction_store.get(session.id, "desaturation").frame, original)


@pytest.mark.parametrize(("setup", "start"), [(DESATURATION, start) for start in (0.0, 30.0, 35.1, 40.0, 45.0, 65.0, 115.0)] + [({"starts": ()}, 0.0)])
def test_set_label_rejects_nonexistent_epochs_including_context_and_prediction_gaps(setup, start):
    app, session, annotations = correction_app(**setup)
    task = setup.get("task", "sleep_stage")
    with TestClient(app) as client:
        response = client.post(f"/api/v1/sessions/{session.id}/corrections", json={"operation": "set_label", "task": task, "start": start, "label": "desaturation" if task == "desaturation" else "n3"})
    assert response.status_code == 400 and response.json()["error"]["code"] == "INVALID_REQUEST"
    assert annotations.snapshot(session.id).labels == []


def test_roundoff_does_not_create_separate_annotation_positions_and_revert_still_works():
    app, session, annotations = correction_app(resolution=10, starts=(35.0,))
    with TestClient(app) as client:
        for start, label in [(35.0, "n3"), (35.0000001, "wake")]:
            response = client.post(f"/api/v1/sessions/{session.id}/corrections", json={"operation": "set_label", "task": "sleep_stage", "start": start, "label": label})
            assert response.status_code == 201
        assert [edit.label for edit in annotations.snapshot(session.id).labels] == ["wake"]
        reverted = client.post(f"/api/v1/sessions/{session.id}/corrections", json={"operation": "revert", "edit_id": response.json()["edit_id"]})
    assert reverted.status_code == 201
    assert annotations.snapshot(session.id).labels[0].label == "n3"


def test_a_revert_can_be_reverted_once_through_the_api() -> None:
    app, session, annotations = correction_app()
    url = f"/api/v1/sessions/{session.id}/corrections"
    with TestClient(app) as client:
        label = client.post(url, json={"operation": "set_label", "task": "sleep_stage", "start": 30.0, "label": "n3"}).json()
        undo = client.post(url, json={"operation": "revert", "edit_id": label["edit_id"]}).json()
        redo = client.post(url, json={"operation": "revert", "edit_id": undo["edit_id"]})
        again = client.post(url, json={"operation": "revert", "edit_id": undo["edit_id"]})
    assert (redo.status_code, again.status_code) == (201, 404)
    assert [edit.label for edit in annotations.snapshot(session.id).labels] == ["n3"]


# Events

def test_event_deletions_and_reverts_resolve_through_the_api() -> None:
    app, session, _ = correction_app(**AROUSAL)
    url = f"/api/v1/sessions/{session.id}/corrections"
    with TestClient(app) as client:
        first = client.post(url, json={"operation": "add_event", "task": "arousal", "start": 10.0, "end": 20.0, "label": "arousal"}).json()
        second = client.post(url, json={"operation": "add_event", "task": "arousal", "start": 30.0, "end": 40.0, "label": "arousal"}).json()
        deleted = client.post(url, json={"operation": "delete_event", "task": "arousal", "event_id": first["event_id"]}).json()
        after_delete = client.get(url).json()
        assert (after_delete["edits"], after_delete["labels"], after_delete["events"]) == ([first, second, deleted], [], [second])

        revert_delete = client.post(url, json={"operation": "revert", "edit_id": deleted["edit_id"]})
        assert revert_delete.status_code == 201 and revert_delete.json()["reverted_edit_id"] == deleted["edit_id"]
        assert client.get(url).json()["events"] == [first, second]
        revert_second = client.post(url, json={"operation": "revert", "edit_id": second["edit_id"]}).json()
        resolved = client.get(url).json()
        assert resolved["events"] == [first] and resolved["edits"] == [first, second, deleted, revert_delete.json(), revert_second]


def test_model_event_can_be_deleted_once_and_restored() -> None:
    # Every interval predicts "arousal" (index 0), so the whole recording is one model event.
    app, session, annotations = correction_app(task="arousal", classes=("arousal", "no_arousal"), kind=PredictionKind.EVENT)
    url = f"/api/v1/sessions/{session.id}/corrections"
    with TestClient(app) as client:
        event_id = client.get(f"/api/v1/sessions/{session.id}/predictions/arousal").json()["events"][0]["id"]
        unknown = client.post(url, json={"operation": "delete_event", "task": "arousal", "event_id": "model:arousal:5000"})
        deleted = client.post(url, json={"operation": "delete_event", "task": "arousal", "event_id": event_id})
        again = client.post(url, json={"operation": "delete_event", "task": "arousal", "event_id": event_id})
        listed = client.get(url).json()["deleted_events"]
        client.post(url, json={"operation": "revert", "edit_id": deleted.json()["edit_id"]})

    assert event_id == "model:arousal:0"
    assert unknown.status_code == again.status_code == 404 and deleted.status_code == 201
    assert [edit["event_id"] for edit in listed] == [event_id]
    assert annotations.snapshot(session.id).deleted_events == []


def test_corrections_apply_to_every_prediction_of_the_task_but_model_events_to_one() -> None:
    # Two runs of an arousal model; both predict one model event over the whole recording.
    app, session, _ = correction_app(task="arousal", classes=("arousal", "no_arousal"), kind=PredictionKind.EVENT)
    first = app.state.prediction_store.get(session.id, "arousal")
    second = replace(first, id="arousal-again")
    app.state.prediction_store.add(second)
    # A sleep model with a shifted grid: an epoch at 45 s exists only in the second sleep prediction.
    sleep = PredictionResult(session_id=session.id, model_id="sleep-a", task="sleep_stage", classes=("wake", "n1"), resolution=30.0, frame=pd.DataFrame({"time": [15.0], "prob__wake": [1.0], "prob__n1": [0.0]}), id="sleep-a")
    app.state.prediction_store.add(sleep)
    app.state.prediction_store.add(replace(sleep, id="sleep-b", frame=pd.DataFrame({"time": [15.0, 60.0], "prob__wake": [1.0, 1.0], "prob__n1": [0.0, 0.0]})))
    url = f"/api/v1/sessions/{session.id}/corrections"

    with TestClient(app) as client:
        assert client.post(url, json={"operation": "set_label", "task": "sleep_stage", "start": 0.0, "label": "n1"}).status_code == 201
        assert client.post(url, json={"operation": "set_label", "task": "sleep_stage", "start": 45.0, "label": "n1"}).status_code == 201
        assert client.post(url, json={"operation": "delete_event", "task": "arousal", "event_id": "model:arousal-again:0"}).status_code == 201
        added = client.post(url, json={"operation": "add_event", "task": "arousal", "start": 10.0, "end": 20.0, "label": "arousal"}).json()
        corrected = {prediction: client.get(f"/api/v1/sessions/{session.id}/predictions/{prediction}?corrected=true").json()["corrected"] for prediction in ("sleep-a", "sleep-b", "arousal", "arousal-again")}

    assert [(entry["start"], entry["label"], entry["source"]) for entry in corrected["sleep-a"]] == [(0.0, "n1", "human")]
    assert [(entry["start"], entry["label"], entry["source"]) for entry in corrected["sleep-b"]] == [(0.0, "n1", "human"), (45.0, "n1", "human")]
    assert [entry["id"] for entry in corrected["arousal"]] == ["model:arousal:0", added["event_id"]]
    assert [entry["id"] for entry in corrected["arousal-again"]] == [added["event_id"]]


# Rejections and session scope

@pytest.mark.parametrize(("setup", "body", "status", "error"), [
    ({}, {"operation": "set_label", "task": "sleep_stage", "start": 30.0, "label": "invalid"}, 400, None),
    ({}, {"operation": "set_label", "task": "unknown", "start": 30.0, "label": "n3"}, 404, "TASK_NOT_FOUND"),
    (AROUSAL, {"operation": "set_label", "task": "arousal", "start": 30.0, "label": "arousal"}, 400, {"operation": "set_label", "task_kind": "event"}),
    ({}, {"operation": "add_event", "task": "sleep_stage", "start": 10.0, "end": 20.0, "label": "n1"}, 400, {"operation": "add_event", "task_kind": "epoch"}),
])
def test_corrections_reject_invalid_edits(setup, body, status, error) -> None:
    app, session, annotations = correction_app(**setup)
    with TestClient(app) as client:
        response = client.post(f"/api/v1/sessions/{session.id}/corrections", json=body)
    assert response.status_code == status and annotations.list_edits(session.id) == []
    if isinstance(error, dict):
        assert response.json()["error"] == {"code": "INVALID_REQUEST", "message": "Annotation operation is incompatible with the task kind.", "details": error}
    else:
        assert response.json()["error"]["code"] == (error or "INVALID_REQUEST")


def test_corrections_only_return_requested_session_data() -> None:
    app, session, service = correction_app()
    local = service.set_label(session.id, "sleep_stage", 0.0, "n1")
    other = app.state.session_service.create([])
    other.state = SessionState.READY
    foreign_label = service.set_label(other.id, "sleep_stage", 0.0, "n3")
    foreign_event = service.add_event(other.id, "arousal", 1.0, 2.0, "arousal")
    with TestClient(app) as client:
        response = client.get(f"/api/v1/sessions/{session.id}/corrections")
    body = response.json()
    assert [edit["edit_id"] for edit in body["edits"]] == [local.id] and body["labels"] == body["edits"] and body["events"] == []
    assert foreign_label.id not in response.text and foreign_event.id not in response.text


@pytest.mark.parametrize("state", [SessionState.CREATED, SessionState.PROCESSING, SessionState.FAILED])
def test_corrections_reject_session_that_is_not_ready(state) -> None:
    app, session, _ = correction_app()
    session.state = state
    with TestClient(app) as client:
        response = client.get(f"/api/v1/sessions/{session.id}/corrections")
    assert response.status_code == 409
    assert (response.json()["error"]["code"], response.json()["error"]["details"]) == ("INVALID_SESSION_STATE", {"state": state.value})


def test_deleted_session_has_no_corrections() -> None:
    app, session, service = correction_app()
    service.set_label(session.id, "sleep_stage", 0.0, "n1")
    with TestClient(app) as client:
        assert client.delete(f"/api/v1/sessions/{session.id}").status_code == 204
        response = client.get(f"/api/v1/sessions/{session.id}/corrections")
    assert response.status_code == 404 and response.json()["error"]["code"] == "SESSION_NOT_FOUND"
    assert service.list_edits(session.id) == []
