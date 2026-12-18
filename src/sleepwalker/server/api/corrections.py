"""Human corrections of the model output, stored as an append-only list of edits (see results/annotations.py)."""

import math

from fastapi import APIRouter, status

from ..core.sessions import SessionState
from ..results.annotations import (AnnotationEdit, AnnotationEditNotFoundError, AnnotationEventNotFoundError, AnnotationOperation, InvalidAnnotationError)
from ..results.predictions import model_events
from .deps import Corrections, Predictions, SessionDep, require_ready
from .errors import bad_request, conflict, not_found
from .schemas import CorrectionListResponse, CorrectionRequest, CorrectionResponse

router = APIRouter(prefix="/api/v1/sessions", tags=["corrections"])


def to_correction_response(edit: AnnotationEdit) -> CorrectionResponse:
    return CorrectionResponse(edit_id=edit.id, operation=edit.operation, created_at=edit.created_at, task=edit.task, start=edit.start, end=edit.end, label=edit.label, event_id=edit.event_id, reverted_edit_id=edit.reverted_edit_id)


@router.get("/{session_id}/corrections", response_model=CorrectionListResponse)
def get_corrections(session: SessionDep, corrections: Corrections) -> CorrectionListResponse:
    """The full edit history plus what is currently in effect: the latest `set_label` per epoch, active human events, and deleted events."""
    require_ready(session, "correction access")
    snapshot = corrections.snapshot(session.id)
    return CorrectionListResponse(edits=[to_correction_response(edit) for edit in snapshot.edits], labels=[to_correction_response(edit) for edit in snapshot.labels], events=[to_correction_response(edit) for edit in snapshot.events], deleted_events=[to_correction_response(edit) for edit in snapshot.deleted_events])


@router.post("/{session_id}/corrections", response_model=CorrectionResponse, status_code=status.HTTP_201_CREATED)
def create_correction(session: SessionDep, payload: CorrectionRequest, predictions: Predictions, corrections: Corrections) -> CorrectionResponse:
    """Append one edit: `set_label` (epoch tasks: relabel the epoch starting at `start`), `add_event` / `delete_event` (event tasks), or `revert` (undo an earlier edit; reverting a revert redoes it)."""
    if session.state != SessionState.READY or session.edf is None:
        raise conflict("INVALID_SESSION_STATE", "Session is not ready for corrections.", {"state": session.state.value})

    if payload.operation == AnnotationOperation.REVERT:
        edit_id = required(payload.edit_id, "edit_id")
        try:
            return to_correction_response(corrections.revert(session.id, edit_id))
        except AnnotationEditNotFoundError as exc:
            raise not_found("EDIT_NOT_FOUND", "Correction not found.", {"edit_id": edit_id}) from exc

    task_id = required(payload.task, "task")
    results = [result for result in predictions.list_for_session(session.id) if result.task == task_id]
    if not results:
        raise not_found("TASK_NOT_FOUND", "Task not found.", {"task_id": task_id})

    operation = payload.operation
    values = {}
    if operation == AnnotationOperation.DELETE_EVENT:
        values["event_id"] = required(payload.event_id, "event_id")
    else:
        values["start"] = required_number(payload.start, "start")
        values["label"] = required(payload.label, "label")
        if operation == AnnotationOperation.ADD_EVENT:
            values["end"] = required_number(payload.end, "end")
    model_event_ids = {event_id for result in results for event_id in model_events(result, session.edf["start"])["id"]}
    try:
        edit = corrections.record(session.id, operation, results, duration=session.edf["duration_s"], recording_start=session.edf["start"], model_event_ids=model_event_ids, **values)
    except InvalidAnnotationError as exc:
        raise bad_request(str(exc), exc.details) from exc
    except AnnotationEventNotFoundError as exc:
        raise not_found("EVENT_NOT_FOUND", "Event not found.", {"event_id": values["event_id"]}) from exc
    return to_correction_response(edit)


def required(value: str | None, field: str) -> str:
    if value is None or not value.strip():
        raise bad_request(f"Field '{field}' is required for this operation.")
    return value


def required_number(value: float | None, field: str) -> float:
    if value is None or not math.isfinite(value):
        raise bad_request(f"Field '{field}' must be a finite number.")
    return value

