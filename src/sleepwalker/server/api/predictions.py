import math

from fastapi import APIRouter, Response
from pydantic_core import to_json

from ..core.sessions import Session, SessionState
from ..recording.signals import MAX_POINTS_LIMIT, MIN_POINTS
from ..results.annotations import effective_annotations
from ..results.predictions import PredictionKind, PredictionResult, background_class, downsample, intervals, model_events, overlapping, records
from .deps import Annotations, Predictions, SessionDep
from .errors import bad_request, conflict, not_found
from .schemas import TaskResponse

router = APIRouter(prefix="/api/v1/sessions", tags=["predictions"])


def to_task_response(result: PredictionResult) -> TaskResponse:
    return TaskResponse(id=result.task, name=result.task.replace("_", " ").capitalize(), kind=result.kind, classes=list(result.classes), background_class=background_class(result.classes), resolution=result.resolution)


@router.get("/{session_id}/predictions/{task_id}")
def get_predictions(session: SessionDep, task_id: str, predictions: Predictions, annotations: Annotations, start: float = 0.0, end: float | None = None, max_points: int = 2000, effective: bool = False) -> Response:
    """Intervals in [start, end): `predictions` (merged to max_points, keeping each class's highest probability), `events` for event tasks, and with ?effective=true the model output with active corrections applied."""
    require_prediction_access(session)
    if not MIN_POINTS <= max_points <= MAX_POINTS_LIMIT:
        raise bad_request(f"max_points must be between {MIN_POINTS} and {MAX_POINTS_LIMIT}.", code="INVALID_MAX_POINTS")
    result = predictions.get_by_task(session.id, task_id)
    if result is None:
        raise not_found("TASK_NOT_FOUND", "Task not found.", {"task_id": task_id})

    duration = session.edf["duration_s"]
    range_end = duration if end is None else end
    if not math.isfinite(start) or not math.isfinite(range_end) or start < 0.0 or range_end <= start or range_end > duration:
        raise bad_request("Prediction time range is invalid.", {"start": start, "end": range_end}, code="INVALID_TIME_RANGE")

    visible = overlapping(intervals(result, session.edf["start"]), start, range_end)
    reduced = downsample(visible, max_points)
    body = {"task": result.task, "kind": result.kind.value, "classes": list(result.classes), "predictions": records(reduced, result.classes), "downsampled": len(reduced) < len(visible)}
    events = model_events(result, session.edf["start"])
    if result.kind == PredictionKind.EVENT:
        body["events"] = records(overlapping(events, start, range_end), result.classes)
    if effective:
        # Only the visible epochs; events are already few.
        body["effective"] = records(overlapping(effective_annotations(result, visible, events, annotations.snapshot(session.id)), start, range_end), result.classes)
    return Response(to_json(body), media_type="application/json")  # pydantic's fast serializer, without a schema


@router.get("/{session_id}/context")
def get_context(session: SessionDep, predictions: Predictions, time: float) -> Response:
    """Every task's prediction at one time, for the contextual panel; null if the task has none there."""
    require_prediction_access(session)
    if not math.isfinite(time) or not 0.0 <= time <= session.edf["duration_s"]:
        raise bad_request("Time is outside the recording.", {"time": time}, code="INVALID_TIME_RANGE")

    tasks = {}
    for result in predictions.list_for_session(session.id):
        frame = intervals(result, session.edf["start"])
        found = records(frame[(frame["start"] <= time) & (time < frame["end"])], result.classes)
        tasks[result.task] = found[0] if found else None
    return Response(to_json({"time": time, "tasks": tasks}), media_type="application/json")


def require_prediction_access(session: Session) -> None:
    if session.state != SessionState.READY or session.edf is None:
        raise conflict("INVALID_SESSION_STATE", "Session is not ready for prediction access.", {"state": session.state.value})
