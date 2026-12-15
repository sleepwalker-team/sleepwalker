"""Model predictions of a session: one prediction over a time range, or every prediction at one time.

Times are seconds since the recording start. Every record is an interval [start, end) with
`label` (most likely class) and `probabilities`; see the server README, "Time and intervals".
"""

import math
from typing import Annotated

from fastapi import APIRouter, Query, Response
from pydantic_core import to_json

from ..core.sessions import Session, SessionState
from ..recording.signals import MAX_POINTS_LIMIT, MIN_POINTS
from ..results.annotations import apply_corrections
from ..results.predictions import PredictionKind, PredictionResult, background_class, containing, downsample, intervals, model_events, overlapping, records
from .deps import Corrections, Predictions, SessionDep
from .errors import bad_request, conflict, not_found
from .schemas import PredictionResponse

router = APIRouter(prefix="/api/v1/sessions", tags=["predictions"])

EPOCH = {"start": 30.0, "end": 60.0, "label": "n1", "probabilities": {"wake": 0.2, "n1": 0.8}}
EVENT = {"id": "model:pred_…:12000", "start": 12.0, "end": 17.0, "label": "arousal", "probabilities": {"no_arousal": 0.3, "arousal": 0.7}}
RANGE_EXAMPLE = {"id": "pred_…", "task": "arousal", "kind": "event", "classes": ["no_arousal", "arousal"], "predictions": [{"start": 12.0, "end": 13.0, "label": "arousal", "probabilities": {"no_arousal": 0.2, "arousal": 0.8}}], "downsampled": False, "events": [EVENT], "corrected": [{**EVENT, "source": "model"}, {"id": "evt_…", "start": 40.0, "end": 44.0, "label": "arousal", "source": "human"}]}
TIME_EXAMPLE = {"time": 35.0, "predictions": {"pred_…": EPOCH, "pred_…2": None}}


def to_prediction_response(result: PredictionResult) -> PredictionResponse:
    return PredictionResponse(id=result.id, task=result.task, model=result.model, name=result.task.replace("_", " ").capitalize(), kind=result.kind, classes=list(result.classes), background_class=background_class(result.classes), resolution=result.resolution)


@router.get("/{session_id}/predictions/{prediction_id}", responses={200: {"content": {"application/json": {"example": RANGE_EXAMPLE}}}})
def get_predictions(
    session: SessionDep,
    prediction_id: str,
    predictions: Predictions,
    corrections: Corrections,
    start: Annotated[float, Query(description="Window start in seconds since the recording start (inclusive).")] = 0.0,
    end: Annotated[float | None, Query(description="Window end in seconds since the recording start (exclusive); defaults to the recording end.")] = None,
    max_points: Annotated[int, Query(description=f"At most this many `predictions` ({MIN_POINTS}–{MAX_POINTS_LIMIT}). Beyond it, consecutive intervals are merged into equal groups that keep each class's highest probability, so short peaks stay visible; `downsampled` is then true. Never merged across gaps; `events` and `corrected` are never reduced.")] = 2000,
    corrected: Annotated[bool, Query(description="Also return `corrected`: the model output with all active corrections applied, each entry with `source` (`model` or `human`).")] = False,
) -> Response:
    """One prediction (one model run) in a time window.

    Returns every interval that overlaps [start, end), so intervals cut by the window edges are included.
    Event tasks also get `events`: consecutive intervals of the same non-background class, merged, with the mean probabilities.
    """
    require_prediction_access(session)
    if not MIN_POINTS <= max_points <= MAX_POINTS_LIMIT:
        raise bad_request(f"max_points must be between {MIN_POINTS} and {MAX_POINTS_LIMIT}.", code="INVALID_MAX_POINTS")
    result = predictions.get(session.id, prediction_id)
    if result is None:
        raise not_found("PREDICTION_NOT_FOUND", "Prediction not found.", {"prediction_id": prediction_id})

    duration = session.edf["duration_s"]
    range_end = duration if end is None else end
    if not math.isfinite(start) or not math.isfinite(range_end) or start < 0.0 or range_end <= start or range_end > duration:
        raise bad_request("Prediction time range is invalid.", {"start": start, "end": range_end}, code="INVALID_TIME_RANGE")

    visible = overlapping(intervals(result, session.edf["start"]), start, range_end)
    reduced = downsample(visible, max_points)
    body = {"id": result.id, "task": result.task, "kind": result.kind.value, "classes": list(result.classes), "predictions": records(reduced, result.classes), "downsampled": len(reduced) < len(visible)}
    events = model_events(result, session.edf["start"])
    if result.kind == PredictionKind.EVENT:
        body["events"] = records(overlapping(events, start, range_end), result.classes)
    if corrected:
        # Only the visible epochs; events are already few.
        body["corrected"] = records(overlapping(apply_corrections(result, visible, events, corrections.snapshot(session.id)), start, range_end), result.classes)
    return Response(to_json(body), media_type="application/json")  # pydantic's fast serializer, without a schema


@router.get("/{session_id}/predictions", responses={200: {"content": {"application/json": {"example": TIME_EXAMPLE}}}})
def get_predictions_at(session: SessionDep, predictions: Predictions, time: Annotated[float, Query(description="Seconds since the recording start.")]) -> Response:
    """Every prediction at one time, by prediction ID: the interval that contains `time`, or null if there is none."""
    require_prediction_access(session)
    if not math.isfinite(time) or not 0.0 <= time <= session.edf["duration_s"]:
        raise bad_request("Time is outside the recording.", {"time": time}, code="INVALID_TIME_RANGE")

    found = {}
    for result in predictions.list_for_session(session.id):
        hits = records(containing(intervals(result, session.edf["start"]), time), result.classes)
        found[result.id] = hits[0] if hits else None
    return Response(to_json({"time": time, "predictions": found}), media_type="application/json")


def require_prediction_access(session: Session) -> None:
    if session.state != SessionState.READY or session.edf is None:
        raise conflict("INVALID_SESSION_STATE", "Session is not ready for prediction access.", {"state": session.state.value})
