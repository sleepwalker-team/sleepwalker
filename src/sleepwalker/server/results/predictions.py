"""Model results per session and their conversion to API-facing records.

A result's frame holds `prob__<class>` columns plus `time`, the interval center.
All derived tables (intervals, events, corrected predictions) stay DataFrames
with `start`, `end`, `label` and `prob__<class>` until they become JSON records.
"""

import math
import re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from threading import RLock

import numpy as np
import pandas as pd


class PredictionKind(str, Enum):
    EPOCH = "epoch"
    EVENT = "event"


@dataclass(frozen=True)
class PredictionResult: #todo: geht das nicht einfacher?
    session_id: str
    model_id: str
    task: str
    classes: tuple[str, ...]
    resolution: float
    frame: pd.DataFrame
    kind: PredictionKind = PredictionKind.EPOCH


def background_class(classes: Sequence[str]) -> str | None: # hardcoded. maybe asking user for background class?
    """Guess the single "nothing happens" class of an event task from its name.
    Packages do not declare it, so this also decides whether a model is an event model.
    """
    background = [label for label in classes if re.match(r"(no(?:[ _-]|$)|kein|regular breathing$|none$)", label, re.IGNORECASE)]
    return background[0] if len(background) == 1 else None


class PredictionStore:
    """Holds at most one result per session and task."""

    def __init__(self) -> None:
        self._results: dict[tuple[str, str], PredictionResult] = {}
        self._lock = RLock()

    def add(self, result: PredictionResult) -> None:
        self.add_many([result])

    def add_many(self, results: list[PredictionResult]) -> None:
        """Publish all results or, on any conflict, none of them."""
        with self._lock:
            seen_models = {(result.session_id, result.model_id) for result in self._results.values()}
            seen_tasks = {(result.session_id, result.task) for result in self._results.values()}
            for result in results:
                model_key = (result.session_id, result.model_id)
                task_key = (result.session_id, result.task)
                if model_key in seen_models:
                    raise ValueError(f"Predictions already exist for session {result.session_id} and model {result.model_id}.")
                if task_key in seen_tasks:
                    raise ValueError(f"Predictions already exist for session {result.session_id} and task {result.task}.")
                seen_models.add(model_key)
                seen_tasks.add(task_key)

            for result in results:
                self._results[(result.session_id, result.task)] = replace(result, frame=result.frame.copy(deep=True))

    def get_by_task(self, session_id: str, task: str) -> PredictionResult | None:
        with self._lock:
            return self._results.get((session_id, task))

    def list_for_session(self, session_id: str) -> list[PredictionResult]:
        with self._lock:
            results = [result for (stored_session_id, _), result in self._results.items() if stored_session_id == session_id]
        return sorted(results, key=lambda result: result.model_id)

    def delete_session(self, session_id: str) -> int:
        with self._lock:
            keys = [key for key in self._results if key[0] == session_id]
            for key in keys:
                del self._results[key]
            return len(keys)


def intervals(result: PredictionResult, recording_start: datetime) -> pd.DataFrame:
    """The stored frame as time-sorted intervals: start, end, label, prob__<class>; raises ValueError if it is malformed."""
    frame = result.frame
    columns = probability_columns(result.classes)
    missing = [column for column in ["time", *columns] if column not in frame.columns]
    if missing:
        raise ValueError(f"Prediction frame is missing columns: {', '.join(missing)}")

    probabilities = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all():
        raise ValueError("Prediction frame contains non-finite probabilities.")
    times = relative_seconds(frame["time"], recording_start)
    if len(np.unique(times)) != len(times):
        raise ValueError("Prediction frame contains duplicate times.")

    half = result.resolution / 2
    labels = np.asarray(result.classes)[probabilities.argmax(axis=1)]
    return pd.DataFrame({"start": times - half, "end": times + half, "label": labels, **dict(zip(columns, probabilities.T))}).sort_values("start", ignore_index=True)


def model_events(result: PredictionResult, recording_start: datetime) -> pd.DataFrame:
    """Event-model predicts small windows. model_events merges adjacent intervals with the same non-background class (mean probabilities); IDs are stable across export and import."""
    frame = intervals(result, recording_start)
    if result.kind != PredictionKind.EVENT:
        frame = frame.iloc[:0]
    frame = frame[frame["label"] != background_class(result.classes)]  # background intervals do not form events
    # A new event starts where the class changes or the previous interval does not end exactly here.
    new = frame["label"].ne(frame["label"].shift()) | ~np.isclose(frame["start"], frame["end"].shift(), rtol=0, atol=1e-6)
    events = frame.groupby(new.cumsum()).agg(start=("start", "first"), end=("end", "last"), label=("label", "first"), **{column: (column, "mean") for column in probability_columns(result.classes)}).reset_index(drop=True)
    events.insert(0, "id", [f"model:{result.task}:{round(float(start) * 1000)}" for start in events["start"]])
    return events


def downsample(frame: pd.DataFrame, max_points: int) -> pd.DataFrame:
    """Merge consecutive intervals into max_points groups, keeping each class's highest probability."""
    if len(frame) <= max_points:
        return frame
    columns = [column for column in frame if column.startswith("prob__")]
    bucket = np.repeat(np.arange(max_points), np.diff(np.linspace(0, len(frame), max_points + 1).astype(int)))
    # A merged interval never spans a gap without predictions.
    gap = frame["start"].to_numpy()[1:] > frame["end"].to_numpy()[:-1] + 1e-6
    group = np.cumsum(np.r_[True, (bucket[1:] != bucket[:-1]) | gap])
    reduced = frame.groupby(group).agg(start=("start", "first"), end=("end", "last"), **{column: (column, "max") for column in columns}).reset_index(drop=True)
    reduced.insert(2, "label", np.asarray([column.removeprefix("prob__") for column in columns])[reduced[columns].to_numpy().argmax(axis=1)])
    return reduced


def overlapping(frame: pd.DataFrame, start: float, end: float) -> pd.DataFrame:
    """Intervals [start, end) that overlap the window [start, end), including those cut by its edges."""
    return frame[(frame["end"] > start) & (frame["start"] < end)]


def containing(frame: pd.DataFrame, time: float) -> pd.DataFrame:
    """The interval [start, end) that contains `time`, if any."""
    return frame[(frame["start"] <= time) & (time < frame["end"])]


def records(frame: pd.DataFrame, classes: Sequence[str], include_probabilities: bool = True) -> list[dict]:
    """JSON records: probabilities as one dict per row; missing values (human rows, no id) are left out."""
    columns = probability_columns(classes)
    base = frame.drop(columns=columns, errors="ignore")
    rows = base.to_dict("records")
    optional = {column for column in base if base[column].isna().any()}  # e.g. id or source, only set on some rows
    if optional:
        rows = [{key: value for key, value in row.items() if key not in optional or not pd.isna(value)} for row in rows]
    if include_probabilities:
        values = frame.reindex(columns=columns).to_numpy(dtype=float)
        for row, probabilities, complete in zip(rows, values.tolist(), ~np.isnan(values).any(axis=1)):
            if complete:
                row["probabilities"] = dict(zip(classes, probabilities))
    return rows


def probability_columns(classes: Sequence[str]) -> list[str]:
    return [f"prob__{label}" for label in classes]


def epoch_starts(result: PredictionResult, recording_start: datetime) -> list[float]:
    """Read the actual epoch timeline without mapping or changing probabilities."""
    if result.kind != PredictionKind.EPOCH:
        raise ValueError(f"Cannot map {result.kind.value} predictions as epoch.")
    return sorted((relative_seconds(result.frame["time"], recording_start) - result.resolution / 2).tolist())


def resolve_epoch_start(start: float, duration: float, resolution: float, starts: Sequence[float]) -> float:
    """Match a requested start to a sorted epoch timeline, with 1 µs tolerance."""
    tolerance = 1e-6
    if not all(math.isfinite(value) for value in (start, duration, resolution)) or resolution <= 0 or start < 0:
        raise ValueError("Invalid epoch annotation range.")
    index = bisect_left(starts, start)
    for candidate_index in (index, index - 1):
        if 0 <= candidate_index < len(starts):
            candidate = starts[candidate_index]
            if 0 <= candidate and candidate + resolution <= duration + tolerance and math.isclose(start, candidate, rel_tol=0.0, abs_tol=tolerance):
                return candidate
    raise ValueError("Epoch start must match an existing prediction interval.")


def relative_seconds(values: pd.Series, recording_start: datetime) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(values):
        seconds = values.to_numpy(dtype=float)
    else:
        times = pd.to_datetime(values, format="ISO8601")
        start = pd.Timestamp(recording_start)
        if times.dt.tz is None or start.tzinfo is None:
            times = times.dt.tz_localize(None)
            start = start.tz_localize(None)
        seconds = (times - start).dt.total_seconds().to_numpy()
    if not np.isfinite(seconds).all():
        raise ValueError("Prediction frame contains an invalid timestamp.")
    return seconds
