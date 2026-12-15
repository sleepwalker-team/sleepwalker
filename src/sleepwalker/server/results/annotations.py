"""Human corrections, stored as an append-only list of edits per session."""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from threading import RLock
from uuid import uuid4

import numpy as np
import pandas as pd

from .predictions import PredictionKind, PredictionResult, epoch_starts, probability_columns, resolve_epoch_start


class AnnotationOperation(str, Enum):
    SET_LABEL = "set_label"
    ADD_EVENT = "add_event"
    DELETE_EVENT = "delete_event"
    REVERT = "revert"


@dataclass(frozen=True)
class AnnotationEdit:
    id: str
    session_id: str
    operation: AnnotationOperation
    created_at: datetime
    task: str | None = None
    start: float | None = None
    end: float | None = None
    label: str | None = None
    event_id: str | None = None
    reverted_edit_id: str | None = None


class AnnotationEditNotFoundError(Exception):
    pass


class AnnotationEventNotFoundError(LookupError):
    pass


class InvalidAnnotationError(ValueError):
    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.details = details


@dataclass(frozen=True)
class AnnotationSnapshot:
    edits: list[AnnotationEdit]
    labels: list[AnnotationEdit]
    events: list[AnnotationEdit]
    deleted_events: list[AnnotationEdit]


class AnnotationService:
    def __init__(self) -> None:
        self._edits: dict[str, AnnotationEdit] = {}
        self._lock = RLock()

    def set_label(self, session_id: str, task: str, start: float, label: str) -> AnnotationEdit:
        return self.add_edit(session_id, AnnotationOperation.SET_LABEL, task=task, start=start, label=label)

    def add_event(self, session_id: str, task: str, start: float, end: float, label: str) -> AnnotationEdit:
        return self.add_edit(session_id, AnnotationOperation.ADD_EVENT, task=task, start=start, end=end, label=label, event_id=f"evt_{uuid4()}")

    def delete_event(self, session_id: str, task: str, event_id: str) -> AnnotationEdit:
        """Delete a human or model event; callers check that it exists and is still active."""
        return self.add_edit(session_id, AnnotationOperation.DELETE_EVENT, task=task, event_id=event_id)

    def record(self, session_id: str, operation: AnnotationOperation, predictions: list[PredictionResult], *, duration: float, recording_start: datetime, model_event_ids: set[str], start: float | None = None, end: float | None = None, label: str | None = None, event_id: str | None = None) -> AnnotationEdit:
        """Check a set_label, add_event or delete_event against the predictions of one task (one per model run) and the current state, then store it.

        Corrections belong to the task: an edit is valid if one of its predictions accepts it, e.g. an epoch only one model has.
        """
        task = predictions[0]
        allowed_kind = PredictionKind.EPOCH if operation == AnnotationOperation.SET_LABEL else PredictionKind.EVENT
        if task.kind != allowed_kind:
            raise InvalidAnnotationError("Annotation operation is incompatible with the task kind.", {"operation": operation.value, "task_kind": task.kind.value})
        if operation == AnnotationOperation.DELETE_EVENT:
            snapshot = self.snapshot(session_id)
            active = {edit.event_id for edit in snapshot.events if edit.task == task.task}
            active |= model_event_ids - {edit.event_id for edit in snapshot.deleted_events}
            if event_id not in active:
                raise AnnotationEventNotFoundError(event_id)
            return self.delete_event(session_id, task.task, event_id)
        if not any(label in prediction.classes for prediction in predictions):
            raise InvalidAnnotationError("Label is not valid for this task.", {"label": label, "classes": list(task.classes)})
        if operation == AnnotationOperation.SET_LABEL:
            for prediction in predictions:
                try:
                    return self.set_label(session_id, task.task, resolve_epoch_start(start, duration, prediction.resolution, epoch_starts(prediction, recording_start)), label)
                except (TypeError, ValueError) as exc:
                    invalid = exc
            raise InvalidAnnotationError(str(invalid)) from invalid
        if start is None or end is None or not 0.0 <= start < end <= duration:
            raise InvalidAnnotationError("Annotation event range is invalid.")
        return self.add_event(session_id, task.task, start, end, label)

    def revert(self, session_id: str, edit_id: str) -> AnnotationEdit:
        with self._lock:
            edit = self._edits.get(edit_id)
        if edit is None or edit.session_id != session_id or edit.id in self.reverted_ids(self.list_edits(session_id)):
            raise AnnotationEditNotFoundError(edit_id)
        return self.add_edit(session_id, AnnotationOperation.REVERT, reverted_edit_id=edit_id)

    def snapshot(self, session_id: str) -> AnnotationSnapshot:
        edits = self.list_edits(session_id)
        reverted = self.reverted_ids(edits)
        active = [edit for edit in edits if edit.id not in reverted]
        deletions = [edit for edit in active if edit.operation == AnnotationOperation.DELETE_EVENT]
        deleted_ids = {edit.event_id for edit in deletions}
        events = [edit for edit in active if edit.operation == AnnotationOperation.ADD_EVENT and edit.event_id not in deleted_ids]
        # A later label for the same epoch replaces the earlier one.
        labels = {(edit.task, edit.start): edit for edit in active if edit.operation == AnnotationOperation.SET_LABEL}
        return AnnotationSnapshot(edits=edits, labels=list(labels.values()), events=events, deleted_events=deletions)

    def list_edits(self, session_id: str) -> list[AnnotationEdit]:
        with self._lock:
            return [edit for edit in self._edits.values() if edit.session_id == session_id]

    def add(self, edit: AnnotationEdit) -> None:
        with self._lock:
            self._edits[edit.id] = edit

    def delete_session(self, session_id: str) -> int:
        with self._lock:
            edit_ids = [edit.id for edit in self._edits.values() if edit.session_id == session_id]
            for edit_id in edit_ids:
                del self._edits[edit_id]
            return len(edit_ids)

    @staticmethod
    def reverted_ids(edits: list[AnnotationEdit]) -> set[str]:
        """Targets of active reverts. Reverting a revert restores its target (redo).

        A revert always targets an earlier edit, so one pass from the end decides which reverts are active.
        """
        reverted = set()
        for edit in reversed(edits):
            if edit.operation == AnnotationOperation.REVERT and edit.id not in reverted:
                reverted.add(edit.reverted_edit_id)
        return reverted

    def add_edit(self, session_id: str, operation: AnnotationOperation, **values) -> AnnotationEdit:
        edit = AnnotationEdit(id=f"edit_{uuid4()}", session_id=session_id, operation=operation, created_at=datetime.now(timezone.utc), **values)
        self.add(edit)
        return edit


def apply_corrections(result: PredictionResult, intervals: pd.DataFrame, events: pd.DataFrame, snapshot: AnnotationSnapshot) -> pd.DataFrame:
    """Model output with the active human edits applied, with a `source` column ("model" or "human").

    Human rows have no probabilities (NaN). Epoch tasks: one row per epoch; event tasks: the remaining model events plus human events.
    """
    if result.kind == PredictionKind.EPOCH:
        # Rounded to the 1 µs tolerance with which set_label matched the epoch.
        labels = {np.round(edit.start, 6): edit.label for edit in snapshot.labels if edit.task == result.task}
        corrected = intervals.assign(source="model")
        human = corrected["start"].round(6).map(labels).notna()
        corrected.loc[human, "label"] = corrected.loc[human, "start"].round(6).map(labels)
        corrected.loc[human, "source"] = "human"
        corrected.loc[human, probability_columns(result.classes)] = np.nan
        return corrected
    deleted = {edit.event_id for edit in snapshot.deleted_events}
    model = events[~events["id"].isin(deleted)].assign(source="model")
    human = pd.DataFrame([{"id": e.event_id, "start": e.start, "end": e.end, "label": e.label, "source": "human"} for e in snapshot.events if e.task == result.task], columns=["id", "start", "end", "label", "source"])
    parts = [part for part in (model, human) if len(part)]  # pandas warns when concatenating empty frames
    return (pd.concat(parts, ignore_index=True) if parts else model).sort_values("start", kind="stable", ignore_index=True)
