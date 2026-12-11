"""Task-specific preparation callbacks for breathing configurations.

DRIVEN hypopnea association: https://github.com/LCSB-SCG/DRIVEN/blob/dce8bfadd05d249ca7b55fa5d2d1974b52ba35ec/python_code/preliminary/label_ahi.py
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from sleepwalker.datasets.events import validate_event_table
from sleepwalker.training.callbacks import map_events
from sleepwalker.training.filtering import trim_event


def clip_to_intervals(
    df: pd.DataFrame | None,
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> pd.DataFrame | None:
    if df is None or len(df) == 0 or len(intervals) == 0:
        return None
    clipped_rows = []
    for row in df.to_dict("records"):
        row_start = pd.Timestamp(row["Starttime"])
        row_end = pd.Timestamp(row["Endtime"])
        for keep_start, keep_end in intervals:
            clipped_start = max(row_start, keep_start)
            clipped_end = min(row_end, keep_end)
            if clipped_start >= clipped_end:
                continue
            clipped_rows.append({**row, "Starttime": clipped_start, "Endtime": clipped_end})
    if not clipped_rows:
        return None
    return pd.DataFrame(clipped_rows, columns=df.columns)


def keep_sleep_desaturations(
    label_df: pd.DataFrame | None,
    label_extra_df: pd.DataFrame | None,
    patient: str | None = None,
    *,
    min_desaturation_sleep_overlap_seconds: float = 1.0,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None] | None:
    """Retain sleep intervals overlapping a desaturation for breathing labels."""
    if label_df is None:
        return None, label_extra_df
    trimmed = trim_event(label_df, label_extra_df, ["sleep"])
    if trimmed is None:
        return None
    label_df, label_extra_df = trimmed

    trimmed = trim_event(label_df, label_extra_df, ["desaturation"])
    if trimmed is None:
        return None
    label_df, label_extra_df = trimmed

    labels = label_df.copy()
    labels["Starttime"] = pd.to_datetime(labels["Starttime"])
    labels["Endtime"] = pd.to_datetime(labels["Endtime"])
    desaturations = labels[labels["Label"].eq("desaturation")].sort_values(
        ["Starttime", "Endtime"]
    )
    sleep = labels[labels["Label"].eq("sleep")].sort_values(["Starttime", "Endtime"])
    if len(desaturations) == 0 or len(sleep) == 0:
        return None

    overlap_intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    sleep_rows = sleep.to_dict("records")
    sleep_idx = 0
    for desaturation in desaturations.to_dict("records"):
        desat_start = pd.Timestamp(desaturation["Starttime"])
        desat_end = pd.Timestamp(desaturation["Endtime"])
        while sleep_idx < len(sleep_rows) and pd.Timestamp(sleep_rows[sleep_idx]["Endtime"]) <= desat_start:
            sleep_idx += 1
        current = sleep_idx
        while current < len(sleep_rows):
            sleep_start = pd.Timestamp(sleep_rows[current]["Starttime"])
            sleep_end = pd.Timestamp(sleep_rows[current]["Endtime"])
            if sleep_start >= desat_end:
                break
            overlap_start = max(desat_start, sleep_start)
            overlap_end = min(desat_end, sleep_end)
            if (
                overlap_end > overlap_start
                and (overlap_end - overlap_start).total_seconds()
                >= float(min_desaturation_sleep_overlap_seconds)
            ):
                overlap_intervals.append((overlap_start, overlap_end))
            current += 1

    clipped = clip_to_intervals(labels, overlap_intervals)
    if clipped is None or len(clipped) == 0:
        return None
    return clipped, label_extra_df


def associate_hypopneas(events: pd.DataFrame, *, desaturation_min_drop_pp: float = 3.0, desaturation_after_seconds: int = 45, arousal_after_seconds: int = 5) -> pd.DataFrame:
    """Apply DRIVEN's desaturation-or-arousal rule to each hypopnea.

    Process events in onset order. Remember the latest hypopnea until an
    arousal or sufficiently large desaturation confirms it, or another hypopnea
    replaces it. Desaturations must start by hypopnea end +45 s and arousals by
    end +5 s (configurable, inclusive). Evidence is used once. A missing drop
    within that window makes the hypopnea unknown unless positive evidence later
    confirms it. Equal onsets retain source order; other events are preserved.
    """
    validate_event_table(events)
    if "desaturation_drop_pp" not in events:
        raise ValueError("Hypopnea association requires desaturation_drop_pp; the source provided no drop field.")
    for value in [desaturation_min_drop_pp, desaturation_after_seconds, arousal_after_seconds]:
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError("Association thresholds and delays must be finite and nonnegative.")
    result = events.copy()
    drops = pd.to_numeric(events["desaturation_drop_pp"], errors="raise").to_numpy(dtype=float, na_value=np.nan)
    finite = drops[~np.isnan(drops)]
    if not np.isfinite(finite).all() or np.any(finite < 0):
        raise ValueError("Desaturation drops must be finite nonnegative percentage-point measurements or missing.")
    labels = events["Label"].to_numpy(copy=True)
    starts = pd.DatetimeIndex(events["Starttime"])
    ends = pd.DatetimeIndex(events["Endtime"])
    label_column = list(result.columns).index("Label")
    pending = None
    for index in np.argsort(starts.to_numpy(), kind="stable").tolist():
        label = labels[index]
        if label == "hypopnea":
            result.iloc[index, label_column] = "hypopnea_unassociated"
            pending = index
        elif pending is not None and label == "desaturation":
            if starts[pending] <= starts[index] <= ends[pending] + pd.Timedelta(seconds=desaturation_after_seconds):
                if np.isnan(drops[index]):
                    result.iloc[pending, label_column] = "hypopnea_unknown"
                elif drops[index] >= desaturation_min_drop_pp:
                    result.iloc[pending, label_column] = "hypopnea_associated"
                    pending = None
        elif pending is not None and label == "arousal" and starts[pending] <= starts[index] <= ends[pending] + pd.Timedelta(seconds=arousal_after_seconds):
            result.iloc[pending, label_column] = "hypopnea_associated"
            pending = None
    return result


def map_associated_events(label_df: pd.DataFrame, label_extra_df: pd.DataFrame | None, patient: str | None = None, *, mapping: dict[str, str], remove_unmapped: bool = True, on_missing_field: str = "error", **association_options: Any) -> tuple[pd.DataFrame | None, pd.DataFrame | None] | None:
    """Associate and map each annotator independently, retaining unknown intervals."""
    if on_missing_field not in {"error", "reject"}:
        raise ValueError("on_missing_field must be 'error' or 'reject'.")
    tables = [label_df] + ([] if label_extra_df is None else [label_extra_df])
    if on_missing_field == "reject" and any("desaturation_drop_pp" not in table for table in tables):
        return None
    transformed = [associate_hypopneas(table, **association_options) for table in tables]
    return map_events(transformed[0], transformed[1] if len(transformed) == 2 else None, mapping=mapping, remove_unmapped=remove_unmapped)
