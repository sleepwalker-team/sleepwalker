"""Contract, annotator isolation, and exact retained interval regression tests."""

import numpy as np
import pandas as pd
import pytest

from sleepwalker.config import build_callback
from sleepwalker.datasets.Basedataset import EventIndex
from sleepwalker.datasets.events import (
    exclude_events_on_wake,
    merge_event_intervals,
)
from sleepwalker.trainer.utils.filtering import trim_event
from sleepwalker.training.callbacks import prepare_sleep_events


def event_table(rows, *, timezone=None):
    origin = pd.Timestamp("2024-01-01", tz=timezone)
    return pd.DataFrame({
        "Label": pd.Series([row[0] for row in rows], dtype="object"),
        "Starttime": pd.DatetimeIndex([origin + pd.Timedelta(seconds=row[1]) for row in rows], tz=timezone),
        "Endtime": pd.DatetimeIndex([origin + pd.Timedelta(seconds=row[2]) for row in rows], tz=timezone),
    })


def test_merge_unsorted_nested_intervals_and_conflicting_measurements():
    events = event_table([("desaturation", 10, 20), ("arousal", 4, 5), ("desaturation", 0, 30), ("desaturation", 30, 40)])
    events["desaturation_drop_pp"] = [3.0, np.nan, 4.0, 5.0]
    merged = merge_event_intervals(events, labels=["desaturation"])
    assert len(merged) == 3
    assert merged["Label"].tolist() == ["desaturation", "arousal", "desaturation"]
    assert merged.iloc[0].Starttime == events.iloc[2].Starttime
    assert merged.iloc[0].Endtime == events.iloc[2].Endtime
    assert pd.isna(merged.iloc[0].desaturation_drop_pp)
    assert merged.iloc[2].desaturation_drop_pp == 5.0
    touching = merge_event_intervals(events, labels=["desaturation"], touching_counts_as_overlap=True)
    assert len(touching) == 2
    assert touching.iloc[0].Endtime == events.iloc[3].Endtime
    assert len(events) == 4


@pytest.mark.parametrize("touching, kept", [(False, [1, 3, 4]), (True, [4])])
def test_wake_exclusion_endpoint_policy(touching, kept):
    events = event_table([("wake", 10, 20), ("arousal", 0, 10), ("arousal", 15, 25), ("arousal", 20, 30), ("arousal", 30, 40)])
    filtered = exclude_events_on_wake(events, labels=["arousal"], touching_counts_as_overlap=touching)
    assert filtered.index.tolist() == [0, *kept]
    assert len(events) == 5


def test_composed_callback_uses_each_annotators_own_wake_and_mapping():
    primary = event_table([("n2", 0, 30), ("wake", 10, 20), ("limb_movement", 8, 12), ("limb_movement", 11, 14)])
    alternate = event_table([("n2", 0, 30), ("limb_movement", 8, 12), ("limb_movement", 11, 14)])
    callback = build_callback({
        "name": "sleepwalker.training.callbacks.prepare_sleep_events",
        "merge_labels": ["limb_movement"], "exclude_on_wake": ["limb_movement"],
        "mapping": {"n2": "sleep", "limb_movement": "limb_movement"},
        "touching_counts_as_overlap": True,
    })
    prepared, prepared_extra = callback(primary, alternate)
    assert prepared.Label.tolist() == ["sleep"]
    assert prepared_extra.Label.tolist() == ["sleep", "limb_movement"]
    assert prepared_extra.iloc[1].Endtime == alternate.iloc[2].Endtime
    _, no_extra = prepare_sleep_events(primary, None, mapping={"n2": "sleep"})
    assert no_extra is None
    mapper = build_callback({"name": "sleepwalker.training.callbacks.map_events", "mapping": {"n2": "sleep"}})
    assert mapper(primary, None)[0].Label.tolist() == ["sleep"]


@pytest.mark.parametrize("timezone", [None, "Europe/Berlin"])
def test_event_index_nested_events_half_open_boundaries_and_retained_dataframe(timezone):
    events = event_table([("arousal", 0, 10), ("arousal", 1, 2), ("arousal", 10, 12), ("sleep", 0, 20)], timezone=timezone)
    events["SourceLabel"] = ["A", "B", "C", "D"]
    events.index = [4, 9, 3, 2]
    expected = events.copy()
    index = EventIndex(events)
    origin = events.iloc[0].Starttime
    timeline = index.query(origin, origin + pd.Timedelta(seconds=21), freq="1s", labels=["arousal", "sleep", "unobserved"])
    assert timeline.arousal.tolist() == [1] * 12 + [0] * 9
    assert timeline.sleep.tolist() == [1] * 20 + [0]
    assert not timeline.unobserved.any()
    pd.testing.assert_frame_equal(index.events, expected)
    events.loc[4, "Endtime"] = origin + pd.Timedelta(seconds=100)
    pd.testing.assert_frame_equal(index.events, expected)
    pd.testing.assert_frame_equal(index.query(origin, origin + pd.Timedelta(seconds=21), freq="1s", labels=["arousal", "sleep", "unobserved"]), timeline)


def test_trimming_removes_wake_around_sleep_but_keeps_wake_inside_it():
    stages = event_table([("wake", 0, 30), ("n2", 30, 60), ("wake", 60, 90), ("rem", 90, 120), ("wake", 120, 150)])
    trimmed, _ = trim_event(stages, None, ["n2", "rem"])
    assert trimmed["Label"].tolist() == ["n2", "wake", "rem"]
