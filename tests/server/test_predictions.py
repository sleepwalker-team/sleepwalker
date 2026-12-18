import math
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
import pytest
from fastapi.testclient import TestClient
from pyedflib import highlevel

from sleepwalker.server.app import create_app
from sleepwalker.server.core.sessions import SessionService, SessionState
from sleepwalker.server.recording.signals import SignalSamples, read_signal
from sleepwalker.server.recording.study import read_study
from sleepwalker.server.results.predictions import PredictionKind, PredictionResult, PredictionStore, background_class, epoch_starts, model_events, records, resolve_epoch_start
from tests.server.utils import edf_meta

SLEEP = pd.DataFrame({"time": [pd.Timestamp("2025-01-01 00:00:15"), pd.Timestamp("2025-01-01 00:00:45")], "prob__wake": [0.9, 0.2], "prob__n1": [0.1, 0.8]})


def result(session_id="sess-a", model_id="model-a", task="sleep_stage", classes=("wake", "n1"), resolution=30.0, frame=SLEEP, kind=PredictionKind.EPOCH, **changes):
    return PredictionResult(session_id=session_id, model_id=model_id, task=task, classes=classes, resolution=resolution, frame=frame.copy(), kind=kind, **changes)


def arousal(times, arousal_probabilities, resolution=5.0):
    frame = pd.DataFrame({"time": times, "prob__no_arousal": [1 - p for p in arousal_probabilities], "prob__arousal": arousal_probabilities})
    return dict(task="arousal", classes=("no_arousal", "arousal"), resolution=resolution, frame=frame, kind=PredictionKind.EVENT)


def prediction_app(**changes):
    sessions = SessionService()
    session = sessions.create(source_files=[])
    session.state, session.edf = SessionState.READY, edf_meta(duration=60.0)
    store = PredictionStore()
    # The prediction ID is named after its task here, so URLs and event IDs stay readable.
    store.add(result(session_id=session.id, model_id="sleep-model", id=changes.get("task", "sleep_stage"), **changes))
    return create_app(session_service=sessions, prediction_store=store), session


# Store and interval logic

def test_prediction_store_keeps_every_model_run_and_copies_frames() -> None:
    store = PredictionStore()
    first, other_model, same_model_again = result(), result(model_id="model-b"), result()
    for added in (first, other_model, same_model_again, result(session_id="sess-b")):
        store.add(added)
    first.frame.loc[0, "prob__wake"] = 0.0

    assert len({first.id, other_model.id, same_model_again.id}) == 3 and first.id.startswith("pred_")
    assert store.get("sess-a", first.id).frame.loc[0, "prob__wake"] == 0.9
    assert [stored.id for stored in store.list_for_session("sess-a")] == [first.id, other_model.id, same_model_again.id]
    assert store.delete_session("sess-a") == 3 and store.list_for_session("sess-a") == []
    assert len(store.list_for_session("sess-b")) == 1


@pytest.mark.parametrize("absolute", [False, True])
def test_epoch_starts_follow_actual_predictions_not_a_zero_based_grid(absolute):
    times = [60.0, 40.0]
    if absolute:
        times = [pd.Timestamp("2025-01-01") + pd.Timedelta(seconds=time) for time in times]
    starts = epoch_starts(PredictionResult("sess-test", "model", "desaturation", ("negative", "positive"), 10.0, pd.DataFrame({"time": times})), datetime(2025, 1, 1))
    assert starts == [35.0, 55.0]
    assert resolve_epoch_start(35.0000001, 120, 10, starts) == 35.0


@pytest.mark.parametrize(("start", "starts"), [(start, [35.0, 55.0]) for start in (-1.0, 0.0, 30.0, 35.1, 45.0, float("nan"), float("inf"))] + [(0, []), (115, [115.0])])
def test_epoch_start_resolution_rejects_invalid_missing_or_incomplete_intervals(start, starts):
    with pytest.raises(ValueError):
        resolve_epoch_start(start, 120, 10, starts)
    assert resolve_epoch_start(110, 120, 10, [110.0]) == 110.0


@pytest.mark.parametrize(("classes", "expected"), [
    (("no_arousal", "arousal"), "no_arousal"),
    (("desaturation", "no desaturation"), "no desaturation"),
    (("apnea", "hypopnea", "Regular breathing"), "Regular breathing"),
    (("wake", "n1", "n2", "n3", "rem"), None),
    (("none", "no_event", "event"), None),
    (("north", "notch"), None),
])
def test_background_class_needs_exactly_one_negative_class(classes, expected) -> None:
    assert background_class(classes) == expected


def test_model_events_merge_adjacent_intervals_of_the_same_class() -> None:
    classes = ("apnea", "hypopnea", "regular breathing")
    probabilities = [(0.1, 0.1, 0.8), (0.6, 0.3, 0.1), (0.8, 0.1, 0.1), (0.2, 0.7, 0.1), (0.1, 0.1, 0.8), (0.1, 0.5, 0.4)]
    frame = pd.DataFrame({"time": [i + 0.5 for i in range(len(probabilities))]} | {f"prob__{label}": [row[i] for row in probabilities] for i, label in enumerate(classes)})
    events = model_events(PredictionResult("sess-test", "model", "breathing", classes, 1.0, frame, PredictionKind.EVENT, id="pred-a"), datetime(2025, 1, 1))
    # The prediction ID in the event ID keeps the events of two model runs apart.
    assert list(events[["id", "start", "end", "label"]].itertuples(index=False, name=None)) == [
        ("model:pred-a:1000", 1.0, 3.0, "apnea"),
        ("model:pred-a:3000", 3.0, 4.0, "hypopnea"),
        ("model:pred-a:5000", 5.0, 6.0, "hypopnea"),
    ]
    # Probabilities of an event are the mean over its merged intervals.
    merged = [record["probabilities"] for record in records(events, classes)]
    assert merged[0] == pytest.approx({"apnea": 0.7, "hypopnea": 0.2, "regular breathing": 0.1})
    assert merged[2]["hypopnea"] == pytest.approx(0.5)


def test_model_events_do_not_bridge_missing_intervals() -> None:
    gapped = result(**arousal([0.5, 2.5], [0.9, 0.9], resolution=1.0))
    assert list(model_events(gapped, datetime(2025, 1, 1))[["start", "end"]].itertuples(index=False, name=None)) == [(0.0, 1.0), (2.0, 3.0)]
    assert model_events(replace(gapped, kind=PredictionKind.EPOCH), datetime(2025, 1, 1)).empty


# Prediction endpoints

def test_get_predictions_filters_requested_time_range() -> None:
    app, session = prediction_app()
    with TestClient(app) as client:
        response = client.get(f"/api/v1/sessions/{session.id}/predictions/sleep_stage?start=35&end=50")
    assert response.status_code == 200
    assert response.json() == {"id": "sleep_stage", "task": "sleep_stage", "kind": "epoch", "classes": ["wake", "n1"], "predictions": [{"start": 30.0, "end": 60.0, "label": "n1", "probabilities": {"wake": 0.2, "n1": 0.8}}], "downsampled": False}


@pytest.mark.parametrize(("path", "status", "code"), [
    ("/sleep_stage?start=50&end=40", 400, "INVALID_TIME_RANGE"),
    ("/sleep_stage?max_points=1", 400, "INVALID_MAX_POINTS"),
    ("/unknown", 404, "PREDICTION_NOT_FOUND"),
    ("?time=-1", 400, "INVALID_TIME_RANGE"),
    ("?time=61", 400, "INVALID_TIME_RANGE"),
])
def test_prediction_endpoints_reject_invalid_requests(path, status, code) -> None:
    app, session = prediction_app()
    with TestClient(app) as client:
        response = client.get(f"/api/v1/sessions/{session.id}/predictions{path}")
    assert response.status_code == status and response.json()["error"]["code"] == code


def test_get_event_predictions_returns_intervals_and_events() -> None:
    app, session = prediction_app(**arousal([7.5, 12.5, 17.5, 42.5], [0.1, 0.8, 0.6, 0.9]))
    with TestClient(app) as client:
        body = client.get(f"/api/v1/sessions/{session.id}/predictions/arousal?start=11&end=20").json()
    assert [(p["start"], p["label"]) for p in body["predictions"]] == [(10.0, "arousal"), (15.0, "arousal")]
    assert body["events"] == [{"id": "model:arousal:10000", "start": 10.0, "end": 20.0, "label": "arousal", "probabilities": {"no_arousal": pytest.approx(0.3), "arousal": pytest.approx(0.7)}}]


def test_get_context_returns_prediction_of_every_task_at_time_or_null_in_gaps() -> None:
    app, session = prediction_app(frame=SLEEP.iloc[:1])
    with TestClient(app) as client:
        hit = client.get(f"/api/v1/sessions/{session.id}/predictions?time=5").json()
        gap = client.get(f"/api/v1/sessions/{session.id}/predictions?time=45").json()
    assert hit == {"time": 5.0, "predictions": {"sleep_stage": {"start": 0.0, "end": 30.0, "label": "wake", "probabilities": {"wake": 0.9, "n1": 0.1}}}}
    assert gap == {"time": 45.0, "predictions": {"sleep_stage": None}}


def test_get_predictions_applies_label_corrections() -> None:
    app, session = prediction_app()
    app.state.annotation_service.set_label(session.id, "sleep_stage", 30.0, "wake")
    with TestClient(app) as client:
        response = client.get(f"/api/v1/sessions/{session.id}/predictions/sleep_stage?start=10&end=60&corrected=true")
    assert response.json()["corrected"] == [
        {"start": 0.0, "end": 30.0, "label": "wake", "probabilities": {"wake": 0.9, "n1": 0.1}, "source": "model"},
        {"start": 30.0, "end": 60.0, "label": "wake", "source": "human"},
    ]


def test_get_predictions_applies_event_edits() -> None:
    app, session = prediction_app(**arousal([7.5, 12.5, 42.5], [0.9, 0.1, 0.8]))
    annotations = app.state.annotation_service
    annotations.delete_event(session.id, "arousal", "model:arousal:5000")
    added = annotations.add_event(session.id, "arousal", 20.0, 25.0, "arousal")
    with TestClient(app) as client:
        response = client.get(f"/api/v1/sessions/{session.id}/predictions/arousal?corrected=true")
    assert response.json()["corrected"] == [
        {"start": 20.0, "end": 25.0, "label": "arousal", "source": "human", "id": added.event_id},
        {"start": 40.0, "end": 45.0, "label": "arousal", "probabilities": {"no_arousal": pytest.approx(0.2), "arousal": 0.8}, "source": "model", "id": "model:arousal:40000"},
    ]


def test_get_predictions_merges_intervals_to_max_points_keeping_peaks_but_not_across_gaps() -> None:
    app, session = prediction_app(**arousal([2.5, 7.5, 12.5, 17.5, 22.5, 27.5], [0.1, 0.7, 0.2, 0.1, 0.1, 0.4]))
    gapped_app, gapped = prediction_app(**arousal([2.5, 7.5, 22.5], [0.1, 0.7, 0.2]))
    with TestClient(app) as client:
        body = client.get(f"/api/v1/sessions/{session.id}/predictions/arousal?max_points=2").json()
    with TestClient(gapped_app) as client:
        gapped_body = client.get(f"/api/v1/sessions/{gapped.id}/predictions/arousal?max_points=2").json()

    assert body["downsampled"] is True
    assert body["predictions"] == [
        {"start": 0.0, "end": 15.0, "label": "no_arousal", "probabilities": {"no_arousal": 0.9, "arousal": 0.7}},
        {"start": 15.0, "end": 30.0, "label": "no_arousal", "probabilities": {"no_arousal": 0.9, "arousal": 0.4}},
    ]
    assert body["events"] == [{"id": "model:arousal:5000", "start": 5.0, "end": 10.0, "label": "arousal", "probabilities": {"no_arousal": pytest.approx(0.3), "arousal": 0.7}}]
    assert [(p["start"], p["end"]) for p in gapped_body["predictions"]] == [(0.0, 5.0), (5.0, 10.0), (20.0, 25.0)]


# Signals

def downsample_extrema(times, values, max_points):
    """Reference: first and last sample plus the strongest sample per bucket, over the whole range at once."""
    if len(times) <= max_points:
        return times, values
    interior = len(times) - 2
    buckets = min(max_points - 2, interior)
    indices = [0] + [max(range(1 + math.floor(b * interior / buckets), 1 + math.floor((b + 1) * interior / buckets)), key=lambda i: abs(values[i])) for b in range(buckets)] + [len(times) - 1]
    return [times[i] for i in indices], [values[i] for i in indices]


@pytest.fixture
def recording(tmp_path):
    """A real 12 s EDF at 10 Hz with two opposite spikes."""
    values = np.sin(np.arange(120))
    values[19], values[20] = 99.0, -99.0
    path = tmp_path / "test.edf"
    highlevel.write_edf(str(path), [values], [highlevel.make_signal_header("EEG", sample_frequency=10, physical_min=-100, physical_max=100)], highlevel.make_header(startdate=datetime(2025, 1, 1)))
    with pyedflib.EdfReader(str(path)) as reader:
        stored = reader.readSignal(0)  # values as quantized by EDF
    return path, read_study([path]), stored


@pytest.mark.parametrize("max_points", [2, 3, 4, 7, 23, 200])
def test_chunked_reader_matches_extrema_of_whole_range(recording, max_points, monkeypatch):
    path, edf, stored = recording
    monkeypatch.setattr("sleepwalker.server.recording.signals.SIGNAL_CHUNK_SIZE", 7)
    start, end = 0.15, 11.95
    indices = [index for index in range(len(stored)) if start <= index / 10.0 < end]
    times, values = downsample_extrema([index / 10.0 for index in indices], [float(stored[index]) for index in indices], max_points)
    actual = read_signal(path, edf, "EEG", start, end, max_points=max_points)
    assert actual.times == times and actual.values == pytest.approx(values)
    assert actual.sample_count == len(indices) and len(actual.times) <= max_points


def test_large_signal_is_read_in_bounded_chunks_not_as_one_array(monkeypatch):
    read_sizes = []
    start_time = pd.Timestamp("2025-01-01")

    def fake_read_edf_native(_path, channels, start, end):
        period = pd.to_timedelta(0.1, unit="s")
        first, stop = int((start - start_time) / period), int((end - start_time) / period)
        read_sizes.append(stop - first)
        return {10.0: pd.DataFrame({channels[0]: np.arange(first, stop, dtype=float)})}

    monkeypatch.setattr("sleepwalker.server.recording.signals.read_edf_native", fake_read_edf_native)
    samples = read_signal(Path("large.edf"), {"start": start_time, "duration_s": 1_000_000.0, "signals": ["EEG"], "fs": {"EEG": 10.0}}, "EEG", 0.0, 1_000_000.0, max_points=128)
    assert len(samples.times) == len(samples.values) == 128
    assert samples.sample_count == sum(read_sizes) == 10_000_000 and max(read_sizes) <= 2**20
    assert (samples.times[0], samples.times[-1], samples.values[-1]) == (0.0, 999_999.9, 9_999_999.0)


@pytest.mark.parametrize(("query", "status", "code"), [("EEG?start=0&end=3600&max_points=23", 200, None), ("EEG?max_points=1", 400, "INVALID_MAX_POINTS"), ("unknown", 404, "SIGNAL_NOT_FOUND")])
def test_signal_endpoint_on_a_real_edf(query, status, code) -> None:
    sessions = SessionService()
    session = sessions.create([Path(__file__).parents[1] / "data" / "signals_01.edf"])
    session.state, session.edf = SessionState.READY, edf_meta(duration=3600.0)
    with TestClient(create_app(session_service=sessions)) as client:
        response = client.get(f"/api/v1/sessions/{session.id}/signals/{query}")
    assert response.status_code == status
    if code:
        assert response.json()["error"]["code"] == code
    else:
        body = response.json()
        assert (body["signal"], body["start"], body["end"], body["downsampled"], len(body["points"])) == ("EEG", 0.0, 3600.0, True, 23)
        assert (body["points"][0][0], body["points"][-1][0]) == (0.0, 3599.995)
