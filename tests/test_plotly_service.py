import weakref
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sleepwalker.server.recording.plots import PlotFigureNotFoundError, PlotlyService, PlotSessionNotFoundError
from sleepwalker.server.core.sessions import SessionService
from sleepwalker.server.recording.signals import SignalNotFoundError
from sleepwalker.server.core.sessions import SessionState
from tests.utils import edf_meta


def make_session(service, source_path=Path("recording.edf")):
    session = service.create([source_path])
    session.state = SessionState.READY
    session.edf = edf_meta(["eeg"], duration=100., sample_rate=100.)
    return session


class FakeReader:
    def __init__(self):
        self.calls = []

    def read(self, path, signals, start, end):
        """Stands in for sleepwalker's read_edf_native."""
        self.calls.append((path, list(signals)))
        index = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(10_000) / 100, unit="s")
        return {100.0: pd.DataFrame({signal: np.sin(np.arange(10_000) / 100) for signal in signals}, index=index)}


class FakeFigure:
    def __init__(self, signals, units, max_points):
        self.max_points = max_points
        self.data = []
        self.updates = []

    def add_trace(self, trace, *, hf_x, hf_y, row, col):
        self.data.append((trace, hf_x, hf_y))

    def to_plotly_json(self):
        return {"data": [{"name": trace[0]["name"]} for trace in self.data], "layout": {}}

    def construct_update_data_patch(self, relayout):
        self.updates.append(relayout)
        return {"patch": relayout}


def use_reader(monkeypatch):
    reader = FakeReader()
    # Looked up on every call, so tests may still replace reader.read.
    monkeypatch.setattr("sleepwalker.server.recording.plots.read_edf_native", lambda *args: reader.read(*args))
    return reader


def make_service(monkeypatch):
    sessions = SessionService()
    reader = use_reader(monkeypatch)
    return PlotlyService(sessions, figure_factory=FakeFigure), sessions, reader


def test_plot_views_are_scoped_to_session_and_view_and_do_not_reread_on_zoom(monkeypatch):
    plots, sessions, reader = make_service(monkeypatch)
    first, second = make_session(sessions), make_session(sessions, Path("other.edf"))
    plots.create_figure(first.id, ["eeg"])
    plots.create_figure(second.id, ["eeg"])
    plots.create_figure(first.id, ["eeg"], view_id="second-graph")
    relayout = {"xaxis.range[0]": 10, "xaxis.range[1]": 11}
    assert plots.update_figure(first.id, relayout) == {"patch": relayout}
    assert len(reader.calls) == 3
    assert plots._views[(first.id, "main")].figure.updates == [relayout]
    assert plots._views[(second.id, "main")].figure.updates == []
    assert plots._views[(first.id, "second-graph")].figure.updates == []


def test_replacing_or_closing_figure_drops_old_state(monkeypatch):
    plots, sessions, _ = make_service(monkeypatch)
    session = make_session(sessions)
    plots.create_figure(session.id, ["eeg"])
    old_figure = weakref.ref(plots._views[(session.id, "main")].figure)
    plots.create_figure(session.id, ["eeg"])
    assert old_figure() is None
    current_figure = weakref.ref(plots._views[(session.id, "main")].figure)
    assert plots.delete_figure(session.id)
    assert current_figure() is None
    assert not plots.delete_figure(session.id)
    with pytest.raises(PlotFigureNotFoundError):
        plots.update_figure(session.id, {})


def test_deleting_session_releases_only_its_figures(monkeypatch):
    plots, sessions, _ = make_service(monkeypatch)
    first, second = make_session(sessions), make_session(sessions)
    plots.create_figure(first.id, ["eeg"])
    plots.create_figure(second.id, ["eeg"])
    assert plots.delete_session(first.id) == 1
    assert not plots.has_figure(first.id)
    assert plots.has_figure(second.id)
    plots.clear()
    assert not plots.has_figure(second.id)


def test_zoom_renews_session_and_expired_session_rejects_updates(monkeypatch):
    now = datetime(2026, 10, 14, tzinfo=timezone.utc)
    sessions = SessionService(clock=lambda: now)
    use_reader(monkeypatch)
    plots = PlotlyService(sessions, figure_factory=FakeFigure)
    session = make_session(sessions)
    plots.create_figure(session.id, ["eeg"])
    now += timedelta(hours=1)
    plots.update_figure(session.id, {})
    assert session.expires_at == now + timedelta(hours=2)
    now += timedelta(hours=3)
    with pytest.raises(PlotSessionNotFoundError):
        plots.update_figure(session.id, {})
    assert not plots.has_figure(session.id)


def test_delete_during_signal_read_does_not_resurrect_plot(monkeypatch):
    plots, sessions, reader = make_service(monkeypatch)
    session = make_session(sessions)
    original = reader.read

    def read_and_delete(path, signals, start, end):
        data = original(path, signals, start, end)
        sessions.delete(session.id)
        plots.delete_session(session.id)
        return data

    reader.read = read_and_delete
    with pytest.raises(PlotSessionNotFoundError):
        plots.create_figure(session.id, ["eeg"])
    assert not plots.has_figure(session.id)


def test_delete_during_update_discards_patch(monkeypatch):
    plots, sessions, _ = make_service(monkeypatch)
    session = make_session(sessions)
    plots.create_figure(session.id, ["eeg"])

    def update_and_delete(_relayout):
        sessions.delete(session.id)
        plots.delete_session(session.id)
        return {"stale": True}

    plots._views[(session.id, "main")].figure.construct_update_data_patch = update_and_delete
    with pytest.raises(PlotSessionNotFoundError):
        plots.update_figure(session.id, {})


def test_closing_view_during_signal_read_does_not_recreate_it(monkeypatch):
    plots, sessions, reader = make_service(monkeypatch)
    session = make_session(sessions)
    original = reader.read

    def read_and_close(path, signals, start, end):
        data = original(path, signals, start, end)
        assert plots.delete_figure(session.id)
        return data

    reader.read = read_and_close
    with pytest.raises(PlotFigureNotFoundError):
        plots.create_figure(session.id, ["eeg"])
    assert not plots.has_figure(session.id)
    assert plots._pending == {}


def test_newer_selection_wins_if_previous_signal_read_finishes_later(monkeypatch):
    plots, sessions, reader = make_service(monkeypatch)
    session = make_session(sessions)
    original = reader.read

    def read_with_new_selection(path, signals, start, end):
        data = original(path, signals, start, end)
        if len(reader.calls) == 1:
            plots.create_figure(session.id, ["eeg"], max_points=300)
        return data

    reader.read = read_with_new_selection
    with pytest.raises(PlotFigureNotFoundError):
        plots.create_figure(session.id, ["eeg"], max_points=20)
    assert plots._views[(session.id, "main")].figure.max_points == 300
    assert plots._pending == {}


@pytest.mark.parametrize("signals,max_points,view_id", [
    ([], 20, "main"), (["eeg", "eeg"], 20, "main"), ("eeg", 20, "main"),
    (["eeg"], 2, "main"), (["eeg"], True, "main"), (["eeg"], 100001, "main"), (["eeg"], 20, ""),
])
def test_invalid_plot_parameters_are_rejected_before_loading(signals, max_points, view_id, monkeypatch):
    plots, sessions, reader = make_service(monkeypatch)
    session = make_session(sessions)
    with pytest.raises(ValueError):
        plots.create_figure(session.id, signals, max_points=max_points, view_id=view_id)
    assert reader.calls == []


def test_unknown_signal_and_unready_session_are_rejected(monkeypatch):
    plots, sessions, reader = make_service(monkeypatch)
    session = make_session(sessions)
    with pytest.raises(SignalNotFoundError):
        plots.create_figure(session.id, ["missing"])
    session.state = SessionState.PROCESSING
    with pytest.raises(ValueError):
        plots.create_figure(session.id, ["eeg"])
    assert reader.calls == []


def test_signal_missing_from_recording_raises(monkeypatch):
    plots, sessions, reader = make_service(monkeypatch)
    session = make_session(sessions)
    reader.read = lambda *args: {}
    with pytest.raises(SignalNotFoundError):
        plots.create_figure(session.id, ["eeg"])
    assert not plots.has_figure(session.id)
