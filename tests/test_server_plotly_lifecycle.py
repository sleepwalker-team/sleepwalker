from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sleepwalker.server.app import create_app
from sleepwalker.server.recording.plots import PlotFigureNotFoundError, PlotSessionNotFoundError
from sleepwalker.server.core.sessions import SessionState
from tests.utils import edf_meta


class FakeFigure:
    def __init__(self, _signals, _units, _max_points):
        pass

    def add_trace(self, *_args, **_kwargs):
        pass

    def to_plotly_json(self):
        return {"data": [], "layout": {}}

    def construct_update_data_patch(self, _relayout):
        return {"update": True}


def fake_read(_path, signals, _start, _end):
    return {1.0: pd.DataFrame({signal: np.arange(10.) for signal in signals}, index=pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(10.), unit="s"))}


def prepare_plot(app, monkeypatch):
    session = app.state.session_service.create([Path("recording.edf")])
    session.state, session.edf = SessionState.READY, edf_meta(["eeg"], sample_rate=100)
    plots = app.state.plotly_service
    plots.figure_factory = FakeFigure
    monkeypatch.setattr("sleepwalker.server.recording.plots.read_edf_native", fake_read)
    plots.create_figure(session.id, ["eeg"])
    return session, plots


@pytest.mark.parametrize("active_job", [False, True])
def test_api_session_delete_immediately_removes_plot_even_with_active_job(active_job, monkeypatch):
    app = create_app()
    with TestClient(app) as client:
        session, plots = prepare_plot(app, monkeypatch)
        if active_job:
            app.state.job_service.create(session.id, "inference")
        response = client.delete(f"/api/v1/sessions/{session.id}")
        assert response.status_code == 204
        assert not plots.has_figure(session.id)
        with pytest.raises(PlotSessionNotFoundError):
            plots.update_figure(session.id, {})


def test_expiration_cleanup_removes_plot_state(monkeypatch):
    app = create_app()
    session, plots = prepare_plot(app, monkeypatch)
    session.expires_at = app.state.session_service.clock() - timedelta(seconds=1)
    assert app.state.session_cleanup_service.cleanup_expired() == [session.id]
    assert not plots.has_figure(session.id)


def test_app_shutdown_clears_plot_state(monkeypatch):
    app = create_app()
    with TestClient(app):
        session, plots = prepare_plot(app, monkeypatch)
        assert plots.has_figure(session.id)
    assert not plots.has_figure(session.id)


def test_plot_adapter_does_not_add_or_replace_rest_routes():
    app = create_app()
    paths = set(app.openapi()["paths"])
    assert "/api/v1/sessions/{session_id}/signals" in paths
    assert "/api/v1/sessions/{session_id}/signals/{signal_id}" in paths
    assert not any("plotly" in path or "figure" in path for path in paths)


def test_closing_view_does_not_delete_the_session(monkeypatch):
    app = create_app()
    session, plots = prepare_plot(app, monkeypatch)
    assert plots.delete_figure(session.id)
    assert app.state.session_service.peek(session.id) is session
    with pytest.raises(PlotFigureNotFoundError):
        plots.update_figure(session.id, {})
