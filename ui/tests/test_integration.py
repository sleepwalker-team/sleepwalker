from pathlib import Path
import re

import httpx2 as httpx
import numpy as np
import pandas as pd
import pytest
from dash import no_update
from fastapi.testclient import TestClient

from sleepwalker.server.app import create_app
from sleepwalker.server.core.storage import TemporaryStorage
from sleepwalker.server.core.sessions import SessionService, SessionState
from tests.server.utils import edf_meta

from ui.app import create_ui_app
from ui.figures import PlotlyService
from ui.plots import POINTS_PER_CHANNEL, PlotController, apply_assignments, time_range, with_buffer

EDF = Path(__file__).resolve().parents[2] / "tests" / "data" / "signals_01.edf"


class Reader:
    def __init__(self):
        self.calls = 0
        self.x = np.arange(100_000, dtype=float) / 1000
        self.y = np.sin(self.x)
        self.y[50_123] = 20

    def read(self, path, signals, start, end):
        self.calls += 1
        return {1000.0: pd.DataFrame({signal: self.y for signal in signals}, index=pd.Timestamp("2025-01-01") + pd.to_timedelta(self.x, unit="s"))}


@pytest.fixture
def api(tmp_path):
    return create_app(temporary_storage=TemporaryStorage(tmp_path / "server"))


@pytest.fixture
def ui(api, tmp_path):
    """The UI with its API in the same process, reached through the same proxy as a remote one."""
    return create_ui_app(httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://api"), TemporaryStorage(tmp_path / "ui"))


@pytest.fixture
def service():
    return PlotlyService(SessionService())


def prepared(service, monkeypatch):
    session = service.session_service.create([Path("synthetic.edf")])
    session.state, session.edf = SessionState.READY, edf_meta(["EEG", "EOG"], duration=100, sample_rate=1000)
    reader = Reader()
    monkeypatch.setattr("ui.figures.read_edf_native", reader.read)
    return session, reader


def command(session, view="tab-1", **changes):
    return {"session": session.id, "view": view, "channels": ["EEG"], "range": [50.12, 50.13], "revision": 1, **changes}


def test_ui_serves_local_assets_and_forwards_the_api(api, ui):
    schema = api.openapi()
    with TestClient(ui) as client:
        assert client.get("/").url.path == "/ui/"
        assert 'lang="de"' in client.get("/ui/").text
        assert client.get("/ui/config").json()["ui"] == "sleepwalker"
        assert client.get("/ui/assets/app.js").status_code == 200
        for asset in ["app.js", "timeline.js", "corrections.js", "styles.css"]:
            response = client.get(f"/ui/assets/{asset}?v=test-version")
            assert response.headers["Cache-Control"] == "no-cache"
            assert client.get(f"/ui/assets/{asset}?v=test-version", headers={"If-None-Match":response.headers["ETag"]}).status_code == 304
        assert client.get("/ui/plot/").status_code == 200
        assert client.get("/ui/plot/_dash-layout").status_code == 200
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/openapi.json").json() == schema
        assert not any(path.startswith("/ui") for path in schema["paths"])


def test_browser_modules_and_html_share_a_version_and_all_required_elements():
    assets = Path(__file__).resolve().parents[1] / "assets"
    html = (assets / "index.html").read_text()
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    source = (assets / "app.js").read_text()
    required = set(re.findall(r'\$\("([^"]+)"\)', source))
    required.update(re.findall(r'(?:show|text|bind)\("([^"]+)"', source))
    assert not required - ids
    version = re.search(r'/ui/assets/app.js\?v=([^"&]+)', html).group(1)
    assert f"/ui/assets/styles.css?v={version}" in html
    for name in ["app.js", "timeline.js"]:
        imports = re.findall(r'from "(\./[^"]+)"', (assets / name).read_text())
        assert imports
        assert all(url.endswith(f"?v={version}") for url in imports)


def test_initial_visible_range_uses_original_samples_without_second_read(service, monkeypatch):
    session, reader = prepared(service, monkeypatch)
    controller = PlotController(service)
    initial, status = controller.render(command(session))
    assert initial["layout"]["xaxis"]["range"] == [50.12, 50.13]
    assert initial["layout"]["yaxis"]["fixedrange"] is True
    assert initial["layout"]["xaxis"]["fixedrange"] is False
    assert initial["layout"]["xaxis"]["minallowed"] == 0
    assert initial["layout"]["xaxis"]["maxallowed"] == 100
    assert 20 in initial["data"][0]["y"]
    assert len(initial["data"][0]["x"]) <= POINTS_PER_CHANNEL
    patch, status = controller.render(command(session, revision=2), {"xaxis.range[0]": 10, "xaxis.range[1]": 10.2})
    assert patch is not no_update
    assert status["range"] == [10, 10.2]
    assert reader.calls == 1


def test_navigation_before_browser_initialization_returns_complete_reduced_figure(service, monkeypatch):
    session, reader = prepared(service, monkeypatch)
    ui = PlotController(service)
    ui.render(command(session, initialize=True))
    initial, status = ui.render(command(session, initialize=True, revision=2, range=[10., 10.2]))
    assert isinstance(initial, dict)
    assert initial["data"]
    assert initial["layout"]["xaxis"]["range"] == [10., 10.2]
    assert len(initial["data"][0]["x"]) <= POINTS_PER_CHANNEL
    assert reader.calls == 1


def test_data_reaches_five_widths_beyond_the_visible_range(service, monkeypatch):
    session, _ = prepared(service, monkeypatch)
    ui = PlotController(service)
    ui.render(command(session, initialize=True))
    figure, status = ui.render(command(session, initialize=True, revision=2, range=[10., 10.2]))
    x = figure["data"][0]["x"]
    assert status["range"] == [10., 10.2]
    assert figure["layout"]["xaxis"]["range"] == [10., 10.2]
    assert status["loaded"] == pytest.approx([9., 11.2])
    assert min(x) == pytest.approx(9., abs=0.002) and max(x) == pytest.approx(11.2, abs=0.002)


@pytest.mark.parametrize("bounds,expected", [([0., 2.], [0., 12.]), ([98., 100.], [88., 100.]), ([0., 100.], [0., 100.])])
def test_buffer_stays_inside_the_recording(bounds, expected):
    assert with_buffer(bounds, 100., 5) == expected


def test_zoom_resamples_every_subplot_at_the_visible_resolution(service, monkeypatch):
    session, reader = prepared(service, monkeypatch)
    ui = PlotController(service)
    initial, _ = ui.render(command(session, channels=["EEG", "EOG"]))
    for trace in initial["data"]:
        assert 20 in trace["y"]
        assert len(trace["x"]) <= 112  # eleven widths of 0.01 s at 1000 Hz: visible part plus buffer
    for axis in ["xaxis", "xaxis2"]:
        assert initial["layout"][axis]["minallowed"] == 0
        assert initial["layout"][axis]["maxallowed"] == session.edf["duration_s"]
    patch, _ = ui.render(command(session, channels=["EEG", "EOG"], revision=2, range=[20., 20.1]))
    apply_assignments(initial, patch)
    # Visible range [20, 20.1] plus five widths of buffer on each side.
    for trace in initial["data"]:
        assert 1099 <= len(trace["x"]) <= 1102
        assert trace["x"][0] >= 19.5 - 1e-9
        assert trace["x"][-1] <= 20.6 + 1e-9
    assert reader.calls == 1


def open_edf(client):
    with EDF.open("rb") as source:
        response = client.post("/api/v1/sessions", files={"files": ("night.edf", source, "application/octet-stream")})
    assert response.status_code == 201
    return response.json()


def plot(ui, client, session_id, view="edf-tab"):
    request = {"session": session_id, "view": view, "channels": [client.get(f"/api/v1/sessions/{session_id}/signals").json()["signals"][0]["id"]], "range": [10, 10.05], "revision": 1}
    initial, _ = ui.state.plots.render(request)
    assert len(initial["data"][0]["x"]) <= POINTS_PER_CHANNEL
    assert np.diff(initial["data"][0]["x"]).min() <= .01


def test_edf_upload_is_plotted_from_the_local_copy_and_deleted_with_the_session(api, ui, tmp_path):
    with TestClient(ui) as client:
        session = open_edf(client)
        local = tmp_path / "ui" / session["id"] / "night.edf"
        assert local.read_bytes() == EDF.read_bytes()
        assert api.state.session_service.peek(session["id"]).source_files[0].read_bytes() == EDF.read_bytes()
        plot(ui, client, session["id"])
        assert client.delete(f'/api/v1/sessions/{session["id"]}').status_code == 204
        assert not local.parent.exists()
        assert not ui.state.plots.service.has_figure(session["id"], view_id="edf-tab")
        assert api.state.session_service.peek(session["id"]) is None


def test_workspace_import_unpacks_the_edf_locally(api, ui, tmp_path):
    with TestClient(ui) as client:
        exported = client.post(f'/api/v1/sessions/{open_edf(client)["id"]}/exports', json={"mode": "workspace"}).json()
        bundle = client.get(f'/api/v1/exports/{exported["id"]}/download').content
        job = client.post("/api/v1/sessions/import", files={"bundle": ("night.sleepwalker.zip", bundle, "application/zip")}).json()
        assert client.get(f'/api/v1/jobs/{job["id"]}').json()["state"] == "succeeded"
        assert [path.name for path in (tmp_path / "ui" / job["session_id"]).rglob("*")] == ["source", "night.edf"]
        plot(ui, client, job["session_id"])


def test_rejected_upload_leaves_no_local_copy(ui, tmp_path):
    with TestClient(ui) as client:
        response = client.post("/api/v1/sessions", files={"files": ("notes.txt", b"no edf", "text/plain")})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "INVALID_STUDY"
        assert not any(path.name.startswith("sess_") for path in (tmp_path / "ui").iterdir())


def test_unreachable_api_is_reported(tmp_path):
    ui = create_ui_app(httpx.AsyncClient(base_url="http://127.0.0.1:9"), TemporaryStorage(tmp_path / "ui"))
    with TestClient(ui) as client:
        assert client.get("/api/v1/models").json()["error"]["code"] == "API_UNAVAILABLE"


def test_points_per_channel_set_the_buffer_and_rebuild_the_figure(service, monkeypatch):
    session, reader = prepared(service, monkeypatch)
    ui = PlotController(service)
    initial, status = ui.render(command(session, range=[10., 10.2]))
    assert status["loaded"] == pytest.approx([9., 11.2])
    initial, status = ui.render(command(session, range=[10., 10.2], points=50_000, revision=2))
    assert status["loaded"] == pytest.approx([7.6, 12.6])  # twelve widths on each side
    assert len(initial["data"][0]["x"]) <= 50_000
    assert reader.calls == 2
    assert "error" in ui.render(command(session, points=1_000, revision=3))[1]


def test_tabs_and_channel_replacement_do_not_share_or_delete_views(service, monkeypatch):
    session, reader = prepared(service, monkeypatch)
    ui = PlotController(service)
    ui.render(command(session, "one"))
    ui.render(command(session, "two", channels=["EOG"]))
    assert reader.calls == 2
    ui.render(command(session, "one", action="close", revision=2))
    assert not service.has_figure(session.id, view_id="one")
    assert service.has_figure(session.id, view_id="two")
    assert service.session_service.get(session.id) is session
    initial, _ = ui.render(command(session, "two", channels=["EEG", "EOG"], revision=2))
    assert len(initial["data"]) == 2
    assert reader.calls == 3


def test_stale_commands_cannot_replace_current_channel_selection(service, monkeypatch):
    session, reader = prepared(service, monkeypatch)
    ui = PlotController(service)
    ui.render(command(session, channels=["EOG"], revision=5))
    assert ui.render(command(session, channels=["EEG"], revision=4)) == (no_update, no_update)
    assert reader.calls == 1


def test_idle_cleanup_releases_arrays_but_keeps_session(service, monkeypatch):
    session, _ = prepared(service, monkeypatch)
    now = [0]
    ui = PlotController(service, idle_seconds=30, clock=lambda: now[0])
    ui.render(command(session))
    now[0] = 31
    ui.cleanup()
    assert not service.has_figure(session.id, view_id="tab-1")
    assert service.session_service.get(session.id) is session
    ui.render(command(session, revision=2))
    assert service.has_figure(session.id, view_id="tab-1")


@pytest.mark.parametrize("data,expected", [({"xaxis3.range[0]": 5, "xaxis3.range[1]": 7}, [5, 7]), ({"xaxis.range": [-2, 8]}, [0, 10]), ({"xaxis.autorange": True}, [0, 100]), ({"xaxis.range": [95, 105]}, [90, 100]), ({"shapes[0].x0": 10}, None), ({"xaxis.range": [float("nan"), 1]}, None), ({"xaxis.range": [8, 4]}, None)])
def test_time_range_normalizes_subplots_and_rejects_non_navigation(data, expected):
    assert time_range(data, 100) == expected
