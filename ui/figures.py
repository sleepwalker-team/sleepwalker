"""Session-scoped Plotly figures of the local EDF copies, resampled in the UI process."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from threading import RLock
from typing import Any

import numpy as np
from plotly.subplots import make_subplots
from plotly_resampler import FigureResampler

from sleepwalker.core.signal import read_edf_native

from sleepwalker.server.core.sessions import Session, SessionService, SessionState
from sleepwalker.server.recording.signals import SignalNotFoundError


class PlotSessionNotFoundError(LookupError):
    pass


class PlotFigureNotFoundError(LookupError):
    pass


def create_resampler(signals: Sequence[str], units: dict[str, str], max_points: int):
    figure = FigureResampler(make_subplots(rows=len(signals), cols=1, shared_xaxes=True, subplot_titles=list(signals)), default_n_shown_samples=max_points)
    for row, signal in enumerate(signals, start=1):
        figure.update_yaxes(title_text=units[signal], row=row, col=1)
    figure.update_xaxes(title_text="Time (s)", row=len(signals), col=1)
    return figure


@dataclass
class PlotView:
    figure: Any
    lock: Any = field(default_factory=RLock)


class PlotlyService:
    def __init__(self, session_service: SessionService, *, figure_factory: Callable = create_resampler):
        self.session_service = session_service
        self.figure_factory = figure_factory
        self._views: dict[tuple[str, str], PlotView] = {}
        self._pending: dict[tuple[str, str], object] = {}
        self._lock = RLock()

    def get_session(self, session_id: str) -> Session:
        session = self.session_service.get(session_id)
        if session is None:
            self.delete_session(session_id)
            raise PlotSessionNotFoundError(session_id)
        return session

    def create_figure(self, session_id: str, signal_ids: Sequence[str], *, view_id: str = "main", max_points: int = 2000) -> dict:
        if not isinstance(view_id, str) or not view_id.strip():
            raise ValueError("view_id must be a non-empty string.")
        if type(max_points) is not int or not 3 <= max_points <= 100_000:
            raise ValueError("Plot max_points must be between 3 and 100000.")
        if isinstance(signal_ids, str) or not signal_ids or any(not isinstance(value, str) for value in signal_ids):
            raise ValueError("Select one or more signal IDs.")
        if len(set(signal_ids)) != len(signal_ids):
            raise ValueError("Signal IDs must be unique.")
        session = self.get_session(session_id)
        if session.state != SessionState.READY or session.edf is None or len(session.source_files) != 1:
            raise ValueError("Plotting requires a ready, single-EDF session.")
        unknown = [signal_id for signal_id in signal_ids if signal_id not in session.edf["signals"]]
        if unknown:
            raise SignalNotFoundError(unknown[0])
        signals = list(signal_ids)

        key, ticket = (session_id, view_id), object() # only the newest request for this view stores its figure
        with self._lock:
            self._pending[key] = ticket
        try:
            # Import optional dependencies before loading any full-resolution arrays.
            figure = self.figure_factory(signals, session.edf["units"], max_points)
            groups = read_edf_native(session.source_files[0], signals, None, None)  # {sample rate: frame with absolute time index}
            times = {rate: (frame.index - session.edf["start"]).total_seconds().to_numpy() for rate, frame in groups.items()}
            for row, signal in enumerate(signals, start=1):
                rate = next((rate for rate, frame in groups.items() if signal in frame), None)
                if rate is None:
                    raise SignalNotFoundError(signal)
                figure.add_trace({"type": "scattergl", "name": signal, "mode": "lines"}, hf_x=times[rate], hf_y=groups[rate][signal].to_numpy(dtype=np.float32), row=row, col=1)
            initial = figure.to_plotly_json()
            with self._lock:
                # DELETE/close or a newer selection must not resurrect an old figure.
                if self.get_session(session_id) is not session:
                    raise PlotSessionNotFoundError(session_id)
                if self._pending.get(key) is not ticket:
                    raise PlotFigureNotFoundError(key)
                self._views[key] = PlotView(figure)
            return initial
        finally:
            with self._lock:
                if self._pending.get(key) is ticket:
                    del self._pending[key]

    def update_figure(self, session_id: str, relayout_data: dict | None, *, view_id: str = "main"):
        session = self.get_session(session_id)
        if relayout_data is not None and not isinstance(relayout_data, dict):
            raise ValueError("relayout_data must be a dictionary or None.")
        with self._lock:
            view = self._views.get((session_id, view_id))
        if view is None:
            raise PlotFigureNotFoundError((session_id, view_id))
        with view.lock:
            patch = view.figure.construct_update_data_patch(relayout_data)
            with self._lock:
                # Discard in-flight updates after deletion or figure replacement.
                if self.session_service.peek(session_id) is not session:
                    raise PlotSessionNotFoundError(session_id)
                if self._views.get((session_id, view_id)) is not view:
                    raise PlotFigureNotFoundError((session_id, view_id))
            return patch

    def has_figure(self, session_id: str, *, view_id: str = "main") -> bool:
        with self._lock:
            return (session_id, view_id) in self._views

    def delete_figure(self, session_id: str, *, view_id: str = "main") -> bool:
        with self._lock:
            key = (session_id, view_id)
            pending = self._pending.pop(key, None)
            view = self._views.pop(key, None)
            return view is not None or pending is not None

    def delete_session(self, session_id: str) -> int:
        with self._lock:
            keys = {key for key in self._views.keys() | self._pending.keys() if key[0] == session_id}
            for key in keys:
                self._views.pop(key, None)
                self._pending.pop(key, None)
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._views.clear()
            self._pending.clear()
