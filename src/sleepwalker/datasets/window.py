"""Boundary filling for timestamped signal windows."""

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset


def index_step(index: pd.Index) -> pd.Timedelta:
    """Spacing of a regular time index."""
    times = pd.DatetimeIndex(index)
    freq = times.freq or pd.infer_freq(times)
    if freq is None:
        raise ValueError("A regular time index is required.")
    return pd.Timedelta(to_offset(freq).nanos, unit="ns")


def fill_signal(data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, *, fill: str = "edge") -> pd.DataFrame | None:
    """Fill missing boundary samples, or reject; never fill annotation labels."""
    if fill not in {"edge", "reflect", "reject"}:
        raise ValueError("fill must be edge, reflect or reject.")
    if data.empty:
        return None
    freq = pd.DatetimeIndex(data.index).freq
    period = data.index[1] - data.index[0] if freq is None else pd.Timedelta(freq.nanos, unit="ns")
    index = pd.date_range(start, periods=round((end - start) / period), freq=period)
    data = data.loc[data.index.isin(index)]
    if data.empty:
        return None
    if fill == "reject":
        return data if data.index.equals(index) else None
    left = int(index.searchsorted(data.index[0]))
    if not data.index.equals(index[left:left + len(data)]):
        raise ValueError("Boundary filling requires a contiguous regular signal index.")
    values = np.pad(data.to_numpy(), ((left, len(index) - left - len(data)), (0, 0)), mode="symmetric" if fill == "reflect" else "edge")
    return pd.DataFrame(values, index=index, columns=data.columns)
