"""Boundary filling for timestamped signal windows."""

import numpy as np
import pandas as pd


def fill_signal(data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, *, fill: str = "edge") -> pd.DataFrame | None:
    """Fill missing boundary samples, or reject; never fill annotation labels."""
    if fill not in {"edge", "reflect", "reject"}:
        raise ValueError("fill must be edge, reflect or reject.")
    if data.empty:
        return None
    period = pd.to_timedelta(data.index.freq) if data.index.freq is not None else data.index[1] - data.index[0]  # pyright: ignore[reportAttributeAccessIssue]
    index = pd.date_range(start, periods=round((end - start) / period), freq=period)
    data = data.loc[data.index.isin(index)]
    if data.empty:
        return None
    if fill == "reject":
        return data if data.index.equals(index) else None
    left = index.get_loc(data.index[0])
    if not data.index.equals(index[left:left + len(data)]):
        raise ValueError("Boundary filling requires a contiguous regular signal index.")
    values = np.pad(data.to_numpy(), ((left, len(index) - left - len(data)), (0, 0)), mode="symmetric" if fill == "reflect" else "edge")  # pyright: ignore[reportArgumentType, reportCallIssue]
    return pd.DataFrame(values, index=index, columns=data.columns)
