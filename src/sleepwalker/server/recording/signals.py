"""Read signal ranges with sleepwalker in bounded chunks, so memory does not grow with the range."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sleepwalker.core.signal import read_edf_native


SIGNAL_CHUNK_SIZE = 2**20
MIN_POINTS = 2
MAX_POINTS_LIMIT = 100_000


class SignalNotFoundError(Exception):
    pass


@dataclass(frozen=True)
class SignalSamples:
    times: list[float]
    values: list[float]
    sample_count: int


def read_signal(source_path: Path, edf: dict, signal_id: str, start: float, end: float, *, max_points: int = 2000) -> SignalSamples:
    """Read the samples in [start, end) seconds, reduced to at most max_points by keeping per-bucket extrema."""
    if signal_id not in edf["signals"]:
        raise SignalNotFoundError(signal_id)
    sample_rate = edf["fs"][signal_id]
    start_index = max(0, math.floor(start * sample_rate))
    end_index = min(round(edf["duration_s"] * sample_rate), math.ceil(end * sample_rate))
    while start_index < end_index and start_index / sample_rate < start:
        start_index += 1
    while end_index > start_index and (end_index - 1) / sample_rate >= end:
        end_index -= 1

    if end_index <= start_index:
        return SignalSamples(times=[], values=[], sample_count=0)

    count = end_index - start_index
    chunks = read_chunks(source_path, edf, signal_id, start_index, end_index)
    if count <= max_points:
        values = [value for _, chunk in chunks for value in chunk.tolist()]
        return SignalSamples(times=[index / sample_rate for index in range(start_index, end_index)], values=values, sample_count=count)

    if max_points == 2:
        first = next(read_chunks(source_path, edf, signal_id, start_index, start_index + 1))[1]
        last = next(read_chunks(source_path, edf, signal_id, end_index - 1, end_index))[1]
        return SignalSamples(times=[start_index / sample_rate, (end_index - 1) / sample_rate], values=[float(first[0]), float(last[0])], sample_count=count)

    indices, values = stream_extrema(chunks, start_index, end_index, max_points)
    return SignalSamples(times=[index / sample_rate for index in indices], values=values, sample_count=count)


def read_chunks(source_path: Path, edf: dict, signal_id: str, start: int, end: int):
    """Yield (first sample index, values) for samples [start, end), read by sleepwalker one chunk at a time."""
    # Same period as read_edf_native, so its index arithmetic hits exactly these samples.
    period = pd.to_timedelta(1.0 / edf["fs"][signal_id], unit="s")
    for index in range(start, end, SIGNAL_CHUNK_SIZE):
        stop = min(index + SIGNAL_CHUNK_SIZE, end)
        frames = read_edf_native(source_path, [signal_id], edf["start"] + index * period, edf["start"] + stop * period)
        if not frames:
            raise SignalNotFoundError(signal_id)
        values = next(iter(frames.values()))[signal_id].to_numpy()
        if len(values) != stop - index:
            raise ValueError("EDF reader returned a different number of samples than requested.")
        yield index, values


def stream_extrema(chunks, start: int, end: int, max_points: int):
    """First and last samples are kept. for each bucket inbetween we keep the highest absolute value for preserving peaks."""
    interior_count = end - start - 2
    bucket_count = max_points - 2
    indices = [start] * max_points
    values = [None] * max_points
    indices[-1] = end - 1
    bucket = 0
    for chunk_start, chunk in chunks:
        chunk_end = chunk_start + len(chunk)
        if chunk_start == start:
            values[0] = float(chunk[0])
        if chunk_end == end:
            values[-1] = float(chunk[-1])
        segment_start = max(start + 1, chunk_start)
        segment_end = min(end - 1, chunk_end)
        while segment_start < segment_end:
            bucket_end = start + 1 + math.floor((bucket + 1) * interior_count / bucket_count)
            stop = min(segment_end, bucket_end)
            segment = chunk[segment_start - chunk_start:stop - chunk_start]
            local_index = int(np.argmax(np.abs(segment)))
            value = float(segment[local_index])
            slot = bucket + 1
            if values[slot] is None or abs(value) > abs(values[slot]):
                indices[slot] = segment_start + local_index
                values[slot] = value
            segment_start = stop
            if stop == bucket_end:
                bucket += 1

    return indices, values
