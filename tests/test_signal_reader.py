import math
from datetime import datetime

import numpy as np
import pandas as pd
import pyedflib
import pytest
from pyedflib import highlevel

from sleepwalker.server.recording.signals import SignalNotFoundError, SignalSamples, read_signal
from sleepwalker.server.recording.study import read_study


def downsample_extrema(samples: SignalSamples, max_points: int) -> SignalSamples:
    sample_count = len(samples.times)

    if sample_count <= max_points:
        return samples

    if max_points == 2:
        indices = [0, sample_count - 1]
    else:
        interior_count = sample_count - 2
        bucket_count = min(max_points - 2, interior_count)
        indices = [0]

        for bucket in range(bucket_count):
            bucket_start = 1 + math.floor(bucket * interior_count / bucket_count)
            bucket_end = 1 + math.floor((bucket + 1) * interior_count / bucket_count)
            strongest = max(
                range(bucket_start, bucket_end),
                key=lambda index: abs(samples.values[index]),
            )
            indices.append(strongest)

        indices.append(sample_count - 1)

    return SignalSamples(
        times=[samples.times[index] for index in indices],
        values=[samples.values[index] for index in indices],
        sample_count=samples.sample_count if samples.sample_count is not None else sample_count,
    )


def test_downsample_extrema_preserves_boundaries_and_strongest_values() -> None:
    samples = SignalSamples(
        times=[float(index) for index in range(10)],
        values=[0.0, 1.0, -8.0, 2.0, 1.0, 9.0, 2.0, -7.0, 1.0, 0.0],
        sample_count=10,
    )

    reduced = downsample_extrema(samples, max_points=4)

    assert reduced.times[0] == 0.0
    assert reduced.times[-1] == 9.0
    assert len(reduced.times) == 4
    assert -8.0 in reduced.values
    assert 9.0 in reduced.values


@pytest.fixture
def recording(tmp_path):
    """A real 12 s EDF at 10 Hz with two opposite spikes."""
    values = np.sin(np.arange(120))
    values[19] = 99.0
    values[20] = -99.0
    path = tmp_path / "test.edf"
    header = highlevel.make_signal_header("EEG", sample_frequency=10, physical_min=-100, physical_max=100)
    highlevel.write_edf(str(path), [values], [header], highlevel.make_header(startdate=datetime(2025, 1, 1)))
    with pyedflib.EdfReader(str(path)) as reader:
        stored = reader.readSignal(0)  # values as quantized by EDF
    return path, read_study([path]), stored


@pytest.mark.parametrize("max_points", [2, 3, 4, 7, 23, 200])
def test_chunked_reader_matches_extrema_of_whole_range(recording, max_points, monkeypatch):
    path, edf, stored = recording
    monkeypatch.setattr("sleepwalker.server.recording.signals.SIGNAL_CHUNK_SIZE", 7)
    start, end = 0.15, 11.95
    indices = [index for index in range(len(stored)) if start <= index / 10.0 < end]
    baseline = SignalSamples(times=[index / 10.0 for index in indices], values=[float(stored[index]) for index in indices], sample_count=len(indices))
    expected = downsample_extrema(baseline, max_points)
    actual = read_signal(path, edf, "EEG", start, end, max_points=max_points)
    assert actual.times == expected.times
    assert actual.values == pytest.approx(expected.values)
    assert actual.sample_count == len(indices)
    assert len(actual.times) <= max_points


def test_large_signal_is_read_in_bounded_chunks_not_as_one_array(monkeypatch):
    read_sizes = []
    start_time = pd.Timestamp("2025-01-01")

    def fake_read_edf_native(_path, channels, start, end):
        period = pd.to_timedelta(0.1, unit="s")
        first, stop = int((start - start_time) / period), int((end - start_time) / period)
        read_sizes.append(stop - first)
        return {10.0: pd.DataFrame({channels[0]: np.arange(first, stop, dtype=float)})}

    monkeypatch.setattr("sleepwalker.server.recording.signals.read_edf_native", fake_read_edf_native)
    edf = {"start": start_time, "duration_s": 1_000_000.0, "signals": ["EEG"], "fs": {"EEG": 10.0}}
    samples = read_signal("large.edf", edf, "EEG", 0.0, 1_000_000.0, max_points=128)
    assert len(samples.times) == len(samples.values) == 128
    assert samples.sample_count == 10_000_000
    assert sum(read_sizes) == 10_000_000
    assert max(read_sizes) <= 2**20
    assert samples.times[0] == 0.0
    assert samples.times[-1] == 999_999.9
    assert samples.values[-1] == 9_999_999.0


def test_unknown_signal_is_rejected(recording):
    path, edf, _ = recording
    with pytest.raises(SignalNotFoundError):
        read_signal(path, edf, "EOG", 0.0, 10.0)
