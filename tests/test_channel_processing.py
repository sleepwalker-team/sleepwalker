"""EDF decoding, independent fitted state and recording/window processing."""

from datetime import datetime
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyedflib
import pytest

from sleepwalker.core import signal
from sleepwalker.core.signal import (
    read_edf_native,
    resample_native_signals,
)
from sleepwalker.datasets.Apples import (
    correct_apples_eeg,
    correct_apples_saturation,
    correct_apples_waveform,
)
from sleepwalker.datasets.Basedataset import ChannelConfig
from sleepwalker.datasets.normalizer import (
    ConvertUnit,
    RecordingZScore,
    RespirationFilterNormalizer,
)
from sleepwalker.datasets.SHHS import correct_shhs_saturation, correct_shhs_waveform
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset


def write_edf(path, specifications, frequency=20, seconds=20):
    headers, signals = [], []
    for specification in specifications:
        specification = dict(specification)
        samples = specification.pop("samples", None)
        header = {"label": "A", "dimension": "uV", "physical_min": -100, "physical_max": 100, "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": "", "sample_frequency": frequency}
        header.update(specification)
        time = np.arange(header["sample_frequency"] * seconds) / header["sample_frequency"]
        signals.append(np.round(1500 * np.sin(time * 2.1) + 900 * np.cos(time * .7) + 120).astype(np.int32) if samples is None else np.full(len(time), samples, dtype=np.int32))
        headers.append(header)
    with pyedflib.EdfWriter(str(path), len(headers)) as writer:
        writer.setStartdatetime(datetime(2024, 1, 1))
        writer.setSignalHeaders(headers)
        writer.writeSamples(signals, digital=True)
    return path


@pytest.fixture
def recording(tmp_path):
    return write_edf(tmp_path / "recording.edf", [{"label": "A"}, {"label": "B", "dimension": "cmH2O", "physical_min": 10, "physical_max": -10}])


def dataset(channels, **kwargs):
    return UnlabelledDataset(channels=channels, sample_frequency=40, offset_right="5s", stride="1s", **kwargs)


def filtered_z():
    return [RespirationFilterNormalizer(fs=40, normalize=False), RecordingZScore()]


@pytest.mark.parametrize("name", ["A", "B"])
def test_physical_and_digital_scaling_agree_including_negative_gain(recording, name):
    physical = dataset([ChannelConfig('signal', [name], preprocessors=[ConvertUnit('uV' if name == 'A' else 'Pa'), *filtered_z()])])
    digital = dataset([ChannelConfig('signal', [name], read_mode='digital', preprocessors=[ConvertUnit('counts'), *filtered_z()])])
    first, second = (data.prepare_patient(recording, raise_errors=True) for data in (physical, digital))
    start = first.start_date + pd.Timedelta("4s")
    np.testing.assert_allclose(physical.get_item(first, start)["data"], digital.get_item(second, start)["data"], atol=1e-6)


def test_fit_is_independent_per_alias_and_never_runs_in_windows(recording, monkeypatch):
    prototype = RecordingZScore()
    data = dataset([ChannelConfig('group', ['A', 'B'], preprocessors={'A': [ConvertUnit('uV'), prototype], 'B': [ConvertUnit('Pa'), prototype]})])
    file = data.prepare_patient(recording, raise_errors=True)
    a, b = (file.preprocessors[("group", name)][-1] for name in ("A", "B"))
    assert prototype.mean is None and a is not b and a.mean != b.mean
    original = (a.mean, a.std, b.mean, b.std)
    for step in (a, b):
        monkeypatch.setattr(step, "fit", Mock(side_effect=AssertionError("window refitted")))
    for offset in (0, 2, 5):
        data.get_item(file, file.start_date + pd.Timedelta(seconds=offset))
    assert original == (a.mean, a.std, b.mean, b.std)


@pytest.mark.parametrize(("processor", "expected"), [(correct_shhs_waveform, "relative"), (correct_shhs_saturation, "%"), (correct_apples_eeg, "uV"), (correct_apples_waveform, "relative"), (correct_apples_saturation, "%")])
def test_unit_corrections_only_supply_missing_labels(processor, expected):
    values = np.array([[93.5], [95.2]])
    for unit in (None, "counts", "uV", "%"):
        actual, output_unit = processor(values, unit=unit, is_recording=False)
        assert actual is values
        assert output_unit == (expected if unit is None else unit)


@pytest.mark.parametrize("mode", ["physical", "digital"])
def test_native_reader_never_falls_back_to_physical_volts(monkeypatch, mode):
    monkeypatch.setattr(signal.pyedflib, "EdfReader", Mock(side_effect=RuntimeError("bad EDF")))
    fallback = Mock(side_effect=AssertionError("MNE substituted volts"))
    monkeypatch.setattr(signal.mne.io, "read_raw_edf", fallback)
    with pytest.raises(ValueError, match="Controlled EDF decoding"):
        read_edf_native("bad.edf", ["A"], None, None, read_mode=mode)
    fallback.assert_not_called()


def test_fallback_alignment_preserves_bad_values_inside_the_window():
    start = pd.Timestamp("2024-01-01")
    frame = pd.DataFrame({"A": [1., np.nan, 3.]}, index=pd.date_range(start, periods=3, freq="1s"))
    index = pd.date_range(start, periods=5, freq="1s")
    aligned = resample_native_signals({1.0: frame}, ["A"], start, start + pd.Timedelta("5s"), frequency=1, index=index)
    np.testing.assert_allclose(aligned.A, [1., np.nan, 3., 3., 3.])
