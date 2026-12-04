import pandas as pd
import pytest

from sleepwalker.datasets.SleepEDFx import SleepEDFx, in_bed_window


ORIGIN = pd.Timestamp("2024-01-01 16:00")
MARGIN = pd.Timedelta("30min")


def night(*blocks):
    rows, time = [], ORIGIN
    for label, duration in blocks:
        end = time + pd.Timedelta(duration)
        rows.append({"Label": label, "SourceLabel": label, "Starttime": time, "Endtime": end})
        time = end
    return pd.DataFrame(rows)


@pytest.mark.parametrize(("tail", "end"), [
    pytest.param([("wake", "4h"), ("n1", "30min"), ("wake", "3h")], "2024-01-02 06:45", id="long wake before a nap ends the night"),
    pytest.param([("wake", "1h"), ("n2", "2h"), ("wake", "5h")], "2024-01-02 09:45", id="short wake stays in the night"),
    pytest.param([("movement", "30s"), ("wake", "10min"), ("unscored", "7min"), ("wake", "6h")], "2024-01-02 06:45", id="unscored and movement count as wake"),
])
def test_window_ends_after_the_final_awakening(tail, end):
    events = night(("wake", "6h30min"), ("n2", "7h30min"), *tail)
    assert in_bed_window(events, ORIGIN, pd.Timedelta("22:15:00"), MARGIN)[1] == pd.Timestamp(end)


def test_lights_off_after_midnight_starts_the_window_before_midnight():
    events = night(("wake", "8h30min"), ("n2", "5h30min"), ("wake", "8h"))
    assert in_bed_window(events, ORIGIN, pd.Timedelta("00:15:00"), MARGIN)[0] == pd.Timestamp("2024-01-01 23:45")


def test_get_event_df_clips_the_hypnogram_to_the_window(tmp_path, monkeypatch):
    folder = tmp_path / "SC"
    folder.mkdir()
    (folder / "SC4001EC-Hypnogram.edf").touch()
    (tmp_path / "SC-subjects.xls").touch()

    class AnnotationReader:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def readAnnotations(self):
            return [0, 23400, 50400], [23400, 27000, 28800], ["Sleep stage W", "Sleep stage 2", "Sleep stage W"]

    monkeypatch.setattr("sleepwalker.datasets.SleepEDFx.pyedflib.EdfReader", lambda path: AnnotationReader())
    monkeypatch.setattr("sleepwalker.datasets.SleepEDFx.read_lights_off_times", lambda path: {(0, 1): pd.Timedelta("22:15:00")})
    reader = SleepEDFx(channels=[], sample_frequency=1, annotation_labels=["wake", "n2"], in_bed_margin="30min")
    events = reader.get_event_df(str(folder / "SC4001E0-PSG.edf"), ORIGIN)
    assert events.Label.tolist() == ["wake", "n2", "wake"]
    assert events.Starttime.tolist() == [pd.Timestamp("2024-01-01 21:45"), pd.Timestamp("2024-01-01 22:30"), pd.Timestamp("2024-01-02 06:00")]
    assert events.Endtime.tolist() == [pd.Timestamp("2024-01-01 22:30"), pd.Timestamp("2024-01-02 06:00"), pd.Timestamp("2024-01-02 06:45")]
