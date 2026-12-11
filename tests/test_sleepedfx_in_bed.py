import pandas as pd
import pytest

from sleepwalker.datasets.SleepEDFx import in_bed_window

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
