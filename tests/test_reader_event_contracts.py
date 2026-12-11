"""Source decoding, optional measurements and reader-independent preparation."""

from functools import partial

import pandas as pd

from sleepwalker.datasets.events import validate_event_table
from sleepwalker.datasets.HSP import HSP
from sleepwalker.datasets.ISRUC import ISRUC
from sleepwalker.datasets.SleepEDFx import SleepEDFx
from sleepwalker.training.callbacks import map_events

ORIGIN = pd.Timestamp("2024-01-01")


def test_hsp_optional_drop_extraction_preserves_unmeasured_events(tmp_path):
    edf_path = tmp_path / "patient_task-psg_eeg.edf"
    pd.DataFrame({"event": ["Stage - N2", "Desaturation - min 91 % - drop 4.2 %", "Desaturation - min 91 %", "Respiratory Event - Hypopnea - desat 85 %"],
                  "time": ["00:00:00", "00:00:10", "00:00:20", "00:00:30"], "duration": [60, 10, 10, 10]}).to_csv(tmp_path / "patient_task-psg_annotations.csv", index=False)
    reader = HSP(channels=[], sample_frequency=1, annotation_labels=["sleep", "event"], prepare_annotations=partial(map_events, mapping={"n2": "sleep", "desaturation": "event", "hypopnea": "event"}))
    events = reader.get_event_df(str(edf_path), ORIGIN)
    validate_event_table(events, allowed_labels=reader.supported_events())
    assert events.Label.tolist() == ["n2", "desaturation", "desaturation", "hypopnea"]
    assert events.desaturation_drop_pp.iloc[1] == 4.2
    assert events.desaturation_drop_pp.iloc[[0, 2, 3]].isna().all()
    result = reader.prepare_recording_labels(str(edf_path), ORIGIN, ORIGIN + pd.Timedelta("60s"))
    assert result["label_df"].Label.tolist() == ["sleep", "event", "event", "event"]


def test_sleep_edfx_preserves_source_onsets_including_annotation_gaps(tmp_path, monkeypatch):
    (tmp_path / "SC4001EC-Hypnogram.edf").touch()

    class AnnotationReader:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def readAnnotations(self):
            return [0, 60], [30, 30], ["Sleep stage 1", "Sleep stage 4"]

    monkeypatch.setattr("sleepwalker.datasets.SleepEDFx.pyedflib.EdfReader", lambda path: AnnotationReader())
    reader = SleepEDFx(channels=[], sample_frequency=1, annotation_labels=["n1", "n3"])
    events = reader.get_event_df(str(tmp_path / "SC4001E0-PSG.edf"), ORIGIN)
    assert events.Label.tolist() == ["n1", "n3"]
    assert events.Starttime.tolist() == [ORIGIN, ORIGIN + pd.Timedelta("60s")]
    assert events.Endtime.tolist() == [ORIGIN + pd.Timedelta("30s"), ORIGIN + pd.Timedelta("90s")]
    assert events.SourceLabel.tolist() == ["Sleep stage 1", "Sleep stage 4"]


def test_isruc_defaults_to_independent_annotators_and_preserves_missing_alternate(monkeypatch):
    def load_annotations(path, annotator, start):
        if annotator == "2":
            raise FileNotFoundError("alternate not available")
        return pd.DataFrame({"Label": ["N2"], "Starttime": [start], "Endtime": [start + pd.Timedelta("30s")]})

    monkeypatch.setattr("sleepwalker.datasets.ISRUC.load_dataframe", load_annotations)
    reader = ISRUC(channels=[], sample_frequency=1, annotation_labels=["n2"])
    assert reader.has_extra_target()
    assert reader.get_event_df("recording.edf", ORIGIN).Label.tolist() == ["n2"]
    assert reader.get_extra_event_df("recording.edf", ORIGIN) is None
