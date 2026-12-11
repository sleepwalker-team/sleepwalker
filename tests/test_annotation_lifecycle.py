"""Dataset-wide preparation order, declared vocabularies and inference isolation."""


import pandas as pd
import torch
from torch.utils.data import DataLoader

from sleepwalker.config import build_callback
from sleepwalker.datasets.Basedataset import BaseDataset
from sleepwalker.datasets.utils import estimate_class_cnts

ORIGIN = pd.Timestamp("2024-01-01")


def annotations(rows):
    return pd.DataFrame({
        "Label": pd.Series([label for label, _, _ in rows], dtype="object"),
        "Starttime": pd.to_datetime([ORIGIN + pd.Timedelta(seconds=start) for _, start, _ in rows]),
        "Endtime": pd.to_datetime([ORIGIN + pd.Timedelta(seconds=end) for _, _, end in rows]),
    })


class AnnotationDataset(BaseDataset):
    def __init__(self, primary=None, alternate=None, supported=None, **kwargs):
        self.primary = annotations([("n2", 0, 60)]) if primary is None else primary
        self.alternate = alternate
        self.supported = ["n2", "arousal", "desaturation"] if supported is None else supported
        self.reads = []
        super().__init__(channels=[], sample_frequency=1, **kwargs)

    def supported_events(self):
        return list(self.supported)

    def get_event_df(self, path, start):
        self.reads.append("primary")
        return self.primary

    def has_extra_target(self):
        return True

    def get_extra_event_df(self, path, start):
        self.reads.append("alternate")
        return self.alternate


def prepare(dataset):
    return dataset.prepare_recording_labels("recording.edf", ORIGIN, ORIGIN + pd.Timedelta("100s"))


def test_target_counts_use_explicit_outputs_and_masks_without_an_annotation_vocabulary():
    loader = DataLoader([
        {"target": torch.tensor([[1., 0.], [0., 1.]]), "target_mask": torch.tensor([True, False])},
        {"target": torch.tensor([[0., 1.], [0., 1.]]), "target_mask": torch.tensor([True, True])},
    ], batch_size=2)
    assert estimate_class_cnts(loader, classes=["regular", "event"]) == {"regular": 1., "event": 2.}


def test_yaml_annotation_steps_run_in_order_and_stop_at_rejection():
    callback = build_callback([
        {"name": "sleepwalker.training.callbacks.map_events", "mapping": {"n2": "sleep", "arousal": "arousal"}},
        {"name": "sleepwalker.training.callbacks.filter_and_trim_events", "keep_events": ["sleep"]},
    ])
    primary = annotations([("arousal", 0, 5), ("n2", 10, 60)])
    result = prepare(AnnotationDataset(primary=primary, annotation_labels=["sleep", "arousal"], prepare_annotations=callback))
    assert result["label_df"].Label.tolist() == ["sleep"]
    no_sleep = annotations([("arousal", 0, 5)])
    assert prepare(AnnotationDataset(primary=no_sleep, annotation_labels=["sleep", "arousal"], prepare_annotations=callback)) is None
