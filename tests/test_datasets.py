from pathlib import Path
import random
import pytest
from unittest.mock import Mock

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from sleepwalker.datasets.normalizer import ConvertUnit
from sleepwalker.datasets.normalizer import RecordingZScore
from sleepwalker.datasets.Basedataset import ChannelConfig, BaseDataset, EDFFile, EventIndex, batch_collate
from sleepwalker.datasets.MultiDataset import MultiDataset
from sleepwalker.datasets.SyntheticDataset import SyntheticDataset
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset

from sleepwalker.datasets.NumpyDataset import NumpyDataset
from sleepwalker.datasets.utils import export_batch_collate, export_dataloader_to_numpy_dir
from sleepwalker.trainer.MulticlassTrainer import MulticlassTrainer
from sleepwalker.trainer.utils.targets import prepare_target
from sleepwalker.training.execution import RepeatedViewModel
from sleepwalker.training.loader import build_loader

from sleepwalker.training.callbacks import map_events
from functools import partial

# TODO: READ NUM_PATIENTS FROM ENVIRONMENT VARIABLE


class DummyDataset(BaseDataset):
    def __init__(self, **kwargs):
        if "annotation_labels" not in kwargs and not any(kwargs.get(name) is not None for name in ("prepare_target", "prepare_annotations")):
            kwargs.setdefault("load_annotations", False)
        super().__init__(**kwargs)

    def supported_events(self):
        return ["wake", "n1", "n2", "n3", "rem"]

    def initialize(self, patients, num_workers=4):
        self.edf_files = []
        self.lower_bounds = []
        self.upper_bounds = []
        self.initialized = True

    def get_event_df(self, edf_path: str, start_datetime: pd.Timestamp) -> pd.DataFrame:
        raise NotImplementedError


class OffsetNormalizer:
    def __init__(self, offset):
        self.offset = float(offset)

    def __call__(self, data, *, unit, is_recording):
        return data + self.offset, unit


class CenterNormalizer:
    def __call__(self, data, *, unit, is_recording):
        return data - data.mean(), unit


def collate_patient_names(samples):
    return [sample["patient"] for sample in samples]


def create_dummy_file() -> EDFFile:
    start = pd.Timestamp("2024-01-01T00:00:00")
    events = pd.DataFrame(
        {
            "Starttime": [start],
            "Endtime": [start + pd.Timedelta(seconds=30)],
            "Label": ["wake"],
        }
    )
    return EDFFile(
        preprocessors={("EEG", "EEG"): []},
        channels=["EEG"],
        path="dummy.edf",
        start_date=start,
        labels=EventIndex(events),
        length=1,
    )


def test_get_item_rejects_before_loading_signal():
    task_config = {'task': {'classes': ['n1', 'wake'], 'default': None, 'percentage': 0.5, 'step': pd.Timedelta(seconds=30), 'sequence_len': 1, 'offset': '0s'}}
    dataset = DummyDataset(
        channels=[ChannelConfig("EEG", ["EEG"])],
        sample_frequency=1,
        offset_right="30s",
        annotation_labels=['wake'], prepare_annotations=partial(map_events, mapping={'wake': 'wake'}, remove_unmapped=True),
        prepare_target=partial(prepare_target, output_contract={"type": "multitask", "tasks": task_config}, class_cnts={"task": {"n1": 1.0, "wake": 100.0}}),
    )
    file = create_dummy_file()
    file.get_native = Mock(side_effect=AssertionError("signal should not be loaded"))
    original_random = random.random
    random.random = lambda: 0.5
    try:
        item = dataset.get_item(file, file.start_date)
    finally:
        random.random = original_random

    assert item is None
    file.get_native.assert_not_called()


def test_get_item_timestamp_is_input_window_start():
    dataset = DummyDataset(
        channels=[ChannelConfig("EEG", ["EEG"])],
        sample_frequency=1,
        offset_right="60s",
        annotation_labels=['wake'], prepare_annotations=partial(map_events, mapping={'wake': 'wake'}, remove_unmapped=True),
    )
    file = create_dummy_file()
    signal = pd.DataFrame(
        {"EEG": np.arange(60, dtype=np.float32)},
        index=pd.date_range(file.start_date, periods=60, freq="1s"),
    )
    file.get_native = Mock(return_value={1.0: signal})
    file.get_y = Mock(return_value=pd.DataFrame({"wake": np.ones(60)}, index=signal.index))

    item = dataset.get_item(file, file.start_date)

    assert item["time"] == file.start_date
    file.get_y.assert_called_once_with(file.start_date, file.start_date + pd.Timedelta("60s"), 1, ["wake"])


def test_grouped_channel_selection_returns_one_channel_per_group():
    dataset = DummyDataset(
        channels=[
            ChannelConfig("eeg", ["C3-A2", "C4-A1"]),
        ],
        sample_frequency=1,
        offset_right="30s",
        annotation_labels=["wake", "n1", "n2", "n3", "rem", "unscored", "other"],

    )
    signal = pd.DataFrame(
        {
            "C3-A2": np.arange(30, dtype=np.float32),
            "C4-A1": np.arange(30, dtype=np.float32) + 100,
        },
        index=pd.date_range("2024-01-01", periods=30, freq="1s"),
    )

    file = EDFFile(channels=list(signal.columns), path="patient.edf", start_date=signal.index[0], length=1)
    file.preprocessors = {(cfg.logical_name, name): cfg.preprocessors_for(name) for cfg in dataset.channels for name in cfg.physical_names}
    file.get_native = lambda *args, **kwargs: {1.0: signal.copy()}
    selected_channels = dataset.select_channels(file.channels)
    processed, quality = dataset.transform_window(file, signal.index[0], selected_channels)
    built = dataset.prepare_sample_callback(data=processed, quality_data=quality, patient="p", time=signal.index[0])
    selected = pd.DataFrame(built["data"].numpy(), index=signal.index, columns=["eeg"])

    assert list(selected.columns) == ["eeg"]
    assert selected.shape[1] == 1


def test_get_item_reads_only_selected_physical_aliases_and_quality_channels():
    dataset = DummyDataset(
        channels=[
            ChannelConfig("sleep_eeg", ["C3-M2", "C4-M1"], quality_name={"C3-M2": "C3 quality"}),
            ChannelConfig("arousal_eeg", ["C3-M2", "C4-M1"]),
            ChannelConfig("eog", ["E1-M2", "E2-M1"]),
        ],
        sample_frequency=1,
        offset_right="3s",
        load_annotations=False,
        group_sampling_strategy="first",
    )
    start = pd.Timestamp("2024-01-01")
    signal = pd.DataFrame(
        {
            "C3-M2": [1.0, 2.0, 3.0],
            "C4-M1": [4.0, 5.0, 6.0],
            "C3 quality": [0.0, 0.0, 0.0],
            "E1-M2": [7.0, 8.0, 9.0],
            "E2-M1": [10.0, 11.0, 12.0],
        },
        index=pd.date_range(start, periods=3, freq="1s"),
    )
    file = EDFFile(channels=list(signal.columns), path="patient.edf", start_date=start, length=1)
    reads = []

    def get_native(start_date, end_date, channels=None, read_mode="physical"):
        reads.append(list(channels))
        return {1.0: signal.loc[:, channels].copy()}

    file.preprocessors = {(cfg.logical_name, name): cfg.preprocessors_for(name) for cfg in dataset.channels for name in cfg.physical_names}
    file.get_native = get_native
    item = dataset.get_item(file, start)

    assert len(reads) == 1 and set(reads[0]) == {"C3-M2", "E1-M2", "C3 quality"}
    assert item["data"].tolist() == [[1.0, 1.0, 7.0], [2.0, 2.0, 8.0], [3.0, 3.0, 9.0]]


@pytest.mark.parametrize("resample_type", ["nearest", "polyphase"])
def test_get_items_matches_separate_reads(resample_type):
    dataset = UnlabelledDataset(channels=[ChannelConfig("eeg", ["EEG"], preprocessors=[CenterNormalizer()])], sample_frequency=10, resample_type=resample_type, offset_right="4s", stride="1s")
    start = pd.Timestamp("2024-01-01")
    signal = pd.DataFrame({"EEG": np.sin(np.arange(200, dtype=np.float32) / 7)}, index=pd.date_range(start, periods=200, freq="50ms"))
    file = EDFFile(channels=["EEG"], path="patient.edf", start_date=start, length=1, preprocessors={("eeg", "EEG"): [CenterNormalizer()]})
    reads = []

    def get_native(start_date, end_date, channels=None, read_mode="physical"):
        reads.append((start_date, end_date))
        return {20.0: signal.loc[(signal.index >= start_date) & (signal.index < end_date), channels].copy()}

    file.preprocessors = {(cfg.logical_name, name): cfg.preprocessors_for(name) for cfg in dataset.channels for name in cfg.physical_names}
    file.get_native = get_native
    starts = [start, start + pd.Timedelta("2s"), start + pd.Timedelta("4s")]
    separate = [dataset.get_item(file, value)["data"] for value in starts]
    reads.clear()
    fused = dataset.get_items(file, starts)

    assert len(reads) == 3
    assert all(torch.equal(expected, actual["data"]) for expected, actual in zip(separate, fused))


def test_shared_sources_can_use_independent_units_and_recording_scalers():
    channels = [ChannelConfig('a', ['signal'], preprocessors=[ConvertUnit('uV'), RecordingZScore()]), ChannelConfig('b', ['signal'], preprocessors=[ConvertUnit('mV'), RecordingZScore()])]
    dataset = DummyDataset(channels=channels, sample_frequency=1, offset_right="3s", load_annotations=False)
    signal = pd.DataFrame({"signal": [0., 1., 2., 3.]}, index=pd.date_range("2024-01-01", periods=4, freq="1s"))
    file = EDFFile(channels=["signal"], path="patient.edf", start_date=signal.index[0], end_date=signal.index[-1], units={"signal": "uV"}, preprocessors={(cfg.logical_name, "signal"): cfg.preprocessors_for("signal") for cfg in channels})
    file.get_native = lambda *args, **kwargs: {1.0: signal.copy()}
    dataset.fit_recording_preprocessors(file)
    first, second = (file.preprocessors[(name, "signal")][-1] for name in ("a", "b"))
    assert first is not second and np.isclose(first.std, second.std * 1000)
    item = dataset.get_item(file, file.start_date)
    np.testing.assert_allclose(item["data"][:, 0], item["data"][:, 1])


def test_target_callback_can_discard_an_unusable_extra_target():
    dataset = DummyDataset(
        channels=[ChannelConfig("signal", ["signal"])],
        sample_frequency=1,
        offset_right="1s",
        annotation_labels=["wake"],
        prepare_target=lambda **kwargs: {"target": torch.tensor([1.0])},
    )
    raw_target = pd.DataFrame({"wake": [1.0]}, index=pd.date_range("2024-01-01", periods=1, freq="1s"))
    file = Mock(
        path="patient.edf",
        start_date=pd.Timestamp("2024-01-01"),
        end_date=pd.Timestamp("2024-01-01 00:00:01"),
        labels=True,
        labels_extra=True,
        get_y=Mock(return_value=raw_target),
        get_y_extra=Mock(return_value=raw_target),
    )

    item = dataset.get_target_item(file, pd.Timestamp("2024-01-01"))

    assert torch.equal(item["target"], torch.tensor([1.0]))
    assert "target_extra" not in item


def test_batch_collate_filters_rejected_samples_and_returns_none_for_empty_batch():
    sample = {"data": torch.ones(2, 1), "patient": "patient", "time": pd.Timestamp("2024-01-01")}

    batch = batch_collate([None, sample])

    assert batch["data"].shape == (1, 2, 1)
    assert batch["patient"] == ["patient"]
    assert batch_collate([None, None]) is None


def test_recording_fitting_uses_source_processors_and_final_mapping_runs_only_on_windows():
    start = pd.Timestamp("2024-01-01")
    signal = pd.DataFrame({"A": [0., 2., 4., 6.], "B": [1., 3., 5., 7.]}, index=pd.date_range(start, periods=4, freq="1s"))
    calls = []

    def reference(channels):
        calls.append(list(channels))
        a, unit_a = channels["A"]
        b, unit_b = channels["B"]
        assert unit_a == unit_b == "dimensionless"
        return {"referenced": (a - b, unit_a)}

    dataset = DummyDataset(channels=[ChannelConfig('A', ['A'], preprocessors=[ConvertUnit('uV'), OffsetNormalizer(10), RecordingZScore()]), ChannelConfig('B', ['B'], preprocessors=[ConvertUnit('uV'), RecordingZScore()])], sample_frequency=1, offset_right="2s", prepare_channels=reference, input_channels=["referenced"])
    file = EDFFile(channels=["A", "B"], path="recording.edf", start_date=start, end_date=start + pd.Timedelta("4s"), units={"A": "uV", "B": "uV"}, preprocessors={(cfg.logical_name, name): cfg.preprocessors_for(name) for cfg in dataset.channels for name in cfg.physical_names})
    file.get_native = lambda begin, finish, channels=None, **kwargs: {1.0: signal.loc[(signal.index >= begin) & (signal.index < finish), channels].copy()}
    dataset.fit_recording_preprocessors(file)
    assert calls == []
    assert file.preprocessors[("A", "A")][-1].mean == 13.
    assert file.preprocessors[("B", "B")][-1].mean == 4.
    np.testing.assert_allclose(dataset.get_item(file, start)["data"], 0, atol=1e-6)
    assert calls == [["A", "B"]]
    assert dataset.get_input_channels() == ["referenced"]


def test_prepare_annotations_callback_is_label_only():
    calls = []

    def prepare_annotations(label_df, label_extra_df, patient):
        calls.append((label_df, label_extra_df, patient))
        return label_df, label_extra_df

    dataset = SyntheticDataset(
        channels=[ChannelConfig("EEG", ["EEG"])],
        sample_frequency=100,
        annotation_labels=["wake", "n1", "n2", "n3", "rem", "unscored", "other"],

        prepare_annotations=prepare_annotations,
    )
    edf_path = Path(__file__).parent / "data" / "signals_01.edf"

    dataset.initialize([edf_path], num_workers=0, strict=True)

    assert len(calls) == 1
    assert calls[0][0] is not None
    assert calls[0][1] is None
    assert calls[0][2] == edf_path


def test_basedataset_retries_patient_before_switching_global(monkeypatch):
    class RetryDataset(DummyDataset):
        def __init__(self):
            super().__init__(
                channels=[ChannelConfig("EEG", ["EEG"])],
                sample_frequency=1,
                offset_right="30s",
                annotation_labels=["wake", "n1", "n2", "n3", "rem", "unscored", "other"],

                online_max_tries=2,
            )
            self.calls = []

        def get_item(self, file, start_date):
            self.calls.append(file.path)
            if file.path == "p1.edf":
                return None
            return {"data": torch.zeros(30, 1), "target": torch.tensor([1.0]), "patient": file.path, "time": start_date}

    dataset = RetryDataset()
    dataset.edf_files = [
        EDFFile(channels=["EEG"], path="p1.edf", start_date=pd.Timestamp("2024-01-01"), length=1),
        EDFFile(channels=["EEG"], path="p2.edf", start_date=pd.Timestamp("2024-01-01"), length=1),
    ]
    dataset.lower_bounds = [0, 1]
    dataset.upper_bounds = [1, 2]
    dataset.initialized = True

    warnings = []
    monkeypatch.setattr(np.random, "randint", lambda lower, upper: 0)
    monkeypatch.setattr(np.random, "choice", lambda values: 1)
    monkeypatch.setattr("sleepwalker.datasets.Basedataset.logger.warning", warnings.append)

    item = dataset[0]

    assert item["patient"] == "p2.edf"
    assert dataset.calls == ["p1.edf", "p1.edf", "p2.edf"]
    assert warnings == []


def test_basedataset_propagates_item_exceptions():
    class FailingDataset(DummyDataset):
        def __init__(self):
            super().__init__(
                channels=[ChannelConfig("EEG", ["EEG"])],
                sample_frequency=1,
                offset_right="30s",
                annotation_labels=["wake", "n1", "n2", "n3", "rem", "unscored", "other"],

                online_max_tries=1,
            )

        def get_item(self, file, start_date):
            raise RuntimeError(f"Cannot load {file.path}")

    dataset = FailingDataset()
    dataset.edf_files = [
        EDFFile(channels=["EEG"], path="p1.edf", start_date=pd.Timestamp("2024-01-01"), length=1),
        EDFFile(channels=["EEG"], path="p2.edf", start_date=pd.Timestamp("2024-01-01"), length=1),
    ]
    dataset.lower_bounds = [0, 1]
    dataset.upper_bounds = [1, 2]
    dataset.initialized = True

    with pytest.raises(RuntimeError, match="Cannot load p1.edf"):
        dataset[0]


def test_basedataset_returns_none_without_resampling():
    class RejectingDataset(DummyDataset):
        def get_item(self, file, start_date):
            return None

    dataset = RejectingDataset(channels=[ChannelConfig("EEG", ["EEG"])], sample_frequency=1, annotation_labels=["wake", "n1", "n2", "n3", "rem", "unscored", "other"],  rejection_strategy="none")
    dataset.edf_files = [EDFFile(channels=["EEG"], path="p1.edf", start_date=pd.Timestamp("2024-01-01"), length=1)]
    dataset.lower_bounds = [0]
    dataset.upper_bounds = [1]
    dataset.initialized = True

    assert dataset[0] is None


def test_basedataset_repeats_views_atomically_before_fallback(monkeypatch):
    class RepeatedDataset(DummyDataset):
        def __init__(self):
            super().__init__(channels=[ChannelConfig("EEG", ["EEG"])], sample_frequency=1, annotation_labels=["wake", "n1", "n2", "n3", "rem", "unscored", "other"],  online_max_tries=1, n_views=2)
            self.calls = []

        def get_item(self, file, start_date):
            self.calls.append(file.path)
            if file.path == "p1.edf" and self.calls.count(file.path) == 2:
                return None
            return {"data": torch.full((2, 1), float(len(self.calls))), "target": torch.tensor([1.0]), "patient": file.path, "time": start_date}

    dataset = RepeatedDataset()
    dataset.edf_files = [
        EDFFile(channels=["EEG"], path="p1.edf", start_date=pd.Timestamp("2024-01-01"), length=1),
        EDFFile(channels=["EEG"], path="p2.edf", start_date=pd.Timestamp("2024-01-01"), length=1),
    ]
    dataset.lower_bounds = [0, 1]
    dataset.upper_bounds = [1, 2]
    dataset.initialized = True
    monkeypatch.setattr(np.random, "choice", lambda values: 1)

    item = dataset[0]

    assert dataset.calls == ["p1.edf", "p1.edf", "p2.edf", "p2.edf"]
    assert item["patient"] == "p2.edf"
    assert item["data"].shape == (2, 2, 1)


def test_loader_filters_rejections_with_multiple_workers():
    class RejectingDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 6

        def __getitem__(self, index):
            if index % 2 == 0:
                return None
            return {"patient": str(index)}

    loader = build_loader(RejectingDataset(), batch_size=3, num_workers=2, n_samples=None, collate_fn=collate_patient_names, sampling="sequential", seed=17)
    batches = [batch for batch in loader if batch is not None]

    assert [patient for batch in batches for patient in batch] == ["1", "3", "5"]


def test_loader_drop_last_discards_batches_with_rejected_samples():
    class RejectingDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 6

        def __getitem__(self, index):
            if index == 4:
                return None
            return {"patient": str(index)}

    loader = build_loader(RejectingDataset(), batch_size=3, num_workers=0, n_samples=None, collate_fn=collate_patient_names, sampling="sequential", seed=17, drop_last=True)

    assert [batch for batch in loader if batch is not None] == [["0", "1", "2"]]


def test_multidataset_propagates_rejected_samples():
    class RejectingDataset(DummyDataset):
        def get_item(self, file, start_date):
            return None

    dataset = RejectingDataset(channels=[ChannelConfig("EEG", ["EEG"])], sample_frequency=1, annotation_labels=["wake", "n1", "n2", "n3", "rem", "unscored", "other"],  rejection_strategy="none")
    dataset.edf_files = [EDFFile(channels=["EEG"], path="p1.edf", start_date=pd.Timestamp("2024-01-01"), length=1)]
    dataset.lower_bounds = [0]
    dataset.upper_bounds = [1]
    dataset.initialized = True

    assert MultiDataset([dataset])[0] is None


def test_grouped_multiclass_trainer_averages_repeats():
    class IdentityModel(torch.nn.Module):
        preprocessors = []

        def forward(self, x):
            return x.unsqueeze(1)

    class Loader(list):
        batch_size = 2
        sampler = [0, 1]
        dataset = type("Dataset", (), {})()

    batch = {
        "data": torch.tensor(
            [[[4.0, 0.0], [-2.0, 0.0]], [[0.0, 4.0], [0.0, -2.0]]]
        ),
        "target": torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]]
        ).unsqueeze(1),
    }
    loader = Loader([batch])
    trainer = MulticlassTrainer(epochs=1, optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.1), loss_function=torch.nn.functional.cross_entropy, device='cpu', output_contract={'type': 'single-head-multiclass', 'classes': ['wake', 'rem'], 'sequence_len': 1, 'step': str(pd.to_timedelta('30s') / 1), 'offset': '0s'})
    trainer.steps = {"train": 0, "val": 0, "test": 0}
    trainer.epoch_step = 0

    loss, cm = trainer.run_epoch(loader, None, RepeatedViewModel(IdentityModel()), prefix="TEST")

    assert loss >= 0
    assert cm.sum() == 2
    assert cm.trace() == 2


def test_multiclass_trainer_rejects_epoch_len_target_step_mismatch():
    class EpochModel(torch.nn.Module):
        epoch_len_s = 1.0

        def forward(self, x):
            return torch.zeros((x.shape[0], 40, 2))

    class Loader(list):
        batch_size = 1
        sampler = torch.utils.data.SequentialSampler([0])
        dataset = type("Dataset", (), {})()

    trainer = MulticlassTrainer(epochs=1, optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.1), loss_function=torch.nn.functional.cross_entropy, device='cpu', output_contract={'type': 'single-head-multiclass', 'classes': ['no_arousal', 'arousal'], 'sequence_len': 40, 'step': str(pd.to_timedelta('60s') / 40), 'offset': '0s'})

    with pytest.raises(ValueError, match="epoch_len"):
        trainer.run_epoch(Loader(), None, EpochModel(), prefix="TEST")


def test_multiclass_trainer_excludes_masked_sequence_steps():
    class IdentityModel(torch.nn.Module):
        def forward(self, x):
            return x

    class Loader(list):
        batch_size = 1
        sampler = torch.utils.data.SequentialSampler([0])
        dataset = type("Dataset", (), {})()

    batch = {
        "data": torch.tensor([[[4.0, 0.0], [4.0, 0.0]]]),
        "target": torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]),
        "target_mask": torch.tensor([[True, False]]),
    }
    trainer = MulticlassTrainer(epochs=1, optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.1), loss_function=torch.nn.functional.cross_entropy, device='cpu', output_contract={'type': 'single-head-multiclass', 'classes': ['event', 'no event'], 'sequence_len': 2, 'step': str(pd.to_timedelta('2s') / 2), 'offset': '0s'})
    trainer.steps = {"train": 0, "val": 0, "test": 0}
    trainer.epoch_step = 0

    loss, cm = trainer.run_epoch(Loader([batch]), None, IdentityModel(), prefix="TEST")

    assert loss >= 0
    assert cm.sum() == 1
    assert cm.trace() == 1


def test_repeat_loader_and_model_wrapper_feed_regular_trainer():
    class IdentityModel(torch.nn.Module):
        preprocessors = []

        def forward(self, x):
            return x.unsqueeze(1)

    class FixedDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.n_views = 1

        def set_n_views(self, n_views):
            self.n_views = n_views

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            data = torch.tensor([4.0, 0.0]) if idx == 0 else torch.tensor([0.0, 4.0])
            if self.n_views > 1:
                data = data.unsqueeze(0).expand(self.n_views, -1).clone()
            target = torch.tensor([[1.0, 0.0]]) if idx == 0 else torch.tensor([[0.0, 1.0]])
            return {"data": data, "target": target, "patient": str(idx), "time": pd.Timestamp("2024-01-01")}

    loader = build_loader(
        FixedDataset(),
        batch_size=2,
        num_workers=0,
        n_samples=None,
        seed=17,
        sampling="sequential",
        collate_fn=lambda x: batch_collate(x, ignore_list=["time", "patient"]),
        n_views=2,
    )
    trainer = MulticlassTrainer(epochs=1, optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.1), loss_function=torch.nn.functional.cross_entropy, device='cpu', output_contract={'type': 'single-head-multiclass', 'classes': ['wake', 'rem'], 'sequence_len': 1, 'step': str(pd.to_timedelta('30s') / 1), 'offset': '0s'})
    trainer.steps = {"train": 0, "val": 0, "test": 0}
    trainer.epoch_step = 0

    loss, cm = trainer.test(RepeatedViewModel(IdentityModel()), loader)

    assert loss >= 0
    assert cm.sum() == 2
    assert cm.trace() == 2


def test_multiclass_trainer_balance_gamma_changes_acceptance_strength(monkeypatch):
    trainer_default = MulticlassTrainer(epochs=1, optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.1), loss_function=torch.nn.functional.cross_entropy, device='cpu', balance_batches=True, balance_gamma=1.0, output_contract={'type': 'single-head-multiclass', 'classes': ['majority', 'minority'], 'sequence_len': 1, 'step': str(pd.to_timedelta('30s') / 1), 'offset': '0s'})
    trainer_stronger = MulticlassTrainer(epochs=1, optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.1), loss_function=torch.nn.functional.cross_entropy, device='cpu', balance_batches=True, balance_gamma=2.0, output_contract={'type': 'single-head-multiclass', 'classes': ['majority', 'minority'], 'sequence_len': 1, 'step': str(pd.to_timedelta('30s') / 1), 'offset': '0s'})

    target = torch.tensor([1.0, 0.0])
    class_cnts = [9.0, 1.0]

    monkeypatch.setattr(random, "random", lambda: 0.05)
    assert trainer_default.keep_balanced_target(target, class_cnts) is True
    assert trainer_stronger.keep_balanced_target(target, class_cnts) is False


    


    # test_abc_dataset()
    # test_apples_dataset() 
    # test_hchs_dataset()
    # test_mnc_dataset()
    # test_mros_dataset()
    # test_nchsdb_dataset() 
    # test_numom2b_dataset() 
    # test_stages_dataset() 
    # test_wsc_dataset() 
    # test_multi_dataset()
    # test_cap_dataset()


class CacheReadyDataset(DummyDataset):
    def __init__(self):
        super().__init__(
            channels=[ChannelConfig("eeg", ["eeg"]), ChannelConfig("emg", ["emg"])],
            sample_frequency=2,
            offset_right="2s",
            load_annotations=False,
        )
        self.classes = ['wake', 'rem']
        self.label_classes = list(self.classes)
        self.initialized = True
        self.all_patients = ['patient-a', 'patient-b']
        self._files = []
        base_time = pd.Timestamp('2024-01-01')
        for idx in range(3):
            base = idx * 10
            signal = pd.DataFrame(
                [
                    [base + 1, base + 2],
                    [base + 3, base + 4],
                    [base + 5, base + 6],
                    [base + 7, base + 8],
                ],
                columns=["eeg", "emg"],
                index=pd.date_range(base_time + pd.Timedelta(seconds=idx) - pd.Timedelta(milliseconds=500), periods=4, freq="500ms"),
            )
            self._files.append(
                EDFFile(
                    channels=["eeg", "emg"],
                    path='patient-a' if idx < 2 else 'patient-b',
                    start_date=base_time + pd.Timedelta(seconds=idx) - pd.Timedelta(milliseconds=500),
                    length=1,
                    X=signal,
                )
            )

    def __len__(self):
        return 3

    def get_classes(self):
        return list(self.classes)

    def has_extra_target(self):
        return True

    def get_n_patients(self):
        return 2

    def get_timeseries_len(self):
        return 4

    def __getitem__(self, idx):
        base = idx * 10
        return {
            'data': torch.tensor([[base + 1, base + 2], [base + 3, base + 4], [base + 5, base + 6], [base + 7, base + 8]], dtype=torch.float32),
            'target': torch.tensor([1.0, 0.0], dtype=torch.float32) if idx % 2 == 0 else torch.tensor([0.0, 1.0], dtype=torch.float32),
            'target_extra': torch.tensor([float(idx), float(idx + 1)], dtype=torch.float32),
            'patient': 'patient-a' if idx < 2 else 'patient-b',
            'time': pd.Timestamp('2024-01-01') + pd.Timedelta(seconds=idx),
            'dataset': idx % 2,
        }


def test_numpy_dataset_export_roundtrip(tmp_path):
    cache_dir = export_dataloader_to_numpy_dir(
        DataLoader(
            CacheReadyDataset(),
            batch_size=128,
            shuffle=False,
            num_workers=0,
            collate_fn=lambda batch: export_batch_collate(batch, extra_keys=["dataset"]),
            drop_last=False,
        ),
        tmp_path / 'cache',
        extra_keys=['dataset'],
    )

    dataset = NumpyDataset(cache_dir)

    assert len(dataset) == 3
    assert dataset.get_classes() == ['wake', 'rem']
    assert dataset.has_extra_target() is True
    assert dataset.get_input_channels() == ['eeg', 'emg']

    item = dataset[1]
    assert torch.equal(item['data'], torch.tensor([[11.0, 12.0], [13.0, 14.0], [15.0, 16.0], [17.0, 18.0]]))
    assert torch.equal(item['target'], torch.tensor([0.0, 1.0]))
    assert torch.equal(item['target_extra'], torch.tensor([1.0, 2.0]))
    assert item['patient'] == 'patient-a'
    assert item['time'] == pd.Timestamp('2024-01-01 00:00:01')
    assert item['dataset'] == 1


def test_numpy_dataset_chunked_roundtrip(tmp_path):
    cache_dir = export_dataloader_to_numpy_dir(
        DataLoader(
            CacheReadyDataset(),
            batch_size=128,
            shuffle=False,
            num_workers=0,
            collate_fn=lambda batch: export_batch_collate(batch, extra_keys=["dataset"]),
            drop_last=False,
        ),
        tmp_path / 'cache_chunked',
        extra_keys=['dataset'],
        n_samples_per_file=2,
    )

    assert (cache_dir / 'data.000000.npy').exists()
    assert (cache_dir / 'data.000001.npy').exists()

    dataset = NumpyDataset(cache_dir, in_memory=False)

    assert len(dataset) == 3
    item = dataset[2]
    assert torch.equal(item['data'], torch.tensor([[21.0, 22.0], [23.0, 24.0], [25.0, 26.0], [27.0, 28.0]]))
    assert torch.equal(item['target'], torch.tensor([1, 0]))
    assert item['patient'] == 'patient-b'
    assert item['dataset'] == 0


def test_multiclass_trainer_uses_configured_class_counts_without_loading_data(monkeypatch):
    trainer = MulticlassTrainer(epochs=1, optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.1), loss_function=torch.nn.functional.cross_entropy, loss_mode='inverse', class_counts={'majority': 9.0, 'minority': 1.0}, device='cpu', output_contract={'type': 'single-head-multiclass', 'classes': ['majority', 'minority'], 'sequence_len': 1, 'step': str(pd.to_timedelta('30s') / 1), 'offset': '0s'})
    dataset = type("Dataset", (), {"get_classes": lambda self: ["majority", "minority"]})()
    loader = type("Loader", (), {"dataset": dataset})()
    monkeypatch.setattr("sleepwalker.trainer.MulticlassTrainer.estimate_class_cnts", lambda current_loader: pytest.fail("configured counts must skip online estimation"))

    trainer.warmup_trainer(loader)

    assert trainer.loss_function.keywords["weight"][1] > trainer.loss_function.keywords["weight"][0]
