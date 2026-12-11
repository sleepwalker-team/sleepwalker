
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from sleepwalker.datasets.Basedataset import (
    BaseDataset,
    ChannelConfig,
    EDFFile,
)
from sleepwalker.datasets.NumpyDataset import NumpyDataset
from sleepwalker.datasets.utils import (
    export_batch_collate,
    export_dataloader_to_numpy_dir,
)
from sleepwalker.trainer.MulticlassTrainer import MulticlassTrainer
from sleepwalker.training.execution import RepeatedViewModel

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


def test_multiclass_trainer_uses_configured_class_counts_without_loading_data(monkeypatch):
    trainer = MulticlassTrainer(epochs=1, optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.1), loss_function=torch.nn.functional.cross_entropy, loss_mode='inverse', class_counts={'majority': 9.0, 'minority': 1.0}, device='cpu', output_contract={'type': 'single-head-multiclass', 'classes': ['majority', 'minority'], 'sequence_len': 1, 'step': str(pd.to_timedelta('30s') / 1), 'offset': '0s'})
    dataset = type("Dataset", (), {"get_classes": lambda self: ["majority", "minority"]})()
    loader = type("Loader", (), {"dataset": dataset})()
    monkeypatch.setattr("sleepwalker.trainer.MulticlassTrainer.estimate_class_cnts", lambda current_loader: pytest.fail("configured counts must skip online estimation"))

    trainer.warmup_trainer(loader)

    assert trainer.loss_function.keywords["weight"][1] > trainer.loss_function.keywords["weight"][0]
