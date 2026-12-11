"""Read a few batches from each dataset. Skipped unless its path is in the environment or .env.

Run these after changing a dataset reader; CI has no access to the recordings.
"""

from functools import partial
import os
from pathlib import Path

from dotenv import load_dotenv
import pytest
from torch.utils.data import DataLoader, Subset

from sleepwalker.datasets.ABC import ABC
from sleepwalker.datasets.Apples import Apples
from sleepwalker.datasets.Basedataset import ChannelConfig, batch_collate
from sleepwalker.datasets.CAP import CAP
from sleepwalker.datasets.HCHS import HCHS
from sleepwalker.datasets.ISRUC import ISRUC
from sleepwalker.datasets.MNC import MNC
from sleepwalker.datasets.MROS import MROS
from sleepwalker.datasets.NCHSDB import NCHSDB
from sleepwalker.datasets.Numom2b import Numom2b
from sleepwalker.datasets.Ruhrlandklinik import Ruhrlandklinik
from sleepwalker.datasets.SHHS import SHHS
from sleepwalker.datasets.SVUH_UCD import SVUH_UCD
from sleepwalker.datasets.SleepEDFx import SleepEDFx
from sleepwalker.datasets.Stages import Stages
from sleepwalker.datasets.SyntheticDataset import SyntheticDataset
from sleepwalker.datasets.WSC import WSC
from sleepwalker.datasets.utils import get_edf_files_in_repo
from sleepwalker.trainer.utils.targets import prepare_target
from sleepwalker.training.callbacks import map_events

load_dotenv()
STAGES = ["wake", "n1", "n2", "n3", "rem"]


@pytest.mark.parametrize("dataset_class,channel,variable", [
    (SyntheticDataset, "EEG", None),
    (ABC, "C4", "ABC_PATH"),
    (Apples, "EMG", "APPLES_PATH"),
    (CAP, "Fp2-F4", "CAP_PATH"),
    (HCHS, "A-Snore", "HCHS_PATH"),
    (ISRUC, "E1-M2", "ISRUC_PATH"),
    (MNC, "E2", "MNC_PATH"),
    (MROS, "C4", "MROS_PATH"),
    (NCHSDB, "EEG F4-M1", "NCHSDB_PATH"),
    (Numom2b, "ECG", "NUMOM2B_PATH"),
    (Ruhrlandklinik, "C4", "RUHRLANDKLINIK_PATH"),
    (SHHS, "EMG", "SHHS_PATH"),
    (SVUH_UCD, "EMG", "SVUH_UCD_PATH"),
    (SleepEDFx, "EEG Fpz-Cz", "SLEEP_EDFX_PATH"),
    (Stages, "C4", "STAGES_PATH"),
    (WSC, "ECG", "WSC_PATH"),
])
def test_reader_produces_batches(dataset_class, channel, variable):
    root = Path(__file__).parent / "data" if variable is None else os.environ.get(variable)
    if root is None or not Path(root).exists():
        pytest.skip(f"{variable} is not set")
    contract = {"type": "single-head-multiclass", "classes": STAGES, "sequence_len": 1, "step": "30s", "offset": "0s", "percentage": 0.5}
    dataset = dataset_class(
        channels=[ChannelConfig(channel, [channel])],
        sample_frequency=100,
        offset_right="30s",
        annotation_labels=STAGES,
        prepare_annotations=partial(map_events, mapping={stage: stage for stage in STAGES}),
        prepare_target=partial(prepare_target, output_contract=contract),
    )
    dataset.initialize(get_edf_files_in_repo(str(root), ending=".rec" if dataset_class is SVUH_UCD else ".edf")[:5])
    loader = DataLoader(Subset(dataset, range(min(64, len(dataset)))), batch_size=32, collate_fn=batch_collate)
    batch = next(batch for batch in loader if batch is not None)
    assert batch["data"].shape[1:] == (3000, 1)
    assert batch["target"].shape[1:] == (1, len(STAGES))
