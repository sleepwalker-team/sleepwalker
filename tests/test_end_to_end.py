"""Train, export, load and predict on synthetic recordings, through the public API only."""

from functools import partial
from pathlib import Path

import pandas as pd
import pytest
import torch

from sleepwalker.datasets.Basedataset import ChannelConfig, batch_collate
from sleepwalker.datasets.SyntheticDataset import SyntheticDataset
from sleepwalker.deployment import PackagedModel
from sleepwalker.models.AttnSleep import AttnSleep
from sleepwalker.trainer.MulticlassTrainer import MulticlassTrainer
from sleepwalker.trainer.Run import RunCfg, run
from sleepwalker.trainer.utils.targets import prepare_target
from sleepwalker.training.callbacks import map_events

DATA = Path(__file__).parent / "data"
STAGES = ["wake", "n1", "n2", "n3", "rem"]


def make_dataset(contract):
    return SyntheticDataset(
        channels=[ChannelConfig("EEG", ["EEG"])],
        sample_frequency=100,
        offset_right="30s",
        stride="30s",
        annotation_labels=STAGES,
        prepare_annotations=partial(map_events, mapping={stage: stage for stage in STAGES}),
        prepare_target=partial(prepare_target, output_contract=contract),
    )


def test_trained_package_predicts_every_epoch_at_its_own_time(tmp_path):
    contract = {"type": "single-head-multiclass", "classes": STAGES, "sequence_len": 1, "step": "30s", "offset": "0s", "percentage": 0.5}
    training, validation, held_out = (make_dataset(contract) for _ in range(3))
    training.initialize([str(DATA / "signals_01.edf")], num_workers=0, strict=True)
    validation.initialize([str(DATA / "signals_02.edf")], num_workers=0, strict=True)
    trainer = MulticlassTrainer(epochs=1, eval_every=1, optimizer=lambda model: torch.optim.Adam(model.parameters()), loss_function=torch.nn.functional.cross_entropy, device="cpu", warmup_device="cpu", output_contract=contract)
    model = AttnSleep(n_channels=1, ts_len=3000, classes=STAGES)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = run(RunCfg(experiment_name="end-to-end", model_name="attnsleep", model=model, trainer=trainer, train_datasets=[training], val_datasets=[validation], test_datasets=[], batch_size=8, n_samples=16, num_workers_dataloader=0, collate_fn=batch_collate, log_path=str(tmp_path), package_path=str(tmp_path / "package"), output_contract=contract, deployment_dataset=training, expert_task="sleep"))
    assert any(not torch.equal(before[name], value) for name, value in result.model.state_dict().items())

    package = PackagedModel.load(tmp_path / "package")
    unseen = DATA / "signals_03.edf"
    predictions = package.predict_patient(unseen, progress=False)

    held_out.initialize([str(unseen)], num_workers=0, strict=True)
    start = held_out.edf_files[0].start_date
    assert predictions["time"].tolist() == list(pd.date_range(start, periods=len(held_out), freq="30s"))
    assert predictions[[f"prob__{stage}" for stage in STAGES]].sum(axis=1).to_numpy() == pytest.approx(1, abs=1e-5)

    # The package must prepare the signal exactly as training did.
    with torch.no_grad():
        expected = torch.softmax(result.model.cpu().eval()(held_out[0]["data"].unsqueeze(0)), dim=-1).flatten()
    assert predictions.loc[0, [f"prob__{stage}" for stage in STAGES]].tolist() == pytest.approx(expected.tolist(), abs=1e-5)
