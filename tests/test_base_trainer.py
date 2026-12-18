import shutil
from functools import partial
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from sleepwalker.trainer.BaseTrainer import BaseTrainer


class ScalarModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(0.0))

    def warmup_preprocessor(self, data_loader, device):
        return self


class ScalarTrainer(BaseTrainer):
    output_contract = {"type": "test"}

    def run_epoch(self, loader, opt, model, prefix="", lr_scheduler=None):
        if opt is not None:
            with torch.no_grad():
                model.value.add_(1)
            return float(model.value.item()), {}
        return abs(float(model.value.item()) - 1.0), {}


def make_trainer(*, return_best: bool, epochs: int = 3, save_every: int = 0):
    return ScalarTrainer(
        epochs=epochs,
        optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.1),
        device="cpu",
        warmup_device="cpu",
        save_every=save_every,
        eval_every=1,
        return_best=return_best,
    )


def make_loader():
    return DataLoader(TensorDataset(torch.zeros(1, 1)), batch_size=1)


def test_return_best_exposes_lowest_validation_checkpoint():
    model = ScalarModel()
    result = make_trainer(return_best=True).fit(model, make_loader(), make_loader())

    assert result["best_model"] == 0
    assert result["best_model_state"]["value"].item() == 1.0
    assert model.value.item() == 3.0


class OptimizingScalarTrainer(BaseTrainer):
    output_contract = {"type": "test"}

    def run_epoch(self, loader, opt, model, prefix="", lr_scheduler=None):
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss = (model.value - 3.0).square()
            loss.backward()
            opt.step()
            if lr_scheduler is not None:
                lr_scheduler.step()
        else:
            loss = (model.value - 3.0).square()
        self.steps["train" if opt is not None else "val"] += 1
        return float(loss.item()), {}


def make_optimizing_trainer():
    return OptimizingScalarTrainer(
        epochs=6,
        optimizer=lambda model: torch.optim.AdamW(model.parameters(), lr=0.01),
        lr_scheduler=partial(torch.optim.lr_scheduler.OneCycleLR, max_lr=0.1, pct_start=0.5),
        device="cpu",
        warmup_device="cpu",
        save_every=3,
        return_best=False,
    )


def assert_nested_equal(first, second):
    assert type(first) is type(second)
    if isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_equal(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for first_item, second_item in zip(first, second):
            assert_nested_equal(first_item, second_item)
    elif isinstance(first, torch.Tensor):
        assert torch.equal(first, second)
    else:
        assert first == second


def test_resume_matches_uninterrupted_optimizer_and_scheduler_state(tmp_path, monkeypatch):
    destination = tmp_path / "artifacts"
    run_label = ["full"]

    def log_artifact(path, dest=None):
        source = Path(path)
        if source.name == "checkpoint.pt":
            destination.mkdir(exist_ok=True)
            shutil.copy2(source, destination / f"{run_label[0]}-{dest}.pt")

    monkeypatch.setattr("sleepwalker.trainer.BaseTrainer.logger.artifact", log_artifact)
    full_model = ScalarModel()
    full_trainer = make_optimizing_trainer()
    full_trainer.fit(full_model, make_loader())

    run_label[0] = "resumed"
    resumed_trainer, resumed_model = BaseTrainer.load_checkpoint(destination / "full-3.pt")
    assert resumed_trainer.optimizer.param_groups[0]["params"][0] is resumed_model.value
    assert resumed_trainer.lr_scheduler.optimizer is resumed_trainer.optimizer
    with pytest.raises(RuntimeError, match="Optimizer parameters do not belong"):
        resumed_trainer.fit(ScalarModel(), make_loader())
    resumed_trainer.fit(resumed_model, make_loader())

    full_checkpoint, full_checkpoint_model = BaseTrainer.load_checkpoint(destination / "full-6.pt")
    resumed_checkpoint, resumed_checkpoint_model = BaseTrainer.load_checkpoint(destination / "resumed-6.pt")
    assert_nested_equal(full_checkpoint_model.state_dict(), resumed_checkpoint_model.state_dict())
    assert_nested_equal(full_checkpoint.optimizer.state_dict(), resumed_checkpoint.optimizer.state_dict())
    assert_nested_equal(full_checkpoint.lr_scheduler.state_dict(), resumed_checkpoint.lr_scheduler.state_dict())
    assert full_checkpoint.steps == resumed_checkpoint.steps
    assert full_checkpoint.epoch_step == resumed_checkpoint.epoch_step
