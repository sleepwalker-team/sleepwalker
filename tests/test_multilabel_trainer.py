from functools import partial

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from sleepwalker.trainer.MultiLabelTrainer import MultiLabelTrainer
from sleepwalker.trainer.utils.targets import prepare_target


class ConstantMultiTaskModel(torch.nn.Module):
    def __init__(self, task_config):
        super().__init__()
        self.biases = torch.nn.ParameterDict({task: torch.nn.Parameter(torch.zeros(cfg["sequence_len"], len(cfg["classes"]))) for task, cfg in task_config.items()})

    def forward(self, inputs):
        return {task: bias.unsqueeze(0).expand(inputs.shape[0], -1, -1) for task, bias in self.biases.items()}


class MultiLabelBatchDataset(Dataset):
    target_resolution = "30s"

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def make_multitask_item(task_config, task_indices, task_masks=None):
    max_steps = max(cfg["sequence_len"] for cfg in task_config.values())
    max_classes = max(len(cfg["classes"]) for cfg in task_config.values())
    target = torch.zeros((len(task_config), max_steps, max_classes), dtype=torch.float32)
    target_mask = torch.zeros((len(task_config), max_steps), dtype=torch.bool)
    for task_idx, (task, cfg) in enumerate(task_config.items()):
        indices = torch.tensor(task_indices[task], dtype=torch.long)
        if len(indices) != cfg["sequence_len"]:
            raise ValueError(f"Expected {cfg['sequence_len']} indices for {task}, got {len(indices)}.")
        target[task_idx, :cfg["sequence_len"], :len(cfg["classes"])] = torch.nn.functional.one_hot(indices, len(cfg["classes"])).float()
        mask = torch.ones(cfg["sequence_len"], dtype=torch.bool) if task_masks is None or task not in task_masks else torch.tensor(task_masks[task], dtype=torch.bool)
        target_mask[task_idx, :cfg["sequence_len"]] = mask
    return {"data": torch.zeros(4, 1), "target": target, "target_mask": target_mask}


def build_trainer(**kwargs):
    task_config = {
        "sleep staging": {'classes': ['wake', 'n1', 'n2', 'n3', 'rem'], 'default': None, 'percentage': 0.5, 'step': '30s', 'sequence_len': 1, 'offset': '0 days 00:00:00'},
        "breathing": {'classes': ['apnea', 'hypopnea', 'regular breathing'], 'default': 'regular breathing', 'percentage': 0.5, 'step': '10s', 'sequence_len': 3, 'offset': '0 days 00:00:00'},
    }
    task_config = {
        task: {**cfg, "loss_function": torch.nn.functional.cross_entropy}
        for task, cfg in task_config.items()
    }
    return MultiLabelTrainer(epochs=1, optimizer=lambda model: torch.optim.Adam(model.parameters(), lr=0.001), device='cpu', warmup_device='cpu', **kwargs, output_contract={'type': 'multitask', 'tasks': {name: {key: value for key, value in spec.items() if key not in {'loss_function', 'class_weights', 'task_weight', 'loss_mode', 'class_counts'}} for name, spec in task_config.items()}}, task_losses={name: {key: value for key, value in spec.items() if key in {'loss_function', 'class_weights', 'task_weight', 'loss_mode', 'class_counts'}} for name, spec in task_config.items()})


def prepare(target, tasks, **options):
    return prepare_target(target, time=target.index[0], output_contract={"type": "multitask", "tasks": tasks}, **options)


def build(target, tasks, **options):
    item = prepare(target, tasks, **options)
    return item["target"], item["target_mask"]


def make_target_df():
    idx = pd.date_range("2024-01-01", periods=30, freq="1s")
    target = pd.DataFrame(0, index=idx, columns=["wake", "n1", "n2", "n3", "rem", "apnea", "hypopnea", "regular breathing"])
    target.loc[idx[:10], "apnea"] = 1
    target.loc[idx[10:20], "regular breathing"] = 1
    target.loc[idx[20:], "hypopnea"] = 1
    target.loc[idx[:], "n2"] = 1
    return target


def test_build_multitask_target_can_mask_only_an_invalid_task():
    trainer = build_trainer()
    target = make_target_df()
    target.loc[target.index[:10], "hypopnea"] = 1

    values, target_mask = build(target, trainer.task_config, allow_invalid=True)

    assert values[0, :1, :5].argmax(dim=-1).tolist() == [2]
    assert target_mask[0].tolist() == [True, False, False]
    assert target_mask[1].tolist() == [False, False, False]


def test_run_epoch_masks_conditioned_tasks_during_wake():
    task_config = {'sleep': {'classes': ['wake', 'n2'], 'default': None, 'step': '30s', 'sequence_len': 1, 'offset': '0 days 00:00:00'}, 'breathing': {'classes': ['apnea', 'regular'], 'default': 'regular', 'step': '10s', 'sequence_len': 3, 'offset': '0 days 00:00:00'}}
    dataset = MultiLabelBatchDataset([
        make_multitask_item(task_config, {"sleep": [1], "breathing": [0, 0, 0]}),
        make_multitask_item(task_config, {"sleep": [0], "breathing": [1, 1, 1]}),
    ])
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    model = ConstantMultiTaskModel(task_config)
    with torch.no_grad():
        model.biases["sleep"].copy_(torch.tensor([[0.0, 1.0]]))
        model.biases["breathing"].copy_(torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]))

    masked_trainer = MultiLabelTrainer(epochs=1, optimizer=lambda model: torch.optim.Adam(model.parameters(), lr=0.001), condition_task='sleep', condition_labels=['n2'], conditioned_tasks=['breathing'], device='cpu', warmup_device='cpu', output_contract={'type': 'multitask', 'tasks': {name: {key: value for key, value in spec.items() if key not in {'loss_function', 'class_weights', 'task_weight', 'loss_mode', 'class_counts'}} for name, spec in {task: {**cfg, 'loss_function': torch.nn.functional.cross_entropy} for task, cfg in task_config.items()}.items()}}, task_losses={name: {key: value for key, value in spec.items() if key in {'loss_function', 'class_weights', 'task_weight', 'loss_mode', 'class_counts'}} for name, spec in {task: {**cfg, 'loss_function': torch.nn.functional.cross_entropy} for task, cfg in task_config.items()}.items()})
    unmasked_trainer = MultiLabelTrainer(epochs=1, optimizer=lambda model: torch.optim.Adam(model.parameters(), lr=0.001), device='cpu', warmup_device='cpu', output_contract={'type': 'multitask', 'tasks': {name: {key: value for key, value in spec.items() if key not in {'loss_function', 'class_weights', 'task_weight', 'loss_mode', 'class_counts'}} for name, spec in {task: {**cfg, 'loss_function': torch.nn.functional.cross_entropy} for task, cfg in task_config.items()}.items()}}, task_losses={name: {key: value for key, value in spec.items() if key in {'loss_function', 'class_weights', 'task_weight', 'loss_mode', 'class_counts'}} for name, spec in {task: {**cfg, 'loss_function': torch.nn.functional.cross_entropy} for task, cfg in task_config.items()}.items()})

    masked_loss, masked_cm = masked_trainer.run_epoch(loader, None, model, "TEST")
    unmasked_loss, unmasked_cm = unmasked_trainer.run_epoch(loader, None, model, "TEST")

    assert masked_cm["breathing"].tolist() == [[3, 0], [0, 0]]
    assert unmasked_cm["breathing"].tolist() == [[3, 0], [3, 0]]
    assert masked_cm["sleep"].tolist() == [[0, 1], [0, 1]]
    assert masked_loss < unmasked_loss


def test_warmup_uses_configured_class_counts_without_loading_data(monkeypatch):
    trainer = build_trainer()
    for task, cfg in trainer.task_config.items():
        trainer.task_losses[task]["loss_mode"] = "inverse"
        trainer.task_losses[task]["class_counts"] = {label: float(index + 1) for index, label in enumerate(cfg["classes"])}

    monkeypatch.setattr(
        "sleepwalker.trainer.MultiLabelTrainer.estimate_multilabel_class_cnts",
        lambda *args, **kwargs: pytest.fail("configured counts must skip online estimation"),
    )
    trainer.warmup_trainer(DataLoader([0]))

    for task, cfg in trainer.task_config.items():
        assert isinstance(trainer.task_loss_functions[task], partial)
        assert trainer.task_loss_functions[task].keywords["weight"].shape == (len(cfg["classes"]),)
