import pandas as pd
import json
import logging

import pytest
import torch

import sleepwalker.telemetry as telemetry
import sleepwalker.trainer.Run as run_module
from sleepwalker.telemetry import TelemetrySink
from sleepwalker.trainer.MulticlassTrainer import MulticlassTrainer
from sleepwalker.trainer.Run import RunCfg, run, seed_everything
from sleepwalker.utils import LevelAwareFormatter, Sink, UnifiedLogger


def make_logger(sink):
    logger = UnifiedLogger(LevelAwareFormatter("%(message)s", "%(message)s"), level=logging.INFO)
    logger.add_sink(sink)
    return logger


def batch(patients=("a", "b")):
    return {"data": torch.ones(2, 4, 1), "target": torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]]), "target_mask": torch.tensor([[True, False], [True, True]]), "patient": list(patients), "time": ["t1", "t2"]}


def test_batch_received_dispatches_read_only_payload_to_multiple_sinks():
    observations = []

    class Observer(Sink):
        def batch_received(self, batch, context):
            observations.append((batch, context))

    logger = make_logger(Observer())
    logger.add_sink(Observer())
    logger.start_run("run")
    logger.context("TRAIN [1/2]")
    item = batch()
    logger.batch_received(item)
    logger.uncontext()
    logger.end_run()
    assert len(observations) == 2
    assert all(payload is item for payload, context in observations)
    assert [context for payload, context in observations] == ["run | TRAIN [1/2]"] * 2


class TinyDataset:
    sample_frequency = 100
    total_input = "40ms"
    stride = "40ms"
    initialized = True

    def __len__(self):
        return 4

    def __getitem__(self, index):
        return {"data": torch.full((4, 1), float(index)), "target": torch.nn.functional.one_hot(torch.tensor([index % 2]), 2).float(), "patient": f"patient-{index // 2}", "time": f"window-{index}"}

    def get_n_patients(self):
        return 2

    def get_classes(self):
        return ["wake", "rem"]

    def get_input_channels(self):
        return ["eeg"]

    def get_timeseries_len(self):
        return 4

    def set_rejection_strategy(self, strategy):
        assert strategy == "none"


class TinyModel(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.linear = torch.nn.Linear(1, 2)
        self.fail = fail

    def forward(self, data):
        if self.fail:
            raise RuntimeError("model failed")
        return self.linear(data.mean(dim=1)).unsqueeze(1)

    def input_spec(self):
        return (1, 4, 1), {"layout": "BTC"}

    def warmup_preprocessor(self, loader, device):
        return self


def make_run(path, *, enabled, fail=False):
    seed_everything(17)
    dataset = TinyDataset()
    trainer = MulticlassTrainer(epochs=1, optimizer=lambda model: torch.optim.SGD(model.parameters(), lr=0.01), loss_function=torch.nn.functional.cross_entropy, device='cpu', warmup_device='cpu', save_every=0, eval_every=1, return_best=False, output_contract={'type': 'single-head-multiclass', 'classes': dataset.get_classes(), 'sequence_len': 1, 'step': str(pd.to_timedelta('1s') / 1), 'offset': '0s'})
    return RunCfg(experiment_name="tiny", model_name="tiny", model=TinyModel(fail), trainer=trainer, train_datasets=[dataset], val_datasets=[dataset], test_datasets=[("test", dataset)], batch_size=2, n_samples=4, num_workers_dataloader=0, collate_fn=torch.utils.data.default_collate, log_path=str(path), export_package=False, telemetry={"resources": False} if enabled else None)


@pytest.mark.parametrize("failure", ["model", "warmup", "sink"])
def test_run_failure_closes_resources_and_removes_its_sinks(tmp_path, monkeypatch, failure):
    cfg = make_run(tmp_path, enabled=True, fail=failure == "model")
    # Reach the real trainer loop rather than failing during torchinfo's forward.
    monkeypatch.setattr(run_module, "summary", lambda *args, **kwargs: None)
    if failure == "warmup":
        def fail_warmup(loader):
            raise RuntimeError("warmup failed")
        monkeypatch.setattr(cfg.trainer, "warmup_trainer", fail_warmup)
    elif failure == "sink":
        def fail_batch(batch):
            raise RuntimeError("sink failed")
        monkeypatch.setattr(run_module.logger, "batch_received", fail_batch)
    sinks = list(run_module.logger._sinks)
    context = run_module.logger.context_label()
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        run(cfg)
    assert run_module.logger._sinks == sinks
    assert run_module.logger.context_label() == context
    output = tmp_path / "tiny/telemetry"
    assert json.loads((output / "summary.json").read_text())["status"] == "FAILED"


def test_logger_stops_every_sink_when_one_end_fails(tmp_path):
    closed = []

    class FailingSink(Sink):
        def end(self, status):
            closed.append("first")
            raise RuntimeError("end failed")

    class OtherSink(Sink):
        def end(self, status):
            closed.append("second")

    logger = make_logger(FailingSink())
    logger.add_sink(OtherSink())
    logger.start_run("cleanup")
    with pytest.raises(RuntimeError, match="end failed"):
        logger.end_run()
    assert closed == ["first", "second"]
    assert logger.context_label() == ""


def test_existing_telemetry_is_not_overwritten(tmp_path):
    (tmp_path / "summary.json").write_text("previous\n")
    sink = TelemetrySink(tmp_path, resources=False)
    logger = make_logger(sink)
    with pytest.raises(FileExistsError):
        logger.start_run("duplicate")
    assert (tmp_path / "summary.json").read_text() == "previous\n"


def test_resource_rates_keep_device_counters_separate_and_ignore_reused_pids(tmp_path, monkeypatch):
    sink = TelemetrySink(tmp_path, resources=False)
    monkeypatch.setattr(telemetry.os, "sysconf", lambda name: 100)
    sink.previous = {"elapsed_s": 0., "host_cpu_ticks": [100, 0, 50, 200, 0, 0, 0, 0], "processes": {42: {"ticks": 10, "start_ticks": 1}, 43: {"ticks": 100, "start_ticks": 2}}, "disks": {"nvme0n1": {"read_bytes": 2000, "write_bytes": 500, "busy_ms": 300}}}
    sample = {"elapsed_s": 2., "host_cpu_ticks": [110, 0, 60, 220, 10, 0, 0, 0], "processes": {42: {"ticks": 50, "start_ticks": 1, "rss_bytes": 1000}, 43: {"ticks": 999, "start_ticks": 3, "rss_bytes": 2000}}, "disks": {"nvme0n1": {"read_bytes": 6000, "write_bytes": 1500, "busy_ms": 800}}}

    sink.rates(sample)

    assert sample["host_cpu_utilization_pct"] == 40.
    assert sample["host_iowait_pct"] == 20.
    assert sample["process_tree_cpu_core_pct"] == 20.
    assert sample["process_tree_rss_sum_bytes"] == 3000
    assert sample["disks"]["nvme0n1"]["read_bytes_s"] == 2000.
    assert sample["disks"]["nvme0n1"]["busy_pct"] == 25.
