from __future__ import annotations

from types import SimpleNamespace

import pytest

import sleepwalker.cli.main as cli
import sleepwalker.cli.train as train_cli


@pytest.mark.parametrize("command", ["train", "dry"])
@pytest.mark.parametrize("arguments", [
    ["--id", "haml-id", "COMMAND", "--config", "recipe.yml", "--fold", "fold_2"],
    ["COMMAND", "--config", "recipe.yml", "--id", "haml-id", "--fold", "fold_2"],
    ["COMMAND", "recipe.yml", "--fold", "fold_2", "--id=haml-id"],
])
def test_training_records_id_without_changing_recipe(monkeypatch, command, arguments):
    config = {"run": {"experiment_name": "original", "package_path": "models/expert"}, "seed": 17}
    cfg = SimpleNamespace(tags={"task": "sleep"}, meta_data={"seed": 17}, experiment_name="original", package_path="models/expert")
    calls = []
    monkeypatch.setattr(train_cli, "read_yaml", lambda path: calls.append(("read", path)) or config)
    monkeypatch.setattr(train_cli, "runcfg_from_dict", lambda recipe, dry_run, fold: calls.append(("build", recipe, dry_run, fold)) or cfg)
    monkeypatch.setattr(train_cli, "run", lambda run_config: calls.append(("run", run_config)))

    assert cli.main([command if argument == "COMMAND" else argument for argument in arguments]) == 0

    assert calls == [("read", "recipe.yml"), ("build", config, command == "dry", "fold_2"), ("run", cfg)]
    assert cfg.tags == {"task": "sleep", "run_id": "haml-id"}
    assert cfg.meta_data == {"seed": 17, "run_id": "haml-id"}
    assert (cfg.experiment_name, cfg.package_path) == ("original", "models/expert")
    assert config == {"run": {"experiment_name": "original", "package_path": "models/expert"}, "seed": 17}


def test_checkpoint_resumption_records_launch_id(monkeypatch):
    cfg = SimpleNamespace(tags={}, meta_data={})
    calls = []
    monkeypatch.setattr(train_cli, "runcfg_from_checkpoint", lambda path: calls.append(("load", path)) or cfg)
    monkeypatch.setattr(train_cli, "run", lambda value: calls.append(("run", value)))

    cli.main(["resume", "checkpoint.pt", "--id", "resume-id"])

    assert calls == [("load", "checkpoint.pt"), ("run", cfg)]
    assert cfg.tags["run_id"] == cfg.meta_data["run_id"] == "resume-id"
