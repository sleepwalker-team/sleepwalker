from pathlib import Path

import pytest
import yaml

from sleepwalker.cli import check

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/examples/sleep_edfx_tutorial.yml"


def run_check(tmp_path, change):
    config = yaml.safe_load(EXAMPLE.read_text())
    change(config)
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(config))
    return check.main([str(path)])


def test_valid_config_passes_without_its_patient_files(tmp_path):
    assert run_check(tmp_path, lambda config: config["data"].update(files="missing.yml")) == 0


@pytest.mark.parametrize("change,message", [
    (lambda c: c.update(output_contact={}), "output_contact"),
    (lambda c: c["data"].update(prepare_events={}), "prepare_events"),
    (lambda c: c["data"]["prepare_annotations"].update(maping={}) if isinstance(c["data"]["prepare_annotations"], dict) else c["data"]["prepare_annotations"][0].update(maping={}), "maping"),
    (lambda c: c["data"]["prepare_target"].update(target_resolution="30s"), "target_resolution"),
    (lambda c: c["model"].update(hidden_sise=3), "hidden_sise"),
    (lambda c: c["trainer"]["optimizer"].update(learning_rate=1), "learning_rate"),
    (lambda c: c["run"].update(batchsize=2), "batchsize"),
    (lambda c: c["output_contract"].pop("step"), "step"),
    (lambda c: c["output_contract"].update(offset="10s"), "outside the signal window"),
])
def test_mistakes_are_reported_by_name(tmp_path, capsys, change, message):
    assert run_check(tmp_path, change) == 1
    assert message in capsys.readouterr().out
