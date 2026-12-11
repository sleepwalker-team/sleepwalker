from pathlib import Path
import sys

import pandas as pd
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sleepwalker.datasets.normalizer import ConvertUnit
from sleepwalker.datasets.Basedataset import ChannelConfig, EDFFile
from sleepwalker.datasets.PairedDataset import PairedDataset
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.deployment import PackagedModel
from sleepwalker.deployment.evaluation import prepare_dataset
from sleepwalker.models.BaseModel import BaseModel, ClassifierModel
import sleepwalker.cli.train as train_tool
from sleepwalker.models.ProbabilityCompositionModel import ProbabilityCompositionModel
from sleepwalker.deployment.composition import compose_experts, TimeSeriesResampler


DATA = Path(__file__).parent / "data"


class SpanExpert(BaseModel, ClassifierModel):
    def __init__(self, ts_len, classes, sequence_len):
        super().__init__()
        self.ts_len = ts_len
        self.classes = list(classes)
        self.sequence_len = sequence_len
        self.encoder = torch.nn.Linear(1, 4)
        self.head = torch.nn.Linear(4, sequence_len * len(classes))
        self.last_input = None

    def compute(self, x):
        self.last_input = x.detach().clone()
        features = self.encoder(x.mean(dim=1))
        return self.head(features).view(x.shape[0], self.sequence_len, len(self.classes))

    def input_spec(self):
        return (1, self.ts_len, 1), {"layout": "BTC", "ts_len": self.ts_len, "n_channels": 1}


def package(name, model, *, span, offset="0s"):
    dataset = UnlabelledDataset(channels=[ChannelConfig(name, ["EEG"])], sample_frequency=10, offset_right=f"{model.ts_len * 100}ms", stride=span)
    return PackagedModel(
        name=name,
        task=name,
        model=model,
        dataset=dataset,
        output_contract={"type": "single-head-multiclass", "classes": model.classes, "sequence_len": model.sequence_len, "step": str(pd.to_timedelta(span) / (model.sequence_len)), "offset": offset},
    )


def output(classes, sequence_len, resolution, offset="0s"):
    return {"classes": classes, "sequence_len": sequence_len, "step": resolution, "offset": offset}


def two_expert_package(regime, context_init_std=0.1):
    source_model = SpanExpert(40, ["off", "on"], 4)
    target_model = SpanExpert(40, ["no", "yes"], 4)
    packages = {name: package(name, model, span="4s") for name, model in [("source", source_model), ("target", target_model)]}
    outputs = {name: output(p.model.classes, 4, "1s") for name, p in packages.items()}
    base = UnlabelledDataset(channels=[], sample_frequency=1, offset_right="4s", stride="4s")
    return compose_experts(take_ownership=True, packages=packages, dataset=base, regime=regime, context_init_std=context_init_std, output_contract={'type': 'multitask', 'tasks': outputs})


def two_expert_composition(regime, context_init_std=0.1):
    model = two_expert_package(regime, context_init_std).model
    return model, model.experts["source"], model.experts["target"]


def test_temporal_alignment_uses_mean_when_downsampling():
    second = 1_000_000_000
    resampler = TimeSeriesResampler(0, second, 4, 0, 2 * second, 2)

    assert torch.allclose(resampler(torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])), torch.tensor([[[1.5], [3.5]]]))


def test_temporal_alignment_uses_nearest_when_upsampling():
    second = 1_000_000_000
    resampler = TimeSeriesResampler(0, 2 * second, 2, 0, second, 4)

    assert torch.equal(resampler(torch.tensor([[[1.0], [2.0]]])), torch.tensor([[[1.0], [1.0], [2.0], [2.0]]]))



def test_composition_starts_at_native_expert_predictions_with_zero_correction():
    model, source, target = two_expert_composition("frozen", context_init_std=0)
    data = {name: torch.randn(*shape) for name, shape in model.input_spec()[0].items()}

    outputs = model(data)

    assert torch.allclose(outputs["source"], source(data["source"][:, 0]))
    assert torch.allclose(outputs["target"], target(data["target"][:, 0]))


@pytest.mark.parametrize(
    "regime,source_gradient,target_gradient",
    [("frozen", False, False), ("task-local", False, True), ("joint", True, True)],
)
def test_training_regimes_route_target_loss(regime, source_gradient, target_gradient):
    model, source, target = two_expert_composition(regime)
    data = {name: torch.randn(*shape) for name, shape in model.input_spec()[0].items()}

    model(data)["target"].square().mean().backward()

    assert any(parameter.grad is not None for parameter in source.parameters()) is source_gradient
    assert any(parameter.grad is not None for parameter in target.parameters()) is target_gradient
    assert any(parameter.grad is not None for parameter in model.correction_heads["target"].parameters())


def test_common_prediction_envelope_schedules_minimum_native_calls():
    sleep = SpanExpert(300, ["wake", "sleep"], 1)
    desaturation = SpanExpert(800, ["no", "yes"], 8)
    packages = {"sleep": package("sleep", sleep, span="30s", offset="25s"), "desaturation": package("desaturation", desaturation, span="80s")}
    outputs = {"sleep": output(sleep.classes, 1, "30s", "25s"), "desaturation": output(desaturation.classes, 8, "10s")}
    base = UnlabelledDataset(channels=[], sample_frequency=1, offset_right="80s", stride="80s")
    composition = compose_experts(take_ownership=True, packages=packages, dataset=base, regime='frozen', context_init_std=0, output_contract={'type': 'multitask', 'tasks': outputs})
    model = composition.model
    outputs = model({name: torch.randn(*shape) for name, shape in model.input_spec()[0].items()})

    assert composition.dataset.input_offsets["sleep"] == [int(pd.Timedelta(value).value) for value in ["-30s", "0s", "30s"]]
    assert tuple(sleep.last_input.shape) == (3, 300, 1)
    assert tuple(outputs["sleep"].shape) == (1, 1, 2)
    assert tuple(outputs["desaturation"].shape) == (1, 8, 2)


def test_paired_dataset_prepares_shared_signal_contract_once():
    start = pd.Timestamp("2024-01-01")
    base = UnlabelledDataset(channels=[], sample_frequency=1, offset_right="4s", stride="1s")
    source = UnlabelledDataset(channels=[ChannelConfig("signal", ["EEG"])], sample_frequency=10, offset_right="4s", stride="1s")
    target = UnlabelledDataset(channels=[ChannelConfig("signal", ["EEG"])], sample_frequency=10, offset_right="4s", stride="2s", prepare_sample=lambda **kwargs: kwargs)
    calls = []

    def initialize(dataset, name, end):
        def run(patients, num_workers=4, *, strict=False, multiprocessing_start_method=None):
            calls.append(name)
            dataset.edf_files = [EDFFile(channels=["EEG"], path="patient.edf", start_date=start, end_date=end, length=10)]
            dataset.initialized = True
        dataset.initialize = run

    initialize(base, "base", start + pd.Timedelta("10s"))
    initialize(source, "source", start + pd.Timedelta("20s"))
    initialize(target, "target", start + pd.Timedelta("20s"))
    paired = PairedDataset({"source": source, "target": target}, base=base, input_offsets={"source": [0], "target": [0]})

    paired.initialize(["patient.edf"], num_workers=0)

    assert calls == ["base", "source"]
    assert paired.sample_keys["source"] != paired.sample_keys["target"]
    assert paired.component_files["source"]["patient.edf"] is paired.component_files["target"]["patient.edf"]


def test_paired_dataset_loads_overlapping_identical_samples_once():
    start = pd.Timestamp("2024-01-01")
    base = UnlabelledDataset(channels=[], sample_frequency=1, offset_right="4s", stride="1s")
    source = UnlabelledDataset(channels=[ChannelConfig("signal", ["EEG"])], sample_frequency=10, offset_right="4s", stride="1s")
    target = UnlabelledDataset(channels=[ChannelConfig("signal", ["EEG"])], sample_frequency=10, offset_right="4s", stride="2s")
    file = EDFFile(channels=["EEG"], path="patient.edf", start_date=start, end_date=start + pd.Timedelta("20s"), length=10)
    calls = []

    base.get_target_item = lambda file, timestamp: {"patient": file.path, "time": timestamp}
    source.get_items = lambda file, timestamps: calls.append(list(timestamps)) or [{"patient": file.path, "time": timestamp, "data": torch.tensor([float(index)])} for index, timestamp in enumerate(timestamps)]
    target.get_items = lambda file, timestamps: (_ for _ in ()).throw(AssertionError("duplicate input contract was loaded twice"))
    paired = PairedDataset({"source": source, "target": target}, base=base, input_offsets={"source": [0, int(pd.Timedelta("1s").value)], "target": [int(pd.Timedelta("1s").value)]})
    paired.component_files = {"source": {"patient.edf": file}, "target": {"patient.edf": file}}

    item = paired.get_item(file, start)

    assert calls == [[start, start + pd.Timedelta("1s")]]
    assert torch.equal(item["data"]["source"], torch.tensor([[0.0], [1.0]]))
    assert torch.equal(item["data"]["target"], torch.tensor([[1.0]]))


def test_paired_dataset_batch_fetch_shares_patient_envelope():
    start = pd.Timestamp("2024-01-01")
    base = UnlabelledDataset(channels=[], sample_frequency=1, offset_right="4s", stride="1s")
    source = UnlabelledDataset(channels=[ChannelConfig("signal", ["EEG"])], sample_frequency=10, offset_right="4s", stride="1s")
    target = UnlabelledDataset(channels=[ChannelConfig("signal", ["EEG"])], sample_frequency=10, offset_right="4s", stride="2s")
    file = EDFFile(channels=["EEG"], path="patient.edf", start_date=start, end_date=start + pd.Timedelta("20s"), start_offsets=torch.tensor([0, 1]).numpy(), length=2)
    calls = []

    base.get_target_item = lambda file, timestamp: {"patient": file.path, "time": timestamp}
    source.get_items = lambda file, timestamps: calls.append(list(timestamps)) or [{"patient": file.path, "time": timestamp, "data": torch.tensor([float(index)])} for index, timestamp in enumerate(timestamps)]
    target.get_items = lambda file, timestamps: (_ for _ in ()).throw(AssertionError("duplicate input contract was loaded twice"))
    paired = PairedDataset({"source": source, "target": target}, base=base, input_offsets={"source": [0, int(pd.Timedelta("1s").value)], "target": [int(pd.Timedelta("1s").value)]})
    paired.component_files = {"source": {"patient.edf": file}, "target": {"patient.edf": file}}
    paired.edf_files = [file]
    paired.lower_bounds = [0]
    paired.upper_bounds = [2]
    paired.rejection_strategy = "none"
    paired.initialized = True

    items = paired.__getitems__([0, 1])

    assert calls == [[start, start + pd.Timedelta("1s"), start + pd.Timedelta("2s")]]
    assert torch.equal(items[0]["data"]["source"], torch.tensor([[0.0], [1.0]]))
    assert torch.equal(items[0]["data"]["target"], torch.tensor([[1.0]]))
    assert torch.equal(items[1]["data"]["source"], torch.tensor([[1.0], [2.0]]))
    assert torch.equal(items[1]["data"]["target"], torch.tensor([[2.0]]))


def test_composed_package_round_trip(tmp_path):
    composition = two_expert_package("frozen", context_init_std=0)
    path = composition.save(tmp_path / "stack")

    loaded = PackagedModel.load(path)
    outputs = loaded.model({name: torch.randn(*shape) for name, shape in loaded.model.input_spec()[0].items()})

    assert set(outputs) == {"source", "target"}


@pytest.fixture
def cross_cohort_composition(tmp_path):
    packaged = two_expert_package("frozen", context_init_std=0)
    for output in packaged.output_contract["tasks"].values():
        output.update(default=output["classes"][0], percentage=0.5, soft_boundaries=False)
    manifest = tmp_path / "files.yml"
    manifest.write_text(yaml.safe_dump({"files": [str(DATA / "signals_01.edf")]}))
    reference = {"name": "sleepwalker.datasets.SyntheticDataset.SyntheticDataset", "channels": [], "sample_frequency": 1, "offset_left": "0s", "offset_right": "4s", "stride": "4s", "resample_type": "nearest", "annotation_labels": ['on', 'yes'], "prepare_events": {"name": "sleepwalker.training.callbacks.map_events", "mapping": {'wake': 'on', 'n1': 'yes', 'n2': 'on', 'n3': 'yes', 'rem': 'on'}}}
    specs = {task: {**reference, "sample_frequency": 10, "channels": [{'logical_name': task, 'physical_names': ['EEG'], 'read_mode': 'physical', 'preprocessors': [{'name': 'sleepwalker.datasets.normalizer.ConvertUnit.ConvertUnit', 'target': 'uV'}]}]} for task in ("source", "target")}
    entry = {"label": "external", "files": str(manifest), "reference": reference, "datasets": specs}
    return packaged, entry


def test_external_experts_use_yaml_preprocessing_and_keep_packaged_weights(cross_cohort_composition):
    packaged, entry = cross_cohort_composition
    before = {name: value.clone() for name, value in packaged.model.state_dict().items()}
    # A different alias in each expert must survive without modifying the package.
    entry["datasets"]["source"]["channels"][0]["physical_names"] = ["new-source"]
    entry["datasets"]["target"]["channels"][0]["physical_names"] = ["new-target"]

    dataset, patients, _ = prepare_dataset(packaged, entry)

    assert patients == [str(DATA / "signals_01.edf")]
    expected = [ChannelConfig('source', ['new-source'], preprocessors=[ConvertUnit('uV')])]
    assert dataset.datasets["source"].channels[0].logical_name == expected[0].logical_name
    assert dataset.datasets["source"].channels[0].physical_names == expected[0].physical_names
    expected = [ChannelConfig('target', ['new-target'], preprocessors=[ConvertUnit('uV')])]
    assert dataset.datasets["target"].channels[0].logical_name == expected[0].logical_name
    assert dataset.datasets["target"].channels[0].physical_names == expected[0].physical_names
    assert dataset.datasets["source"].channels[0].preprocessors[0].target == "uV"
    assert dataset.input_spec() == packaged.dataset.input_spec()
    assert packaged.dataset.datasets["source"].channels[0].physical_names == ["EEG"]
    assert all(torch.equal(value, before[name]) for name, value in packaged.model.state_dict().items())


@pytest.mark.parametrize("invalid", ["missing", "extra", "logical-order", "both", "incomplete", "reference"])
def test_external_expert_specs_fail_before_initialization(cross_cohort_composition, invalid):
    packaged, entry = cross_cohort_composition
    if invalid == "missing":
        entry["datasets"].pop("source")
    elif invalid == "extra":
        entry["datasets"]["unknown"] = entry["datasets"]["source"]
    elif invalid == "logical-order":
        entry["datasets"]["source"]["channels"][0]["logical_name"] = "target"
    elif invalid == "incomplete":
        entry["datasets"]["source"].pop("sample_frequency")
    elif invalid == "reference":
        entry.pop("reference")
    else:
        entry["dataset"] = entry["reference"]
    with pytest.raises(ValueError):
        prepare_dataset(packaged, entry)


def test_complete_joint_dataset_initializes_and_predicts(cross_cohort_composition):
    packaged, entry = cross_cohort_composition
    dataset, patients, _ = prepare_dataset(packaged, entry)
    dataset.initialize(patients, num_workers=0, strict=True)
    predictions = packaged.predict_dataset(dataset, batch_size=2, num_workers=0, progress=False, edf_cache_patients=0)
    assert set(predictions["task"]) == {"source", "target"}
    assert predictions["valid"].all()


def test_composition_cli_checkpoint_retains_inputs_without_reloading_expert_packages(tmp_path, monkeypatch):
    original = two_expert_package("joint")
    paths = {}
    for name, expert in original.model.experts.items():
        paths[name] = str(package(name, expert, span="4s").save(tmp_path / name))
    outputs = original.output_contract["tasks"]
    task_config = {name: {'classes': spec['classes'], 'sequence_len': 4, 'step': '1s', 'offset': '0s', 'default': spec['classes'][0], 'loss_function': 'torch.nn.functional.cross_entropy'} for name, spec in outputs.items()}
    config = {
        "output_contract": {"type": "multitask", "tasks": outputs},
        "data": {"name": "sleepwalker.datasets.UnlabelledDataset.UnlabelledDataset", "channels": [], "sample_frequency": 1, "offset_left": "0s", "offset_right": "4s", "stride": "4s", "files": {}},
        "model": {"name": "sleepwalker.deployment.composition.compose_experts", "packages": paths, "regime": "joint"},
        "trainer": {"name": "sleepwalker.trainer.MultiLabelTrainer.MultiLabelTrainer", "task_losses": {name: {"loss_function": "torch.nn.functional.cross_entropy"} for name in outputs}, "epochs": 1, "device": "cpu", "optimizer": {"name": "torch.optim.Adam", "lr": 0.001}},
        "run": {"experiment_name": "stack", "batch_size": 2, "n_samples": 2, "num_workers_dataloader": 0},
    }
    templates = []

    def initialize(config, dry_run=False, fold=None, input_template=None):
        templates.append(input_template)
        return [input_template.clone()], [], []

    monkeypatch.setattr(train_tool, "initialize_datasets", initialize)
    cfg = train_tool.runcfg_from_dict(config)
    assert isinstance(cfg.model, ProbabilityCompositionModel)
    assert cfg.deployment_dataset.input_offsets == original.dataset.input_offsets
    metadata = {"config": config, "input_template": cfg.deployment_dataset.to_unlabelled()}
    cfg.trainer.optimizer = cfg.trainer.optimizer_fn(cfg.model)
    cfg.trainer.steps_per_epoch = 1
    cfg.trainer.scheduler_per_batch = False
    checkpoint = tmp_path / "run" / "1" / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True)
    cfg.trainer.save_checkpoint(checkpoint, cfg.model, metadata=metadata)

    def refuse(*args, **kwargs):
        raise AssertionError("Resume attempted to reload or rebuild an expert.")

    monkeypatch.setattr(train_tool, "build_component", refuse)
    resumed = train_tool.runcfg_from_checkpoint(checkpoint)
    assert templates[-1].input_offsets == original.dataset.input_offsets
    values = {name: torch.randn(*shape) for name, shape in cfg.model.input_spec()[0].items()}
    for name, expected in cfg.model(values).items():
        torch.testing.assert_close(resumed.model(values)[name], expected)


def test_paired_package_rejects_changed_offsets_even_with_matching_shapes():
    composition = two_expert_package("frozen")
    wrong = composition.dataset.clone()
    wrong.input_offsets["source"] = [1_000_000_000]
    assert wrong.input_spec() == composition.dataset.input_spec()
    with pytest.raises(ValueError, match="native input offsets"):
        composition.assert_compatible(wrong)


def test_composition_schedules_expert_anchors_with_different_left_extents():
    packages = {name: package(name, SpanExpert(40, ["off", "on"], 4), span="4s") for name in ["a", "b"]}
    for expert in packages.values():
        expert.dataset.offset_left = pd.Timedelta("0.5s")
        expert.dataset.offset_right = pd.Timedelta("3.5s")
    base = UnlabelledDataset(channels=[], sample_frequency=1, offset_left="1s", offset_right="3s", stride="4s")
    outputs = {name: output(["off", "on"], 4, "1s") for name in packages}
    composition = compose_experts(take_ownership=True, packages=packages, dataset=base, regime="frozen", output_contract={"type": "multitask", "tasks": outputs})
    assert composition.dataset.input_offsets == {"a": [-500_000_000], "b": [-500_000_000]}
