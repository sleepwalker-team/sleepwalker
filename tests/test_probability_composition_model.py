import pandas as pd
import torch

from sleepwalker.datasets.Basedataset import ChannelConfig
from sleepwalker.datasets.UnlabelledDataset import UnlabelledDataset
from sleepwalker.deployment import PackagedModel
from sleepwalker.deployment.composition import compose_experts
from sleepwalker.models.BaseModel import BaseModel, ClassifierModel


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


def test_composed_package_round_trip(tmp_path):
    composition = two_expert_package("frozen", context_init_std=0)
    path = composition.save(tmp_path / "stack")

    loaded = PackagedModel.load(path)
    outputs = loaded.model({name: torch.randn(*shape) for name, shape in loaded.model.input_spec()[0].items()})

    assert set(outputs) == {"source", "target"}


def test_composition_shares_anchors_between_different_left_extents():
    packages = {name: package(name, SpanExpert(40, ["off", "on"], 4), span="4s") for name in ["a", "b"]}
    for expert in packages.values():
        expert.dataset.offset_left = pd.Timedelta("0.5s")
        expert.dataset.offset_right = pd.Timedelta("3.5s")
    base = UnlabelledDataset(channels=[], sample_frequency=1, offset_left="1s", offset_right="3s", stride="4s")
    outputs = {name: output(["off", "on"], 4, "1s") for name in packages}
    composition = compose_experts(take_ownership=True, packages=packages, dataset=base, regime="frozen", output_contract={"type": "multitask", "tasks": outputs})
    assert composition.dataset.input_offsets == {"a": [0], "b": [0]}


def test_composition_feeds_the_window_belonging_to_an_offset_prediction():
    packages = {name: package(name, SpanExpert(40, ["off", "on"], 4), span="4s", offset="1s") for name in ["a", "b"]}
    base = UnlabelledDataset(channels=[], sample_frequency=1, offset_right="5s", stride="4s")
    outputs = {name: output(["off", "on"], 4, "1s", offset="1s") for name in packages}
    composition = compose_experts(take_ownership=True, packages=packages, dataset=base, regime="frozen", output_contract={"type": "multitask", "tasks": outputs})
    assert composition.dataset.input_offsets == {"a": [0], "b": [0]}
