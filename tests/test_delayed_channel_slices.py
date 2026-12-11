"""Configurable channel geometry, scaling and composition independent of DRIVEN."""

import cloudpickle
import torch

from sleepwalker.config import build_value
from sleepwalker.models.preprocessors.DelayedChannelSlices import DelayedChannelSlices
from sleepwalker.models.preprocessors.ScaleChannels import ScaleChannels


def test_arbitrary_channels_order_and_repeated_slices_without_implicit_scaling():
    data = torch.arange(2 * 7 * 4, dtype=torch.float64).reshape(2, 7, 4)
    step = DelayedChannelSlices(sampling_frequency=2, window_duration=2, slices=[(3, 1), (0, 0), (3, 1), (2, .5)])
    expected = torch.stack([data[:, 2:6, 3], data[:, :4, 0], data[:, 2:6, 3], data[:, 1:5, 2]], dim=-1)
    torch.testing.assert_close(step(data), expected)
    assert step.required_samples == 6
    assert step(data).dtype == data.dtype
    assert step(data).device == data.device


def test_scale_channels_multiple_amounts_explicit_clipping_and_input_immutability():
    data = torch.tensor([[[10., 50., 20., 500.], [20., 150., 40., 900.]]], dtype=torch.float64)
    before = data.clone()
    scale = ScaleChannels(scales={0: -2, 1: .01, 3: .001}, clip={1: [0, 1], 2: [0, 25]})
    expected = torch.tensor([[[-20., .5, 20., .5], [-40., 1., 25., .9]]], dtype=torch.float64)
    torch.testing.assert_close(scale(data), expected)
    torch.testing.assert_close(data, before)
    assert scale(data).dtype == data.dtype
    assert scale(data).device == data.device
    torch.testing.assert_close(ScaleChannels(scales={1: .01})(data)[..., 1], data[..., 1] * .01)
    torch.testing.assert_close(ScaleChannels(scales={}, clip={2: [0, 25]})(data)[..., 0], data[..., 0])


def test_yaml_construction_warmup_serialization_and_gradient_composition():
    steps = build_value([
        {"name": "sleepwalker.models.preprocessors.ScaleChannels.ScaleChannels", "scales": {2: .01}, "clip": {2: [0, 1]}},
        {"name": "sleepwalker.models.preprocessors.DelayedChannelSlices.DelayedChannelSlices", "sampling_frequency": 1, "window_duration": 2, "slices": [[2, 1], [0, 0]]},
    ])
    data = torch.tensor([[[1., 9., 30.], [2., 9., 50.], [3., 9., 80.]]], requires_grad=True)
    pipeline = torch.nn.Sequential(*steps)
    for step in steps:
        assert not step.requires_warmup()
        step.update(data)
    expected = torch.tensor([[[.5, 1.], [.8, 2.]]])
    torch.testing.assert_close(pipeline(data), expected)
    restored = cloudpickle.loads(cloudpickle.dumps(pipeline))
    torch.testing.assert_close(restored(data), expected)
    pipeline(data).sum().backward()
    torch.testing.assert_close(data.grad, torch.tensor([[[1., 0., 0.], [1., 0., .01], [0., 0., .01]]]))
