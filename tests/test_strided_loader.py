import pytest

from sleepwalker.training.loader import build_loader


@pytest.mark.parametrize(("n_samples", "stride", "expected"), [(None, 10, [0, 10, 20]), (2, 10, [0, 10]), (5, 1, [0, 1, 2, 3, 4])])
def test_sequential_sampling_takes_every_stride_th_index(n_samples, stride, expected):
    loader = build_loader(range(25), batch_size=4, num_workers=0, n_samples=n_samples, collate_fn=list, sampling="sequential", seed=17, stride=stride)
    assert list(loader.sampler) == expected
