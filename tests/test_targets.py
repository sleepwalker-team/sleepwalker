import pandas as pd
import pytest
import torch

from sleepwalker.trainer.utils.targets import prepare_target


def make_target(columns: dict[str, list[float]], freq: str = "30s") -> pd.DataFrame:
    periods = len(next(iter(columns.values()))) if len(columns) > 0 else 4
    index = pd.date_range("2020-01-01", periods=periods, freq=freq)
    return pd.DataFrame(columns, index=index)


ANCHOR = pd.Timestamp("2020-01-01")


def prepare(target, target_extra=None, *, sequence_len=1, **spec):
    """Label one whole window starting at its anchor."""
    step = len(target) * pd.to_timedelta(target.index.freq).as_unit("ns") / sequence_len
    contract = {"type": "single-head-multiclass", "sequence_len": sequence_len, "step": step, "offset": "0s", **spec}
    return prepare_target(target, target_extra, time=ANCHOR, output_contract=contract)


def test_prepare_target_uses_fallback_when_positive_column_is_absent():
    target = make_target({"noisy": [0.0, 0.0, 0.0, 0.0]})

    item = prepare(
        target,
        classes=["clean", "noisy"],
    )

    assert torch.equal(item["target"], torch.tensor([[1.0, 0.0]]))


def test_prepare_target_builds_independent_target_extra():
    target = make_target(
        {
            "desaturation": [0.0, 0.0, 0.0, 0.0],
            "n2": [1.0, 1.0, 1.0, 1.0],
        }
    )
    target_extra = make_target({"desaturation": [1.0, 1.0, 0.0, 0.0]})

    item = prepare(
        target,
        target_extra=target_extra,
        classes=["desaturation", "no desaturation"],
        filters=[{"columns": ["n1", "n2", "n3", "rem"], "percentage": 0.5, "mode": "min"}],
    )

    assert torch.equal(item["target"], torch.tensor([[0.0, 1.0]]))
    assert torch.equal(item["target_extra"], torch.tensor([[1.0, 0.0]]))


def test_prepare_target_rejects_filter_columns():
    target = make_target(
        {
            "supine": [1.0, 1.0, 1.0, 1.0],
            "movement": [0.0, 1.0, 0.0, 0.0],
        }
    )

    item = prepare(
        target,
        classes=["supine", "left", "right", "prone", "upright"],
        filters=[{"columns": ["unknown", "movement"], "percentage": 0.0, "mode": "max"}],
    )

    assert item is None


def test_prepare_target_ignores_ambiguous_target_extra():
    target = make_target({"supine": [1.0, 1.0, 1.0, 1.0]})
    target_extra = make_target(
        {
            "supine": [1.0, 1.0, 0.0, 0.0],
            "left": [1.0, 1.0, 0.0, 0.0],
        }
    )

    item = prepare(
        target,
        target_extra=target_extra,
        classes=["supine", "left", "right", "prone", "upright"],
    )

    assert torch.equal(item["target"], torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]]))
    assert "target_extra" not in item


def test_prepare_target_builds_contiguous_sequence_steps():
    target = make_target({"event": [1.0, 1.0, 0.0, 0.0]}, freq="1s")

    item = prepare(
        target,
        classes=["event", "no event"],
        sequence_len=2,
    )

    assert torch.equal(item["target"], torch.tensor([[1.0, 0.0], [0.0, 1.0]]))


def test_prepare_target_rejects_unaligned_sequence_length():
    target = make_target({"event": [1.0, 0.0, 0.0]}, freq="1s")

    with pytest.raises(ValueError, match="not divisible"):
        prepare(target, classes=["event", "no event"], sequence_len=2)


def test_prepare_target_softens_boundaries_from_temporal_coverage():
    target = make_target({"event": [1.0, 0.0, 0.0, 0.0]}, freq="1s")
    item = prepare(
        target,
        classes=["event", "no event"],
        sequence_len=2,
        soft_boundaries=True,
    )

    assert torch.allclose(item["target"], torch.tensor([[0.5, 0.5], [0.0, 1.0]]))


def test_prepare_target_soft_boundaries_distribute_multiple_events_and_fallback():
    target = make_target(
        {
            "apnea": [1.0, 0.0, 0.0, 0.0],
            "hypopnea": [0.0, 1.0, 0.0, 0.0],
        },
        freq="1s",
    )
    item = prepare(
        target,
        classes=["apnea", "hypopnea", "regular breathing"],
        soft_boundaries=True,
    )

    assert torch.allclose(item["target"], torch.tensor([[0.25, 0.25, 0.5]]))


def test_prepare_target_soft_boundaries_reject_overlapping_classes():
    target = make_target(
        {
            "apnea": [1.0, 0.0],
            "hypopnea": [1.0, 0.0],
        },
        freq="1s",
    )

    item = prepare(
        target,
        classes=["apnea", "hypopnea", "regular breathing"],
        soft_boundaries=True,
    )

    assert item is None


def test_prepare_target_builds_per_step_mask():
    target = make_target(
        {
            "event": [1.0, 0.0, 0.0, 0.0],
            "sleep": [1.0, 1.0, 0.0, 0.0],
        },
        freq="1s",
    )
    item = prepare(
        target,
        classes=["event", "no event"],
        sequence_len=2,
        soft_boundaries=True,
        step_mask={"columns": ["sleep"], "percentage": 0.5},
    )

    assert torch.equal(item["target_mask"], torch.tensor([True, False]))


def test_prepare_target_rejects_invalid_step_mask():
    target = make_target({"event": [1.0, 0.0]}, freq="1s")

    with pytest.raises(ValueError, match="step_mask.percentage"):
        prepare(target, classes=["event", "no event"], step_mask={"columns": ["sleep"], "percentage": 1.1})


def test_prepare_target_rejects_min_filter_when_sleep_is_missing():
    target = make_target({"desaturation": [0.0, 0.0, 0.0, 0.0]})

    item = prepare(
        target,
        classes=["desaturation", "no desaturation"],
        filters=[{"columns": ["n1", "n2", "n3", "rem"], "percentage": 0.5, "mode": "min"}],
    )

    assert item is None


def contract(**spec):
    return {"type": "single-head-multiclass", "classes": ["a", "b"], "sequence_len": 2, "step": "1s", "offset": "0s", **spec}


def test_offset_counts_from_the_anchor_and_ignores_left_context():
    labels = {"a": [0, 0, 1, 1, 0], "b": [1, 1, 0, 0, 1]}
    with_context = pd.DataFrame(labels, index=pd.date_range(ANCHOR - pd.Timedelta("2s"), periods=5, freq="1s"))
    without_context = with_context.loc[ANCHOR:].asfreq("1s")
    for target in (with_context, without_context):
        item = prepare_target(target, time=ANCHOR, output_contract=contract())
        assert torch.equal(item["target"], torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    before = prepare_target(with_context, time=ANCHOR, output_contract=contract(offset="-2s"))
    assert torch.equal(before["target"], torch.tensor([[0.0, 1.0], [0.0, 1.0]]))


@pytest.mark.parametrize("start", ["1s", "-1s"])
@pytest.mark.parametrize("multitask", [False, True])
def test_outputs_without_complete_annotations_are_rejected_or_masked(start, multitask):
    """Missing annotations at a recording boundary must never shift labels."""
    spec = contract()
    output_contract = {"type": "multitask", "tasks": {"task": spec}} if multitask else spec
    target = pd.DataFrame({"a": [1, 1], "b": [0, 0]}, index=pd.date_range(ANCHOR + pd.Timedelta(start), periods=2, freq="1s"))
    assert prepare_target(target, time=ANCHOR, output_contract=output_contract) is None
    item = prepare_target(target, time=ANCHOR, output_contract=output_contract, annotation_labels=["a"], allow_invalid=True)
    assert not item["target_mask"].any() and not item["target"].any() and not item["annotation"].any()


def test_labels_outside_the_signal_window_are_a_configuration_error():
    target = make_target({"a": [1, 1], "b": [0, 0]}, freq="1s")
    with pytest.raises(ValueError, match="outside the signal window"):
        prepare_target(target, time=ANCHOR, output_contract=contract(sequence_len=3), window_start=ANCHOR, window_end=ANCHOR + pd.Timedelta("2s"))


def test_multitask_configuration_errors_are_not_silently_rejected():
    target = make_target({"a": [1, 1, 1], "b": [0, 0, 0]}, freq="1s")
    tasks = {"task": contract(step="1.5s")}
    with pytest.raises(ValueError, match="not divisible"):
        prepare_target(target, time=ANCHOR, output_contract={"type": "multitask", "tasks": tasks})
