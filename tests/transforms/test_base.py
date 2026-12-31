import copy
from typing import Any, Callable, Tuple
from unittest.mock import MagicMock, sentinel

import pytest
import torch

import torch_pointcloud.transforms as T


def test_compose_applies_transforms_in_order() -> None:
    t1 = MagicMock()
    t2 = MagicMock()
    t1.return_value = sentinel.after_t1
    t2.return_value = sentinel.after_t2

    compose = T.Compose([t1, t2])
    result = compose(sentinel.data)

    t1.assert_called_once_with(sentinel.data)
    t2.assert_called_once_with(sentinel.after_t1)
    assert result is sentinel.after_t2


def test_compose_single_transform() -> None:
    t1 = MagicMock()
    t1.return_value = sentinel.result

    compose = T.Compose([t1])
    result = compose(sentinel.data)

    t1.assert_called_once_with(sentinel.data)
    assert result is sentinel.result


def test_compose_with_list_input() -> None:
    t1 = MagicMock(side_effect=lambda x: x * 2)
    compose = T.Compose([t1])

    data = [torch.tensor([1.0]), torch.tensor([2.0])]
    _ = compose(data)

    assert t1.call_count == 2


def test_compose_repr() -> None:
    t1 = T.Abs(keys="pos")
    t2 = T.Rescale(keys="pos", eps=1e-6)
    compose = T.Compose([t1, t2])
    repr_str = repr(compose)
    assert "Compose" in repr_str
    assert "Abs" in repr_str
    assert "Rescale" in repr_str


def test_compose_empty_is_passthrough() -> None:
    data = {"pos": torch.tensor([1.0, 2.0])}
    result = T.Compose([])(data)
    assert result is data


def test_compose_propagates_exceptions() -> None:
    boom = MagicMock(side_effect=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        T.Compose([boom])({"pos": torch.zeros(3)})


def test_compose_over_list_applies_per_item() -> None:
    items = [{"x": torch.tensor([-1.0])}, {"x": torch.tensor([-2.0])}]
    out = T.Compose([T.Abs(keys=["x"])])(items)
    assert torch.equal(out[0]["x"], torch.tensor([1.0]))
    assert torch.equal(out[1]["x"], torch.tensor([2.0]))


@pytest.mark.parametrize(
    "transform",
    [
        T.Abs(keys=["absent"], allow_missing_keys=True),
        T.Rescale(keys=["absent"], allow_missing_keys=True),
        T.Shift(keys=["absent"], method="bbox", allow_missing_keys=True),
        T.Scale(keys=["absent"], scale=2.0, allow_missing_keys=True),
        T.Divide(keys=["absent"], divisor=2.0, allow_missing_keys=True),
        T.ToFloat(keys=["absent"], allow_missing_keys=True),
        T.RenameItems(keys=["absent"], dst_keys=["new"], allow_missing_keys=True),
        T.CopyItems(keys=["absent"], dst_keys=["new"], allow_missing_keys=True),
        T.KeepItems(keys=["pos"], allow_missing_keys=True),
        T.Cat(keys=["absent"], dst_key="feat", allow_missing_keys=True),
    ],
    ids=lambda t: type(t).__name__,
)
def test_allow_missing_keys_true_is_noop(transform: T.DictTransform) -> None:
    data = {"pos": torch.randn(5, 3)}
    out = transform(data)
    # Either pass-through (most) or filter to existing keys (KeepItems)
    if isinstance(transform, T.KeepItems):
        assert set(out.keys()) == {"pos"}
    else:
        assert "absent" not in out


@pytest.mark.parametrize(
    "transform",
    [
        T.Abs(keys=["absent"]),
        T.Rescale(keys=["absent"]),
        T.Shift(keys=["absent"], method="bbox"),
        T.Scale(keys=["absent"], scale=2.0),
        T.ToFloat(keys=["absent"]),
        T.FarthestPointSample(pos_key="absent", num_samples=2),
        T.RemoveNearOrigin(pos_key="absent"),
        T.SphereCrop(pos_key="absent", radius=1.0),
        T.Voxelize(pos_key="absent", pos_reduce="mean", size=0.1),
        T.DivisiblePad(num_samples=4, ref_key="absent"),
        T.InstanceToBox(instance_key="absent"),
        T.Cat(keys=["absent"], dst_key="feat"),
    ],
    ids=lambda t: type(t).__name__,
)
def test_allow_missing_keys_false_raises(transform: T.DictTransform) -> None:
    with pytest.raises(KeyError, match="absent"):
        transform({"pos": torch.randn(5, 3)})


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(T.RemoveNearOrigin("absent", allow_missing_keys=True), id="RemoveNearOrigin"),
        pytest.param(T.FarthestPointSample("absent", num_samples=2, allow_missing_keys=True), id="FarthestPointSample"),
        pytest.param(T.SphereCrop("absent", radius=1.0, allow_missing_keys=True), id="SphereCrop"),
        pytest.param(T.RandomPlaneCrop("absent", ratio=0.5, allow_missing_keys=True), id="RandomPlaneCrop"),
        pytest.param(T.RandomBlockCrop("absent", allow_missing_keys=True), id="RandomBlockCrop"),
        pytest.param(T.Voxelize("absent", "mean", size=0.1, allow_missing_keys=True), id="Voxelize"),
    ],
)
def test_required_key_raises_even_when_missing_keys_are_allowed(transform: T.DictTransform) -> None:
    with pytest.raises(KeyError, match="absent"):
        transform({"pos": torch.randn(5, 3), "segment": torch.zeros(5, dtype=torch.long)})


def test_transforms_do_not_mutate_input_dict(sample_scene: dict) -> None:
    original = copy.copy(sample_scene)
    for transform in [
        T.Abs(keys=["pos"]),
        T.Rescale(keys=["pos"]),
        T.Shift(keys=["pos"], method="bbox"),
        T.Shift(keys=["pos"], method="bbox", axes=[0, 1]),
        T.Shift(keys=["pos"], method="min", axes=[2]),
        T.AxisMinOffset(keys=["pos"], axis=2, dst_keys=["h"]),
    ]:
        _ = transform(sample_scene)
        assert set(sample_scene.keys()) == set(original.keys())
        for k in original:
            assert sample_scene[k] is original[k], f"{type(transform).__name__} replaced key {k!r}"


@pytest.mark.parametrize("p", [-0.1, 1.5])
@pytest.mark.parametrize(
    "make_transform",
    [
        pytest.param(lambda p: T.RandomRotate(keys="pos", p=p), id="RandomRotate"),
        pytest.param(lambda p: T.RandomScale(keys="pos", p=p), id="RandomScale"),
        pytest.param(lambda p: T.RandomFlip(keys="pos", p=p), id="RandomFlip"),
        pytest.param(lambda p: T.RandomJitter(keys="pos", p=p), id="RandomJitter"),
        pytest.param(lambda p: T.RandomTranslate(keys="pos", p=p), id="RandomTranslate"),
        pytest.param(lambda p: T.RandomDropout(keys="pos", p=p), id="RandomDropout"),
        pytest.param(lambda p: T.RandomColorJitter(keys="color", p=p), id="RandomColorJitter"),
        pytest.param(lambda p: T.RandomColorDrop(keys="color", p=p), id="RandomColorDrop"),
        pytest.param(lambda p: T.RandomColorGrayScale(keys="color", p=p), id="RandomColorGrayScale"),
        pytest.param(lambda p: T.RandomColorAutoContrast(keys="color", p=p), id="RandomColorAutoContrast"),
        pytest.param(lambda p: T.SphereCrop(pos_key="pos", radius=1.0, p=p), id="SphereCrop"),
        pytest.param(lambda p: T.ShufflePoint(keys="pos", p=p), id="ShufflePoint"),
        pytest.param(lambda p: T.RandomRotateChoice(keys="pos", angles=[90.0], p=p), id="RandomRotateChoice"),
        pytest.param(lambda p: T.RandomColorShift(keys="color", p=p), id="RandomColorShift"),
        pytest.param(lambda p: T.RandomElasticDistortion(keys="pos", p=p), id="RandomElasticDistortion"),
        pytest.param(lambda p: T.Mix3D(keys="pos", p=p), id="Mix3D"),
        pytest.param(lambda p: T.LaserMix(keys="pos", num_areas=(3,), pitch_range=(-25.0, 3.0), p=p), id="LaserMix"),
        pytest.param(lambda p: T.PolarMix(keys="pos", instance_classes=(1,), p=p), id="PolarMix"),
    ],
)
def test_random_transform_out_of_range_p_raises(make_transform: Callable[[float], T.Transform], p: float) -> None:
    with pytest.raises(ValueError, match=r"p must be in \[0, 1\]"):
        make_transform(p)


def test_compose_allow_missing_keys_overrides_its_children() -> None:
    compose = T.Compose([T.Abs(keys=["absent"])], allow_missing_keys=True)
    assert compose({"pos": torch.randn(5, 3)})["pos"].shape == (5, 3)


def test_compose_allow_missing_keys_leaves_the_given_children_as_built() -> None:
    child = T.Abs(keys=["absent"])
    T.Compose([child], allow_missing_keys=True)
    assert child.allow_missing_keys is False
    with pytest.raises(KeyError, match="absent"):
        child({"pos": torch.randn(5, 3)})


def test_compose_allow_missing_keys_overrides_a_nested_compose_without_changing_it() -> None:
    child = T.Abs(keys=["absent"])
    inner = T.Compose([child])
    outer = T.Compose([inner], allow_missing_keys=True)
    assert outer({"pos": torch.randn(5, 3)})["pos"].shape == (5, 3)
    assert inner.allow_missing_keys is None
    with pytest.raises(KeyError, match="absent"):
        inner({"pos": torch.randn(5, 3)})

    outer.allow_missing_keys = False
    with pytest.raises(KeyError, match="absent"):
        outer({"pos": torch.randn(5, 3)})


def test_compose_allow_missing_keys_assigned_later_leaves_the_given_children_as_built() -> None:
    child = T.Abs(keys=["absent"])
    compose = T.Compose([child])
    compose.allow_missing_keys = True
    assert compose({"pos": torch.randn(5, 3)})["pos"].shape == (5, 3)
    assert child.allow_missing_keys is False


def test_compose_allow_missing_keys_keeps_the_seed_of_its_children() -> None:
    expected = T.RandomJitter(keys="pos", seed=0)({"pos": torch.zeros(8, 3)})["pos"]

    pipeline = T.Compose([T.RandomJitter(keys="pos", seed=0)], allow_missing_keys=True)
    assert torch.equal(pipeline({"pos": torch.zeros(8, 3)})["pos"], expected)

    pipeline.set_random_state(seed=3)
    first = pipeline({"pos": torch.zeros(8, 3)})["pos"]
    pipeline.set_random_state(seed=3)
    assert torch.equal(pipeline({"pos": torch.zeros(8, 3)})["pos"], first)


def test_compose_allow_missing_keys_none_leaves_children() -> None:
    lenient = T.Abs(keys=["absent"], allow_missing_keys=True)
    strict = T.Abs(keys=["absent"])
    compose = T.Compose([lenient, strict])
    assert compose.allow_missing_keys is None
    assert lenient.allow_missing_keys is True
    assert strict.allow_missing_keys is False


def test_compose_allow_missing_keys_skips_non_dict_transforms() -> None:
    class Plain(T.Transform):
        def transform(self, data: Any) -> Any:
            return data

    plain = Plain()
    T.Compose([plain], allow_missing_keys=True)
    assert not hasattr(plain, "allow_missing_keys")


@pytest.mark.parametrize(
    "transform,key,shape",
    [
        pytest.param(T.DivisiblePad(num_samples=4), "pos", (8, 3), id="DivisiblePad"),
        pytest.param(T.InstanceToBox(), "box", (1, 7), id="InstanceToBox"),
    ],
)
def test_compose_allow_missing_keys_runs_a_transform_without_the_argument(
    transform: T.DictTransform, key: str, shape: Tuple[int, ...]
) -> None:
    compose = T.Compose([T.Abs(keys=["absent"]), transform], allow_missing_keys=True)
    labels = torch.zeros(5, dtype=torch.long)
    out = compose({"pos": torch.randn(5, 3), "instance": labels, "segment": labels})
    assert out[key].shape == shape
    with pytest.raises(KeyError, match="requires 'pos'"):
        compose({"instance": labels, "segment": labels})


def test_set_random_state_replays_the_stream() -> None:
    jitter = T.RandomJitter(keys="pos", sigma=1.0, clip=None, seed=0)
    first = jitter({"pos": torch.zeros(8, 3)})["pos"]
    jitter.set_random_state(seed=0)
    assert torch.equal(jitter({"pos": torch.zeros(8, 3)})["pos"], first)


def test_set_random_state_shares_a_given_generator() -> None:
    generator = torch.Generator().manual_seed(0)
    jitter = T.RandomJitter(keys="pos", sigma=1.0, clip=None).set_random_state(state=generator)
    assert jitter.R is generator


def test_set_random_state_rejects_seed_and_state() -> None:
    with pytest.raises(ValueError, match="not both"):
        T.RandomJitter(keys="pos").set_random_state(seed=0, state=torch.Generator())


def test_compose_set_random_state_seeds_random_children() -> None:
    jitter = T.RandomJitter(keys="pos", sigma=1.0, clip=None)
    pipeline = T.Compose([jitter, T.Scale(keys="pos", scale=2.0)])
    pipeline.set_random_state(seed=3)
    first = pipeline({"pos": torch.zeros(8, 3)})["pos"]
    assert jitter.R is not None

    pipeline.set_random_state(seed=3)
    assert torch.equal(pipeline({"pos": torch.zeros(8, 3)})["pos"], first)

    pipeline.set_random_state()
    assert jitter.R is None


def test_random_apply_gates_its_pipeline() -> None:
    data = {"pos": torch.ones(4, 3), "normal": torch.ones(4, 3)}
    always = T.RandomApply([T.Scale(keys="normal", scale=0.0)], p=1.0)
    out = always(data)
    assert torch.equal(out["normal"], torch.zeros(4, 3)) and torch.equal(out["pos"], data["pos"])
    never = T.RandomApply([T.Scale(keys="normal", scale=0.0)], p=0.0)
    assert torch.equal(never(data)["normal"], data["normal"])
    # one seeded stream gates the pipeline and seeds its random children, so a seed replays the draws
    gated = T.RandomApply([T.RandomJitter(keys="pos", sigma=0.1)], p=0.5, seed=0)
    first = [gated(data)["pos"] for _ in range(20)]
    gated.set_random_state(seed=0)
    second = [gated(data)["pos"] for _ in range(20)]
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert any(not torch.equal(a, data["pos"]) for a in first) and any(torch.equal(a, data["pos"]) for a in first)
    assert "p=0.5" in repr(gated)
    with pytest.raises(ValueError, match="p must be"):
        T.RandomApply([], p=1.5)


def test_random_apply_without_seed_keeps_the_seed_of_its_transforms() -> None:
    jitter = T.RandomJitter(keys="pos", seed=0)
    expected = T.RandomJitter(keys="pos", seed=0)({"pos": torch.zeros(8, 3)})["pos"]

    gated = T.RandomApply([jitter], p=1.0)
    assert jitter.R is not None
    assert torch.equal(gated({"pos": torch.zeros(8, 3)})["pos"], expected)
