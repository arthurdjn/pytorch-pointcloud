import math
from typing import Any, Union
from unittest.mock import Mock, patch

import pytest
import torch
from scipy.spatial.transform import Rotation

import torch_pointcloud.transforms as T
import torch_pointcloud.transforms.functional as F
from torch_pointcloud.ops.geometry import transform_points


def test_random_rotate_pos_and_normal_share_rotation() -> None:
    """Same R should be applied to every key listed."""
    pos = torch.tensor([[1.0, 0.0, 0.0]])
    normal = torch.tensor([[1.0, 0.0, 0.0]])
    out = T.RandomRotate(keys=("pos", "normal"), angle_range=(90, 90), axis=2, seed=0)(
        {"pos": pos.clone(), "normal": normal.clone()}
    )
    # 90deg around z: (1, 0, 0) -> (0, 1, 0)
    assert torch.allclose(out["pos"], out["normal"], atol=1e-4)
    assert torch.allclose(out["pos"], torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-4)


def test_random_rotate_p_zero_is_noop() -> None:
    pos = torch.tensor([[1.0, 0.0, 0.0]])
    out = T.RandomRotate(keys="pos", p=0.0)({"pos": pos.clone()})
    assert torch.equal(out["pos"], pos)


def test_random_linear_jitter_applies_one_matrix_to_every_key() -> None:
    pos = torch.randn(50, 3)
    out = T.RandomLinearJitter(keys=("pos", "pos_copy"), sigma=0.1, seed=0)({"pos": pos, "pos_copy": pos.clone()})
    matrix = torch.linalg.lstsq(pos, out["pos"]).solution
    torch.testing.assert_close(out["pos"], out["pos_copy"])
    torch.testing.assert_close(pos @ matrix, out["pos"])
    assert not torch.allclose(matrix, torch.eye(3))
    assert (matrix - torch.eye(3)).abs().max() < 0.6


def test_random_linear_jitter_perturbs_the_identity_by_sigma() -> None:
    r"""The matrix is $I + \sigma E$ with $E$ the standard normal draw that follows the probability draw."""
    transform = T.RandomLinearJitter(keys="pos", sigma=0.5, seed=0)
    assert transform.R is not None
    generator = torch.Generator()
    generator.set_state(transform.R.get_state())
    pos = torch.randn(50, 3)
    out = transform({"pos": pos})
    torch.rand(1, generator=generator)
    matrix = torch.eye(3) + 0.5 * torch.randn(3, 3, generator=generator)
    torch.testing.assert_close(out["pos"], pos @ matrix)


def test_random_linear_jitter_zero_sigma_and_probability_keep_the_input() -> None:
    pos = torch.randn(10, 3)
    torch.testing.assert_close(T.RandomLinearJitter(keys="pos", sigma=0.0)({"pos": pos})["pos"], pos)
    assert T.RandomLinearJitter(keys="pos", sigma=0.1, p=0.0)({"pos": pos})["pos"] is pos


def test_random_scale_same_factor_across_keys() -> None:
    """Same factor applies to every point-like key. Direction vectors (e.g. `normal`) must not be listed."""
    pos = torch.tensor([[1.0, 2.0, 3.0]])
    grid_pos = torch.tensor([[4.0, 5.0, 6.0]])
    out = T.RandomScale(keys=("pos", "grid_pos"), scale_range=(2.0, 2.0), seed=0)(
        {"pos": pos.clone(), "grid_pos": grid_pos.clone()}
    )
    assert torch.allclose(out["pos"], pos * 2.0)
    assert torch.allclose(out["grid_pos"], grid_pos * 2.0)


def test_random_scale_anisotropic_per_axis() -> None:
    pos = torch.tensor([[1.0, 1.0, 1.0]])
    out = T.RandomScale(keys="pos", scale_range=(0.5, 2.0), anisotropic=True, seed=0)({"pos": pos.clone()})
    # All axes scaled (possibly differently); shape preserved.
    assert out["pos"].shape == pos.shape


def test_random_scale_axes_scales_only_those_channels() -> None:
    pos = torch.tensor([[1.0, 2.0, 3.0]])
    out = T.RandomScale(keys="pos", scale_range=(2.0, 2.0), axes=(0, 1), seed=0)({"pos": pos.clone()})
    assert torch.allclose(out["pos"], torch.tensor([[2.0, 4.0, 3.0]]))
    with pytest.raises(ValueError, match="axes"):
        T.RandomScale(keys="pos", axes=(0, 1), anisotropic=True)


def test_random_flip_p_one_flips_all_listed_axes() -> None:
    pos = torch.tensor([[1.0, 2.0, 3.0]])
    out = T.RandomFlip(keys="pos", axes=(0, 1), p=1.0)({"pos": pos.clone()})
    assert torch.allclose(out["pos"], torch.tensor([[-1.0, -2.0, 3.0]]))


def test_random_jitter_adds_bounded_noise() -> None:
    pos = torch.zeros(100, 3)
    out = T.RandomJitter(keys="pos", sigma=0.1, clip=0.05, seed=0)({"pos": pos})
    assert out["pos"].abs().max().item() <= 0.05 + 1e-6


def test_random_translate_translates_uniformly() -> None:
    pos = torch.zeros(5, 3)
    out = T.RandomTranslate(keys="pos", translation_range=(1.0, 1.0), seed=0)({"pos": pos})
    assert torch.allclose(out["pos"], torch.ones_like(pos))


def test_random_translate_normal_distribution_moves_points_and_boxes_together() -> None:
    pos = torch.zeros(5, 3)
    box = torch.tensor([[1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 0.3]])
    shifts = []
    for seed in range(200):
        translate = T.RandomTranslate(
            keys="pos",
            translation_range=(0.9, 1.1),
            box_key="box",
            seed=seed,
            distribution="normal",
        )
        out = translate({"pos": pos, "box": box})
        shift = out["pos"][0]
        assert torch.allclose(out["pos"], shift.expand_as(pos))
        assert torch.allclose(out["box"][0, :3], box[0, :3] + shift) and torch.equal(out["box"][0, 3:], box[0, 3:])
        shifts.append(shift)
    assert torch.stack(shifts).mean().item() == pytest.approx(1.0, abs=0.03)
    assert torch.stack(shifts).std().item() == pytest.approx(0.1, rel=0.2)
    with pytest.raises(ValueError, match="distribution"):
        T.RandomTranslate(keys="pos", distribution="laplace")  # type: ignore[arg-type]


def test_random_color_jitter_preserves_dtype_and_range() -> None:
    color = torch.rand(50, 3)
    out = T.RandomColorJitter(keys="color", brightness=0.5, contrast=0.5, saturation=0.3, seed=0)({"color": color})
    assert out["color"].dtype == color.dtype
    assert out["color"].min().item() >= 0.0
    assert out["color"].max().item() <= 1.0


def test_random_color_jitter_applies_same_factors_to_all_keys() -> None:
    """The factors are sampled once per call, so identical inputs under different keys jitter identically."""
    color = torch.rand(50, 3)
    transform = T.RandomColorJitter(keys=["color", "color2"], brightness=0.4, contrast=0.4, saturation=0.2, seed=0)
    out = transform({"color": color.clone(), "color2": color.clone()})
    assert not torch.equal(out["color"], color)
    assert torch.equal(out["color"], out["color2"])


def test_random_color_drop_replaces_with_fill() -> None:
    color = torch.rand(10, 3)
    out = T.RandomColorDrop(keys="color", fill=0.5, p=1.0)({"color": color})
    assert torch.allclose(out["color"], torch.full_like(color, 0.5))


def test_random_color_grayscale_makes_channels_equal() -> None:
    color = torch.rand(10, 3)
    out = T.RandomColorGrayScale(keys="color", p=1.0)({"color": color})
    assert torch.allclose(out["color"][:, 0], out["color"][:, 1])
    assert torch.allclose(out["color"][:, 1], out["color"][:, 2])


def test_random_color_auto_contrast_stretches_range() -> None:
    color = torch.tensor([[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
    out = T.RandomColorAutoContrast(keys="color", blend=1.0, p=1.0)({"color": color})
    # Fully stretched: min becomes 0, max becomes 1.
    assert torch.allclose(out["color"].min(dim=0).values, torch.zeros(3), atol=1e-5)
    assert torch.allclose(out["color"].max(dim=0).values, torch.ones(3), atol=1e-5)


def test_random_color_jitter_uint8_keeps_255_scale() -> None:
    color = torch.tensor([[200, 100, 50], [30, 60, 90]], dtype=torch.uint8)
    out = T.RandomColorJitter(keys="color", brightness=0.2, p=1.0, seed=0)({"color": color})
    assert out["color"].dtype == torch.uint8
    assert out["color"].float().max().item() > 100.0


def test_random_color_shift_uint8_clamps_to_255_range() -> None:
    color = torch.full((5, 3), 250, dtype=torch.uint8)
    out = T.RandomColorShift(keys="color", shift_range=(10.0, 10.0), p=1.0, seed=0)({"color": color})
    assert out["color"].dtype == torch.uint8
    assert torch.all(out["color"] == 255)


def test_random_color_shift_float_255_without_flag_raises() -> None:
    color = torch.full((5, 3), 200.0)
    with pytest.raises(ValueError, match="int_color"):
        T.RandomColorShift(keys="color", p=1.0)({"color": color})


def test_random_rotate_choice_same_rotation_across_keys() -> None:
    pos = torch.tensor([[1.0, 0.0, 0.0]])
    normal = torch.tensor([[1.0, 0.0, 0.0]])
    out = T.RandomRotateChoice(
        keys=("pos", "normal"),
        angles=[90.0],
        axis=2,
        seed=7,
    )({"pos": pos.clone(), "normal": normal.clone()})
    # Same R applied to both, so pos and normal are identical.
    assert torch.allclose(out["pos"], out["normal"], atol=1e-5)


def test_random_rotate_choice_empty_raises() -> None:
    with pytest.raises(ValueError, match="at least one angle"):
        T.RandomRotateChoice(keys="pos", angles=[])


def test_random_color_shift_clamps_to_valid_range() -> None:
    color = torch.full((5, 3), 0.95)
    out = T.RandomColorShift(keys="color", shift_range=(0.5, 0.5), seed=0)({"color": color})
    assert torch.all(out["color"] <= 1.0)


def test_random_color_shift_int_dtype_preserved() -> None:
    color = torch.full((5, 3), 128, dtype=torch.uint8)
    out = T.RandomColorShift(
        keys="color",
        shift_range=(5, 5),
        int_color=True,
        seed=0,
    )({"color": color})
    assert out["color"].dtype == torch.uint8


def test_random_color_shift_normal_offsets() -> None:
    """With `sigma`, every point of a channel moves by one offset drawn from a centered normal distribution."""
    transform = T.RandomColorShift(keys="color", sigma=0.01, seed=0)
    color = torch.full((4, 3), 0.5)
    shifts = []
    for _ in range(500):
        out = transform({"color": color})["color"] - color
        assert torch.equal(out, out[:1].expand_as(out))
        shifts.append(out[0])
    shifts_tensor = torch.stack(shifts)
    assert abs(float(shifts_tensor.mean())) < 1e-3
    assert float(shifts_tensor.std()) == pytest.approx(0.01, rel=0.1)


def test_random_color_shift_same_shift_across_keys() -> None:
    """The shift is sampled once per call, so every listed key moves by the same offset."""
    data = {"c1": torch.full((4, 3), 0.5), "c2": torch.full((4, 3), 0.5)}
    out = T.RandomColorShift(keys=("c1", "c2"), shift_range=(-0.2, 0.2), seed=0)(data)
    assert torch.equal(out["c1"], out["c2"])
    assert not torch.equal(out["c1"], data["c1"])


def test_random_elastic_distortion_changes_positions() -> None:
    pos = torch.randn(200, 3)
    out = T.RandomElasticDistortion(
        keys="pos",
        granularity=0.5,
        magnitude=0.1,
        seed=0,
    )({"pos": pos.clone()})
    assert out["pos"].shape == pos.shape
    assert (out["pos"] - pos).abs().max().item() > 0.0


def test_random_elastic_distortion_p_zero_is_noop() -> None:
    pos = torch.randn(20, 3)
    out = T.RandomElasticDistortion(keys="pos", p=0.0)({"pos": pos.clone()})
    assert torch.equal(out["pos"], pos)


def test_random_elastic_distortion_multi_key_shares_field() -> None:
    """Two keys with the same positions receive the same displacement."""
    pos = torch.randn(50, 3)
    out = T.RandomElasticDistortion(
        keys=("pos", "pos_copy"),
        granularity=0.5,
        magnitude=0.5,
        seed=0,
    )({"pos": pos.clone(), "pos_copy": pos.clone()})
    assert torch.equal(out["pos"], out["pos_copy"])
    assert not torch.equal(out["pos"], pos)


def test_random_scale_anisotropic_rejects_mismatched_key_widths() -> None:
    t = T.RandomScale(keys=["pos", "intensity"], scale_range=(0.9, 1.1), anisotropic=True, p=1.0)
    with pytest.raises(ValueError, match="one factor per channel"):
        t({"pos": torch.rand(5, 3), "intensity": torch.rand(5, 1)})


def test_random_translate_rejects_mismatched_key_widths() -> None:
    t = T.RandomTranslate(keys=["pos", "intensity"], translation_range=(-0.1, 0.1), p=1.0)
    with pytest.raises(ValueError, match="one offset per channel"):
        t({"pos": torch.rand(5, 3), "intensity": torch.rand(5, 1)})


def test_random_jitter_clipped() -> None:
    pos = torch.zeros(100, 3)
    g = torch.Generator().manual_seed(0)
    out = F.random_jitter(pos, sigma=1.0, clip=0.1, generator=g)
    assert out.abs().max().item() <= 0.1 + 1e-6


def test_random_jitter_no_clip() -> None:
    pos = torch.zeros(1000, 3)
    g = torch.Generator().manual_seed(0)
    out = F.random_jitter(pos, sigma=0.1, clip=None, generator=g)
    # Without clip some samples should exceed 0.1.
    assert out.abs().max().item() > 0.1


def test_random_color_jitter_preserves_range() -> None:
    color = torch.rand(50, 3)
    g = torch.Generator().manual_seed(0)
    out = F.random_color_jitter(color, brightness=0.5, contrast=0.5, saturation=0.3, generator=g)
    assert out.min().item() >= 0.0
    assert out.max().item() <= 1.0
    assert out.shape == color.shape


def test_random_color_jitter_int_dtype_preserved() -> None:
    color = (torch.rand(10, 3) * 255).to(torch.uint8)
    g = torch.Generator().manual_seed(0)
    out = F.random_color_jitter(color, brightness=0.2, int_color=True, generator=g)
    assert out.dtype == torch.uint8


def test_random_color_drop_returns_constant() -> None:
    color = torch.rand(10, 3)
    out = F.color_drop(color, fill=0.5)
    assert torch.allclose(out, torch.full_like(color, 0.5))


def test_color_grayscale_makes_channels_equal() -> None:
    color = torch.rand(10, 3)
    out = F.color_grayscale(color)
    assert torch.allclose(out[:, 0], out[:, 1])
    assert torch.allclose(out[:, 1], out[:, 2])


def test_color_grayscale_uses_bt601_weights() -> None:
    # Pure red (1, 0, 0) gives luminance 0.299.
    color = torch.tensor([[1.0, 0.0, 0.0]])
    out = F.color_grayscale(color)
    assert torch.allclose(out, torch.full_like(color, 0.299), atol=1e-5)


def test_color_auto_contrast_full_blend_stretches_range() -> None:
    color = torch.tensor([[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
    out = F.color_auto_contrast(color, blend=1.0)
    assert torch.allclose(out.min(dim=0).values, torch.zeros(3), atol=1e-5)
    assert torch.allclose(out.max(dim=0).values, torch.ones(3), atol=1e-5)


def test_color_auto_contrast_zero_blend_is_identity() -> None:
    color = torch.tensor([[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
    out = F.color_auto_contrast(color, blend=0.0)
    assert torch.allclose(out, color, atol=1e-5)


def test_random_color_jitter_uint8_keeps_255_scale_by_default() -> None:
    color = torch.tensor([[200, 100, 50], [30, 60, 90]], dtype=torch.uint8)
    g = torch.Generator().manual_seed(0)
    out = F.random_color_jitter(color, brightness=0.2, generator=g)
    assert out.dtype == torch.uint8
    # uint8 colors keep their [0, 255] scale instead of collapsing to all-1s.
    assert out.float().max().item() > 100.0


def test_random_color_jitter_float_unit_range_passthrough_at_zero_strength() -> None:
    color = torch.rand(10, 3)
    out = F.random_color_jitter(color)
    assert torch.allclose(out, color, atol=1e-6)


def test_random_color_jitter_float_255_without_flag_raises() -> None:
    color = torch.tensor([[200.0, 100.0, 50.0]])
    with pytest.raises(ValueError, match="int_color"):
        F.random_color_jitter(color, brightness=0.2)


def test_random_color_drop_uint8_fill_rescaled_to_255_range() -> None:
    color = torch.full((4, 3), 200, dtype=torch.uint8)
    out = F.color_drop(color)
    assert out.dtype == torch.uint8
    assert torch.all(out == 127)


def test_random_color_drop_float_255_without_flag_raises() -> None:
    color = torch.full((4, 3), 200.0)
    with pytest.raises(ValueError, match="int_color"):
        F.color_drop(color)


def test_color_auto_contrast_uint8_stretches_to_255() -> None:
    color = torch.tensor([[10, 10, 10], [110, 110, 110]], dtype=torch.uint8)
    out = F.color_auto_contrast(color, blend=1.0)
    assert out.dtype == torch.uint8
    assert out.min().item() == 0
    assert out.max().item() == 255


def test_color_auto_contrast_float_255_without_flag_raises() -> None:
    color = torch.tensor([[10.0, 10.0, 10.0], [110.0, 110.0, 110.0]])
    with pytest.raises(ValueError, match="int_color"):
        F.color_auto_contrast(color, blend=1.0)


def test_color_auto_contrast_empty_passthrough() -> None:
    color = torch.zeros(0, 3)
    out = F.color_auto_contrast(color, blend=1.0)
    assert out.shape == (0, 3)


def test_color_shift_adds_offset_and_clamps() -> None:
    color = torch.full((4, 3), 0.5)
    out = F.color_shift(color, torch.tensor([0.1, -0.2, 0.6]))
    assert torch.allclose(out, torch.tensor([0.6, 0.3, 1.0]).expand(4, 3))


def test_color_shift_uint8_clamps_to_255_range() -> None:
    color = torch.full((4, 3), 250, dtype=torch.uint8)
    out = F.color_shift(color, torch.full((3,), 10.0))
    assert out.dtype == torch.uint8
    assert torch.all(out == 255)


def test_color_shift_float_255_without_flag_raises() -> None:
    color = torch.full((4, 3), 200.0)
    with pytest.raises(ValueError, match="int_color"):
        F.color_shift(color, torch.zeros(3))


def test_functional_random_elastic_distortion_changes_positions() -> None:
    pos = torch.randn(200, 3)
    g = torch.Generator().manual_seed(0)
    out = F.random_elastic_distortion(pos, granularity=0.5, magnitude=0.1, generator=g)
    assert out.shape == pos.shape
    # Should not be identity at any reasonable magnitude.
    assert (out - pos).abs().max().item() > 0.0


def test_random_elastic_distortion_preserves_local_structure() -> None:
    """Nearby points should still be nearby after distortion (low-frequency field)."""
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]])
    g = torch.Generator().manual_seed(0)
    out = F.random_elastic_distortion(pos, granularity=0.5, magnitude=0.5, generator=g)
    # Displacement at two very close points should also be very close.
    delta_in = (pos[0] - pos[1]).norm().item()
    delta_out = (out[0] - out[1]).norm().item()
    assert abs(delta_out - delta_in) < 0.01


def test_random_elastic_distortion_cell_size_matches_granularity() -> None:
    """Noise-grid nodes are spaced exactly `granularity` apart: points on nodes get the node's noise value."""
    granularity = 0.5
    magnitude = 0.4
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    out = F.random_elastic_distortion(
        pos,
        granularity=granularity,
        magnitude=magnitude,
        generator=torch.Generator().manual_seed(0),
    )
    noise = torch.randn(1, 3, 4, 4, 4, generator=torch.Generator().manual_seed(0)) * magnitude
    for _ in range(2):
        noise = torch.nn.functional.avg_pool3d(noise, kernel_size=3, stride=1, padding=1)
    # pos_min sits on grid node (1, 1, 1); one step of `granularity` per axis lands on node (2, 2, 2).
    assert torch.allclose(out[0], pos[0] + noise[0, :, 1, 1, 1], atol=1e-4)
    assert torch.allclose(out[1], pos[1] + noise[0, :, 2, 2, 2], atol=1e-4)


def test_random_elastic_distortion_empty_passthrough() -> None:
    pos = torch.empty(0, 3)
    out = F.random_elastic_distortion(pos, granularity=0.2, magnitude=0.4)
    assert out.shape == (0, 3)


def test_random_elastic_distortion_wrong_shape_raises() -> None:
    pos = torch.randn(10, 2)
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        F.random_elastic_distortion(pos, granularity=0.2, magnitude=0.4)


def test_box_augmentations_carry_the_velocity_columns() -> None:
    """A (K, 9) box has its planar velocity flipped, rotated and scaled with the box, and kept by a translation."""
    boxes = torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.3, 3.0, 4.0]])

    flipped = F.flip_boxes(boxes, axis=1)
    assert torch.allclose(flipped[0, 7:9], torch.tensor([3.0, -4.0]))

    rotated = F.rotate_boxes(boxes, F.rotation_matrix(math.pi / 2), math.pi / 2)
    assert torch.allclose(rotated[0, 7:9], torch.tensor([-4.0, 3.0]), atol=1e-6)
    assert torch.allclose(rotated[0, :2], torch.tensor([-2.0, 1.0]), atol=1e-6)

    scaled = F.scale_boxes(boxes, 2.0)
    assert torch.allclose(scaled[0, 7:9], torch.tensor([6.0, 8.0])) and scaled[0, 6] == boxes[0, 6]

    shifted = F.translate_boxes(boxes, torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(shifted[0, 7:9], boxes[0, 7:9])


def test_random_jitter_uniform_is_bounded_by_sigma() -> None:
    pos = torch.zeros(1000, 3)
    out = T.RandomJitter(keys="pos", sigma=0.1, clip=None, distribution="uniform", seed=0)({"pos": pos})
    assert out["pos"].abs().max().item() <= 0.1
    assert out["pos"].abs().max().item() > 0.09


def test_random_jitter_rejects_unknown_distribution() -> None:
    with pytest.raises(ValueError, match="distribution"):
        T.RandomJitter(keys="pos", distribution="laplace")  # type: ignore[arg-type]


def test_random_jitter_keeps_its_positional_parameters() -> None:
    jitter = T.RandomJitter("pos", 0.02, 0.05, 0.5)
    assert (jitter.sigma, jitter.clip, jitter.p, jitter.distribution) == (0.02, 0.05, 0.5, "normal")


def _pair_rotate(**kwargs: Any) -> T.RandomPairRotate:
    return T.RandomPairRotate(src_keys=["pos", "normal"], ref_keys=["ref_pos"], transform_key="transform", **kwargs)


def test_random_pair_rotate_angles_are_degrees() -> None:
    pos, ref_pos = torch.rand(10, 3), torch.rand(10, 3)
    data = {"pos": pos, "ref_pos": ref_pos, "transform": torch.eye(4)}
    out = _pair_rotate(angle_range=(360.0, 360.0), seed=0, allow_missing_keys=True)(data)
    assert torch.allclose(out["pos"], pos, atol=1e-5)
    assert torch.allclose(out["ref_pos"], ref_pos, atol=1e-5)
    assert torch.allclose(out["transform"], torch.eye(4), atol=1e-5)


@pytest.mark.parametrize(
    "seed",
    [
        pytest.param(0, id="seed-0"),
        pytest.param(1, id="seed-1"),
        pytest.param(2, id="seed-2"),
    ],
)
def test_random_pair_rotate_keeps_the_pair_and_its_normals_aligned(seed: int) -> None:
    """Whichever cloud is rotated, the transform still moves the source positions and normals onto the reference."""
    pos = torch.rand(20, 3)
    normal = torch.nn.functional.normalize(torch.randn(20, 3), dim=1)
    transform = torch.eye(4)
    transform[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    data = {
        "pos": pos,
        "normal": normal,
        "ref_pos": transform_points(pos, transform),
        "ref_normal": normal,
        "transform": transform,
    }
    rotate = T.RandomPairRotate(
        src_keys=["pos", "normal"], ref_keys=["ref_pos", "ref_normal"], transform_key="transform", seed=seed
    )
    out = rotate(data)
    assert not torch.allclose(out["pos"], pos) or not torch.allclose(out["ref_pos"], data["ref_pos"])
    assert torch.allclose(transform_points(out["pos"], out["transform"]), out["ref_pos"], atol=1e-5)
    assert torch.allclose(out["normal"] @ out["transform"][:3, :3].T, out["ref_normal"], atol=1e-5)


@pytest.mark.parametrize(
    "rotate_ref",
    [
        pytest.param(False, id="source"),
        pytest.param(True, id="reference"),
    ],
)
def test_rotate_pair_transform_follows_the_rotated_cloud(rotate_ref: bool) -> None:
    pos = torch.rand(20, 3)
    transform = torch.eye(4)
    transform[:3, :3] = F.rotation_matrix(0.3, axis=0)
    transform[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    ref_pos = transform_points(pos, transform)
    rotation = F.rotation_matrix(math.pi / 3, axis=2)

    out = F.rotate_pair_transform(transform, rotation, rotate_ref=rotate_ref)
    if rotate_ref:
        ref_pos = F.rotate_vectors(ref_pos, rotation)
    else:
        pos = F.rotate_vectors(pos, rotation)
    assert not torch.allclose(out, transform)
    assert torch.allclose(transform_points(pos, out), ref_pos, atol=1e-5)


def test_random_pair_rotate_requires_the_transform() -> None:
    data = {"pos": torch.rand(5, 3), "normal": torch.rand(5, 3), "ref_pos": torch.rand(5, 3)}
    with pytest.raises(KeyError, match="transform"):
        _pair_rotate(seed=0)(data)
    with pytest.raises(KeyError, match="transform"):
        _pair_rotate(seed=0, allow_missing_keys=True)(data)


def test_random_pair_rotate_missing_field() -> None:
    data = {"pos": torch.rand(5, 3), "ref_pos": torch.rand(5, 3), "transform": torch.eye(4)}
    with pytest.raises(KeyError, match="normal"):
        _pair_rotate(seed=0)(data)
    assert "normal" not in _pair_rotate(seed=0, allow_missing_keys=True)(data)


def test_random_pair_rotate_uses_extrinsic_zyx_euler_angles() -> None:
    pos = torch.eye(3)
    data = {"pos": pos, "ref_pos": torch.rand(3, 3), "transform": torch.eye(4)}
    out = _pair_rotate(angle_range=(30.0, 30.0), seed=0, allow_missing_keys=True)(data)
    expected = torch.from_numpy(Rotation.from_euler("zyx", [30.0, 30.0, 30.0], degrees=True).as_matrix()).float()
    rotation = out["transform"][:3, :3] if torch.equal(out["pos"], pos) else out["transform"][:3, :3].T
    assert torch.allclose(rotation, expected, atol=1e-5)


def test_random_rotate_empty_cloud() -> None:
    out = T.RandomRotate(keys="pos", seed=0)({"pos": torch.zeros(0, 3)})
    assert out["pos"].shape == (0, 3)
    out = T.RandomRotateChoice(keys="pos", angles=(0.0, 90.0), seed=0)({"pos": torch.zeros(0, 3)})
    assert out["pos"].shape == (0, 3)


def test_color_grayscale_ignores_int_color() -> None:
    color = torch.randint(0, 256, (16, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    assert torch.equal(F.color_grayscale(color, int_color=True), F.color_grayscale(color, int_color=False))
    assert torch.equal(F.color_grayscale(color.float(), int_color=True), F.color_grayscale(color.float()))


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(T.RandomScale(keys="pos", scale_range=(0.5, 0.6), seed=0), id="scale"),
        pytest.param(T.RandomScale(keys="pos", scale_range=(0.5, 0.6), axes=(0, 1), seed=0), id="scale-axes"),
        pytest.param(T.RandomTranslate(keys="pos", translation_range=(0.6, 0.9), seed=0), id="translate"),
        pytest.param(T.RandomRotate(keys="pos", seed=0), id="rotate"),
        pytest.param(T.RandomLinearJitter(keys="pos", sigma=0.1, seed=0), id="linear-jitter"),
    ],
)
def test_random_geometric_transform_on_integer_input_matches_float_input(
    transform: Union[T.RandomScale, T.RandomTranslate, T.RandomRotate, T.RandomLinearJitter],
) -> None:
    pos = torch.tensor([[10, 0, 0], [0, 10, 0], [0, 0, 10], [3, 4, 5]])
    transform.set_random_state(seed=0)
    out = transform({"pos": pos})["pos"]
    transform.set_random_state(seed=0)
    expected = transform({"pos": pos.float()})["pos"]

    assert out.is_floating_point()
    assert torch.allclose(out, expected)
    assert not torch.allclose(out, pos.float())


def test_random_elastic_distortion_moves_an_integer_secondary_key() -> None:
    torch.manual_seed(0)
    data = {"pos": torch.rand(200, 3) * 5.0, "pos_grid": torch.zeros(200, 3, dtype=torch.long)}
    transform = T.RandomElasticDistortion(keys=("pos", "pos_grid"), granularity=(0.2,), magnitude=(0.4,), seed=0)
    out = transform(data)

    assert out["pos_grid"].is_floating_point()
    assert torch.allclose(out["pos_grid"], out["pos"] - data["pos"], atol=1e-6)


def test_random_jitter_draws_on_the_generator_device() -> None:
    """A `meta` device has no random stream: the CPU generator only advances when the draw runs on its own device."""
    generator = torch.Generator().manual_seed(0)
    initial_state = generator.get_state()

    output = F.random_jitter(torch.zeros(8, 3, device="meta"), generator=generator)

    assert output.device.type == "meta"
    assert not torch.equal(generator.get_state(), initial_state)


def test_random_elastic_distortion_draws_on_the_generator_device() -> None:
    generator = Mock(spec=torch.Generator)
    generator.device = torch.device("meta")
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.5, 0.25], [0.5, 1.0, 1.0]])

    with patch.object(torch, "randn", side_effect=lambda *size, **kwargs: torch.zeros(size)) as randn:
        distorted = F.random_elastic_distortion(pos, generator=generator)

    assert randn.call_args.kwargs["device"] == generator.device
    assert distorted.device == pos.device


def test_random_rotate_missing_vector_key_raises() -> None:
    transform = T.RandomRotate(keys="pos", vector_keys="normal", angle_range=(90.0, 90.0))
    with pytest.raises(KeyError, match="normal"):
        transform({"pos": torch.rand(4, 3)})


def test_random_rotate_missing_vector_key_allowed() -> None:
    pos = torch.rand(4, 3)
    transform = T.RandomRotate(keys="pos", vector_keys="normal", angle_range=(90.0, 90.0), allow_missing_keys=True)
    result = transform({"pos": pos})
    assert set(result) == {"pos"}
    assert not torch.allclose(result["pos"], pos)


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(T.RandomRotate(keys="pos", box_key="box"), id="RandomRotate"),
        pytest.param(T.RandomScale(keys="pos", box_key="box"), id="RandomScale"),
        pytest.param(T.RandomFlip(keys="pos", box_key="box", p=1.0), id="RandomFlip"),
        pytest.param(T.RandomTranslate(keys="pos", box_key="box"), id="RandomTranslate"),
    ],
)
def test_random_augmentation_missing_box_key_raises(transform: T.DictTransform) -> None:
    with pytest.raises(KeyError, match="box"):
        transform({"pos": torch.rand(4, 3)})


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(T.RandomRotate(keys="pos", box_key="box", allow_missing_keys=True), id="RandomRotate"),
        pytest.param(T.RandomScale(keys="pos", box_key="box", allow_missing_keys=True), id="RandomScale"),
        pytest.param(T.RandomFlip(keys="pos", box_key="box", p=1.0, allow_missing_keys=True), id="RandomFlip"),
        pytest.param(T.RandomTranslate(keys="pos", box_key="box", allow_missing_keys=True), id="RandomTranslate"),
    ],
)
def test_random_augmentation_missing_box_key_allowed(transform: T.DictTransform) -> None:
    result = transform({"pos": torch.rand(4, 3)})
    assert set(result) == {"pos"}
    assert result["pos"].shape == (4, 3)


@pytest.mark.parametrize(
    "center",
    [
        pytest.param("origin", id="origin"),
        pytest.param("bbox", id="bbox"),
        pytest.param("centroid", id="centroid"),
        pytest.param((1.0, 2.0, 3.0), id="point"),
    ],
)
def test_dst_transform_key_records_the_motion_of_a_chain(center: Any) -> None:
    pos, normal = torch.rand(50, 3), torch.nn.functional.normalize(torch.randn(50, 3), dim=1)
    move = T.Compose(
        [
            T.RandomRotate("pos", axis=0, center=center, vector_keys="normal", dst_transform_key="motion"),
            T.RandomTranslate("pos", (-0.5, 0.5), dst_transform_key="motion"),
            T.RandomRotate("pos", axis=2, center=center, vector_keys="normal", dst_transform_key="motion"),
        ]
    )
    out = move({"pos": pos, "normal": normal})
    assert not torch.allclose(out["pos"], pos)
    assert torch.allclose(transform_points(pos, out["motion"]), out["pos"], atol=1e-5)
    assert torch.allclose(normal @ out["motion"][:3, :3].T, out["normal"], atol=1e-5)
    assert torch.allclose(transform_points(out["pos"], torch.linalg.inv(out["motion"])), pos, atol=1e-5)


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(T.RandomRotate("pos", p=0.0, dst_transform_key="motion"), id="rotate"),
        pytest.param(T.RandomTranslate("pos", p=0.0, dst_transform_key="motion"), id="translate"),
    ],
)
def test_dst_transform_key_is_the_identity_without_motion(transform: T.DictTransform) -> None:
    data = {"pos": torch.rand(5, 3)}
    assert torch.equal(transform(data)["motion"], torch.eye(4))
    assert "motion" not in data
    assert torch.equal(transform({**data, "motion": 2 * torch.eye(4)})["motion"], 2 * torch.eye(4))


@pytest.mark.parametrize(
    "color",
    [
        pytest.param(torch.tensor([[10, 200, 0], [110, 200, 50]], dtype=torch.uint8), id="uint8"),
        pytest.param(torch.tensor([[0.1, 0.8, 0.0], [0.6, 0.8, 0.3]]), id="float"),
    ],
)
def test_color_auto_contrast_leaves_a_constant_channel_unchanged(color: torch.Tensor) -> None:
    out = F.color_auto_contrast(color, blend=0.3)
    assert torch.equal(out[:, 1], color[:, 1])
    assert out[1, 0] > color[1, 0]


def test_random_rotate_integer_positions_about_a_fractional_center() -> None:
    pos = torch.tensor([[0, 0, 0], [1, 1, 1]])
    out = T.RandomRotate(keys="pos", angle_range=(180, 180), center="bbox")({"pos": pos})["pos"]
    assert torch.allclose(out, torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), atol=1e-5)
