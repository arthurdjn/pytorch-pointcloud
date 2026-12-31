import math
import warnings
from typing import Any, Callable, Tuple
from unittest.mock import sentinel

import pytest
import torch
from torch import Tensor

import torch_pointcloud.transforms as T
import torch_pointcloud.transforms.functional as F
from torch_pointcloud.transforms import scaling


def test_rescale_centroid_default() -> None:
    pos = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    data = {"pos": pos, "other": sentinel.other}

    result = T.Rescale(keys=["pos"])(data)

    # Centroid: subtract mean (2, 0, 0); divide by max-radius (2). Output spans [-1, 1].
    assert torch.allclose(result["pos"], torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), atol=1e-5)
    assert result["other"] is sentinel.other


def test_rescale_bbox_method() -> None:
    pos = torch.tensor([[0.0, 0.0, 0.0], [4.0, 2.0, 1.0]])
    result = T.Rescale(keys=["pos"], method="bbox")({"pos": pos})
    # bbox center (2,1,0.5); half-diagonal = max((4,2,1))/2 = 2; output range [-1, 1] on longest axis
    assert result["pos"].abs().max().item() == pytest.approx(1.0, abs=1e-5)


def test_normalize() -> None:
    data = {"x": torch.tensor([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0]])}
    transform = T.Normalize(keys=["x"], mean=[1.0, 2.0, 3.0], std=[1.0, 2.0, 5.0])
    result = transform(data)
    expected = torch.tensor([[0.0, 0.0, 0.0], [3.0, 2.0, 1.0]])
    assert torch.allclose(result["x"], expected)


def test_maxabs_scale_per_channel() -> None:
    data = {"x": torch.tensor([[1.0, -4.0], [2.0, 2.0]])}
    result = T.MaxAbsScale(keys=["x"])(data)
    assert torch.allclose(result["x"], torch.tensor([[0.5, -1.0], [1.0, 0.5]]))


def test_maxabs_scale_casts_integers() -> None:
    data = {"return_number": torch.tensor([[1], [2], [4]])}
    result = T.MaxAbsScale(keys=["return_number"])(data)
    assert result["return_number"].dtype == torch.float32
    assert torch.allclose(result["return_number"], torch.tensor([[0.25], [0.5], [1.0]]))


def test_maxabs_scale_zero_tensor_stays_finite() -> None:
    out = F.maxabs_scale(torch.zeros(3, 2))
    assert torch.equal(out, torch.zeros(3, 2))


def test_maxabs_scale_one_dimensional() -> None:
    assert torch.allclose(F.maxabs_scale(torch.tensor([3.0, -6.0])), torch.tensor([0.5, -1.0]))


def test_maxabs_scale_scalar() -> None:
    assert F.maxabs_scale(torch.tensor(-4.0)).item() == pytest.approx(-1.0)


def test_maxabs_scale_empty_passthrough() -> None:
    assert F.maxabs_scale(torch.zeros(0, 3)).shape == (0, 3)


def test_rescale_empty_passthrough(empty_scene: dict) -> None:
    out = T.Rescale(keys=["pos"])(empty_scene)
    assert out["pos"].shape == (0, 3)


def test_rescale_single_point(single_point_scene: dict) -> None:
    # Single point: radius is 0 → eps prevents NaN. Result should be all zeros.
    out = T.Rescale(keys=["pos"])(single_point_scene)
    assert torch.allclose(out["pos"], torch.zeros_like(out["pos"]))


def test_normalize_zero_std_does_not_divide_by_zero() -> None:
    data = {"x": torch.tensor([[1.0, 2.0]])}
    out = T.Normalize(keys=["x"], mean=[1.0, 2.0], std=[0.0, 0.0], eps=1e-5)(data)
    # (x - mean) is zero, divided by clamped eps; result is zero (not NaN)
    assert torch.all(torch.isfinite(out["x"]))
    assert torch.allclose(out["x"], torch.zeros_like(out["x"]))


@pytest.fixture
def sample_points() -> Tensor:
    return torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def test_rescale(sample_points: Tensor) -> None:
    """Test that the normalize scale function returns the correct shape."""
    normalized = F.rescale(sample_points)
    expected = torch.tensor(
        [
            [-0.3015, -0.3015, -0.3015],
            [0.9045, -0.3015, -0.3015],
            [-0.3015, 0.9045, -0.3015],
            [-0.3015, -0.3015, 0.9045],
        ]
    )

    assert torch.allclose(normalized, expected, atol=1e-4)


def test_functional_rescale_single_point() -> None:
    """Test rescale with a single point: centroid subtraction should yield zero, eps prevents div-by-zero."""
    pos = torch.tensor([[5.0, 3.0, 1.0]])
    normalized = F.rescale(pos)
    assert torch.allclose(normalized, torch.zeros(1, 3), atol=1e-4)


def test_rescale_all_zeros() -> None:
    """Test rescale with all-zero points: eps prevents division by zero."""
    pos = torch.zeros(4, 3)
    normalized = F.rescale(pos)
    assert torch.allclose(normalized, torch.zeros(4, 3))
    assert not torch.isnan(normalized).any()
    assert not torch.isinf(normalized).any()


def test_rescale_already_centered() -> None:
    """Test rescale with already-centered data."""
    pos = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    normalized = F.rescale(pos)
    # Centroid is (0,0,0), max norm is 1.0
    expected = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert torch.allclose(normalized, expected, atol=1e-6)


def test_rescale_output_unit_scale() -> None:
    """Test that normalized points have a max norm of at most 1."""
    pos = torch.randn(50, 3) * 100
    normalized = F.rescale(pos)
    norms = torch.norm(normalized, dim=-1)
    assert norms.max() <= 1.0 + 1e-6


def test_rescale_bbox_matches_midrange_scale() -> None:
    """Axis-aligned bbox: center (4,5,6), longest edge 6, radius 3 + eps."""
    pos = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    eps = 1e-6
    out = F.rescale(pos, eps=eps, method="bbox")
    radius = 3.0 + eps
    expected = (pos - torch.tensor([4.0, 5.0, 6.0])) / radius
    assert torch.allclose(out, expected)


def test_rescale_bbox_all_zeros() -> None:
    """Degenerate bbox: radius is ``eps`` only."""
    pos = torch.zeros(4, 3)
    eps = 1e-6
    out = F.rescale(pos, eps=eps, method="bbox")
    assert torch.allclose(out, torch.zeros_like(pos))
    assert not torch.isnan(out).any()


def test_minimal_enclosing_ball_support_points() -> None:
    """Two antipodal points define the ball; the third point lies inside it."""
    pos = torch.tensor([[0.0, 0.5, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    center, radius = F.minimal_enclosing_ball(pos)
    assert torch.allclose(center, torch.zeros(3), atol=1e-6)
    assert math.isclose(radius.item(), 1.0, abs_tol=1e-6)


def test_minimal_enclosing_ball_tetrahedron() -> None:
    """A regular tetrahedron inscribed in the unit sphere is bounded by that sphere."""
    pos = torch.tensor([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]) / math.sqrt(3)
    center, radius = F.minimal_enclosing_ball(pos + 2.0)
    assert torch.allclose(center, torch.full((3,), 2.0), atol=1e-6)
    assert math.isclose(radius.item(), 1.0, abs_tol=1e-6)


def test_minimal_enclosing_ball_encloses_random_points() -> None:
    torch.manual_seed(0)
    pos = torch.randn(500, 3) * torch.tensor([3.0, 1.0, 0.5])
    center, radius = F.minimal_enclosing_ball(pos)
    distances = torch.norm(pos - center, dim=1)
    assert distances.max() <= radius + 1e-5
    assert radius < torch.norm(pos - pos.mean(0), dim=1).max() + 1e-6


def test_rescale_min_sphere_unit_radius() -> None:
    torch.manual_seed(0)
    pos = torch.rand(200, 3) * 5.0
    out = F.rescale(pos, eps=0.0, method="min_sphere")
    assert math.isclose(torch.norm(out, dim=1).max().item(), 1.0, abs_tol=1e-5)


@pytest.mark.parametrize(
    "method",
    [
        pytest.param("centroid"),
        pytest.param("bbox"),
        pytest.param("centroid_extent"),
        pytest.param("min_sphere"),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2, 50, 3), id="batched"),
        pytest.param((3, 3, 3), id="as-many-clouds-as-points"),
        pytest.param((2, 4, 50, 3), id="two-leading-dims"),
    ],
)
def test_rescale_batched(method: scaling.RescaleMethod, shape: Tuple[int, ...]) -> None:
    torch.manual_seed(0)
    offsets = 10 * torch.rand(*shape[:-2], 1, 3)
    out = F.rescale(torch.rand(shape) + offsets, method=method)

    assert out.shape == shape
    if method == "bbox":
        box_centers = (out.amin(dim=-2) + out.amax(dim=-2)) / 2
        assert torch.allclose(box_centers, torch.zeros_like(box_centers), atol=1e-5)
        assert out.abs().max().item() == pytest.approx(1.0, abs=1e-5)


def test_rescale_invalid_method_raises() -> None:
    pos = torch.randn(3, 3)
    with pytest.raises(ValueError, match="Invalid method"):
        F.rescale(pos, method="typo")  # type: ignore[arg-type]


def test_normalize_standardizes_per_channel() -> None:
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0]])
    out = F.normalize(x, mean=[1.0, 2.0, 3.0], std=[1.0, 2.0, 5.0])
    expected = torch.tensor([[0.0, 0.0, 0.0], [3.0, 2.0, 1.0]])
    assert torch.allclose(out, expected)


def test_normalize_clamps_zero_std() -> None:
    x = torch.tensor([[1.0, 2.0]])
    out = F.normalize(x, mean=[1.0, 2.0], std=[0.0, 0.0], eps=1e-5)
    assert torch.all(torch.isfinite(out))
    assert torch.allclose(out, torch.zeros_like(out))


def test_normalize_accepts_tensor_inputs() -> None:
    x = torch.tensor([[2.0, 4.0]])
    mean = torch.tensor([2.0, 4.0])
    std = torch.tensor([1.0, 2.0])
    out = F.normalize(x, mean, std)
    assert torch.allclose(out, torch.zeros_like(out))


def test_standardize_uses_per_channel_statistics() -> None:
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(1000, 2, generator=generator) * torch.tensor([1.0, 3000.0])
    out = T.Standardize(keys="x")({"x": x})["x"]
    assert torch.allclose(out.mean(dim=0), torch.zeros(2), atol=1e-4)
    assert torch.allclose(out.std(dim=0), torch.ones(2), atol=1e-3)


def test_standardize_clamp() -> None:
    x = torch.tensor([[0.0], [0.1], [0.2], [0.9]])
    out = F.standardize(x, clamp=1.0)
    assert torch.isclose(out[3, 0], torch.tensor(1.0))
    assert torch.equal(out[:3], F.standardize(x)[:3])


def test_standardize_scale_clamp_by_std_bounds_by_the_input_spread() -> None:
    x = torch.tensor([[0.0], [0.1], [0.2], [0.9]])
    out = F.standardize(x, clamp=3.0, scale_clamp_by_std=True)
    assert torch.isclose(out[3, 0], 3 * (x.std() + 1e-6))
    assert torch.equal(out[:3], F.standardize(x)[:3])


@pytest.mark.filterwarnings("error::UserWarning")
def test_standardize_single_point_is_zero() -> None:
    out = F.standardize(torch.tensor([[5.0, -2.0]]), clamp=3.0)
    assert torch.equal(out, torch.zeros(1, 2))


def test_standardize_empty_passthrough() -> None:
    x = torch.zeros(0, 3)
    assert F.standardize(x) is x


def test_standardize_channels_keeps_the_others() -> None:
    x = torch.tensor([[0.0, 5.0, 1.0], [2.0, 6.0, 3.0], [4.0, 7.0, 5.0]])
    out = T.Standardize(keys="x", channels=[0, 2])({"x": x})["x"]
    assert torch.equal(out[:, 1], x[:, 1])
    assert torch.allclose(out[:, [0, 2]], torch.tensor([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]]), atol=1e-5)
    assert torch.equal(x[:, 0], torch.tensor([0.0, 2.0, 4.0]))


def test_minimal_enclosing_ball_sorted_points_stay_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    pos = torch.randn(400, 3)
    pos = pos[pos.norm(dim=1).argsort()]

    calls = []
    circumsphere = scaling._circumsphere

    def counting_circumsphere(support: Any) -> Any:
        calls.append(len(support))
        return circumsphere(support)

    monkeypatch.setattr(scaling, "_circumsphere", counting_circumsphere)
    center, radius = F.minimal_enclosing_ball(pos)

    assert len(calls) < 2 * pos.shape[0]
    assert torch.isclose((pos - center).norm(dim=1).max(), radius, atol=1e-5)


@pytest.mark.parametrize(
    "function",
    [
        pytest.param(F.minimal_enclosing_ball),
        pytest.param(F.rescale),
    ],
)
def test_former_points_argument_is_deprecated(function: Callable[..., Any]) -> None:
    torch.manual_seed(0)
    pos = torch.rand(20, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        expected = function(pos)
        torch.testing.assert_close(function(pos=pos), expected, rtol=0, atol=0)

    with pytest.warns(FutureWarning, match=f"`points` of `{function.__name__}` is deprecated .* use `pos`") as record:
        actual = function(points=pos)
    assert record[0].filename == __file__
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    with pytest.raises(TypeError, match="points"):
        function(pos=pos, points=pos)
    with pytest.raises(TypeError, match="pos"):
        function()
