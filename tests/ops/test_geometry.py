import math
import warnings
from typing import Literal, Tuple, Union

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from torch import Tensor

from torch_pointcloud.ops.geometry import (
    axis_aligned_bounding_box,
    cartesian_to_cylindrical,
    cross_product_matrix,
    random_spherical_points,
    rodrigues_rotation_matrix,
    rotation_matrix_to_quaternion,
    spherical_points_gradient,
    spherical_points_lloyd,
    transform_points,
)


def _unit_axes(n: int) -> np.ndarray:
    axes = np.random.default_rng(0).normal(size=(n, 3))
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


@pytest.mark.parametrize(
    "points, expected",
    [
        (  # Unit cube
            torch.tensor(
                [
                    [0.0, 0.0, 0.0],  # front bottom left
                    [0.0, 0.0, 1.0],  # front top left
                    [0.0, 1.0, 0.0],  # back bottom left
                    [0.0, 1.0, 1.0],  # back top left
                    [1.0, 0.0, 0.0],  # front bottom right
                    [1.0, 0.0, 1.0],  # front top right
                    [1.0, 1.0, 0.0],  # back bottom right
                    [1.0, 1.0, 1.0],  # back top right
                ]
            ),
            torch.tensor([0.5, 0.5, 0.5, 1.0, 1.0, 1.0]),
        ),
        (  # Translated cube
            torch.tensor(
                [
                    [1.0, 1.0, 1.0],
                    [1.0, 1.0, 2.0],
                    [1.0, 2.0, 1.0],
                    [1.0, 2.0, 2.0],
                    [2.0, 1.0, 1.0],
                    [2.0, 1.0, 2.0],
                    [2.0, 2.0, 1.0],
                    [2.0, 2.0, 2.0],
                ]
            ),
            torch.tensor([1.5, 1.5, 1.5, 1.0, 1.0, 1.0]),
        ),
    ],
)
def test_axis_aligned_bounding_box(points: Tensor, expected: Tensor) -> None:
    """Test that the bounding box of a point cloud is correct."""
    bbox = axis_aligned_bounding_box(points)
    assert torch.allclose(bbox, expected)


def test_axis_aligned_bounding_box_single_point() -> None:
    """Test that the bounding box of a single point is the point itself."""
    points = torch.tensor([[1.0, 2.0, 3.0]])
    expected = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])

    bbox = axis_aligned_bounding_box(points)
    assert torch.allclose(bbox, expected)


@pytest.mark.parametrize(
    "k, expected",
    [
        (
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0],
                ]
            ),
        ),
        (
            torch.tensor([0.0, 1.0, 0.0]),
            torch.tensor(
                [
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0],
                ]
            ),
        ),
        (
            torch.tensor([0.0, 0.0, 1.0]),
            torch.tensor(
                [
                    [0.0, -1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
        ),
    ],
)
def test_cross_product_matrix_unit_vector(k: Tensor, expected: Tensor) -> None:
    """Test cross product matrix with unit vector."""
    matrix = cross_product_matrix(k)
    assert torch.allclose(matrix, expected)


def test_cross_product_matrix_product_equivalence() -> None:
    """Test that the cross product matrix and the cross product are equivalent."""
    v1 = torch.tensor([1.0, 2.0, 3.0])
    v2 = torch.tensor([4.0, 5.0, 6.0])
    cross_matrix = torch.matmul(cross_product_matrix(v1), v2)
    cross_direct = torch.cross(v1, v2, dim=0)
    assert torch.allclose(cross_matrix, cross_direct)


@pytest.mark.parametrize(
    "axis, theta, expected",
    [
        (
            torch.tensor([1.0, 0.0, 0.0]),  # x-axis
            math.pi / 2,
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0],
                ]
            ),
        ),
        (
            torch.tensor([0.0, 1.0, 0.0]),  # y-axis
            math.pi / 2,
            torch.tensor(
                [
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0],
                ]
            ),
        ),
        (
            torch.tensor([0.0, 0.0, 1.0]),  # z-axis
            math.pi / 2,
            torch.tensor(
                [
                    [0.0, -1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ),
        ),
    ],
)
def test_rodrigues_rotation_matrix_principal_axes(axis: Tensor, theta: float, expected: Tensor) -> None:
    """Test that the rotation matrix is correct for the principal axes."""
    R = rodrigues_rotation_matrix(axis, theta)
    assert torch.allclose(R, expected, atol=1e-6), f"Failed for rotation around {axis}"

    # Test rotation matrix properties
    # 1. Determinant should be 1 (proper rotation)
    assert torch.allclose(torch.det(R), torch.tensor(1.0), atol=1e-6)

    # 2. Should be orthogonal (R * R^T = I)
    I = torch.eye(3)  # noqa: E741
    assert torch.allclose(R @ R.T, I, atol=1e-6)

    # 3. Inverse rotation should be transpose
    assert torch.allclose(R @ R.T, I, atol=1e-6)


def test_rodrigues_rotation_matrix_preserves_length() -> None:
    """Test that rotation preserves vector length."""
    axis = torch.tensor([1.0, 0.0, 0.0])
    theta = math.pi / 2
    R = rodrigues_rotation_matrix(axis, theta)

    v = torch.tensor([1.0, 2.0, 3.0])
    rotated = torch.matmul(R, v)
    assert torch.allclose(torch.norm(v), torch.norm(rotated))


def test_random_spherical_points_shape() -> None:
    """Test that random_spherical_points generates the correct number of points."""
    points = random_spherical_points(1.0, 100)
    assert points.shape == (100, 3)

    # Check that points are within the unit sphere
    distances = torch.norm(points, dim=1)
    assert torch.all(distances <= 1.0)
    assert torch.all(distances >= 0.0)


@pytest.mark.parametrize("radius, bounds", [(1.0, 1.0), (2.0, (0.5, 1.0)), (1.0, (0.0, 1.0))])
def test_random_spherical_points_bounds(radius: float, bounds: Union[float, Tuple[float, float]]) -> None:
    """Test that points are generated within the specified bounds."""
    num_points = 100
    points = random_spherical_points(radius, num_points, bounds)

    distances = torch.norm(points, dim=1)
    inner_bound, outer_bound = (0.0, bounds) if isinstance(bounds, float) else bounds

    # Check that all points are within bounds
    assert torch.all(distances <= outer_bound * radius)
    assert torch.all(distances >= inner_bound * radius)


def test_random_spherical_points_distribution() -> None:
    """Test that points are roughly uniformly distributed in the sphere."""
    radius = 1.0
    num_points = 100
    points = random_spherical_points(radius, num_points)

    # Check that the mean is close to the origin
    mean = torch.mean(points, dim=0)
    assert torch.allclose(mean, torch.zeros(3), atol=0.2)

    # For a uniform distribution in a sphere of radius R,
    # the standard deviation along any axis is: σ = R * sqrt(1/5)
    std = torch.std(points, dim=0)
    expected_std = 1.0 * math.sqrt(1 / 5)
    assert torch.allclose(std, torch.full_like(std, expected_std), atol=0.2)


def test_spherical_points_gradient_basic() -> None:
    """Test basic functionality of spherical_points_gradient."""
    radius = 1.0
    num_points = 100
    points, grad_norms = spherical_points_gradient(radius, num_points, return_grad_norms=True)

    # Check output shapes
    assert points.shape == (num_points, 3)
    assert isinstance(grad_norms, torch.Tensor)
    assert grad_norms.ndim == 1

    # Check points are within expected radius (accounting for ratio=0.66)
    distances = torch.norm(points, dim=1)
    assert torch.all(distances <= radius)
    assert torch.allclose(torch.mean(distances[1:]), torch.tensor(0.66), atol=1e-4)


def test_spherical_points_gradient_distribution() -> None:
    """Test that points are roughly uniformly distributed in the sphere."""
    radius = 1.0
    num_points = 100
    points = spherical_points_gradient(radius, num_points)

    # Check that the mean is close to the origin
    mean = torch.mean(points, dim=0)
    assert torch.allclose(mean, torch.zeros(3), atol=0.2)

    # For a uniform distribution in a sphere of radius R,
    # the standard deviation along any axis is: σ = R * sqrt(1/5)
    std = torch.std(points, dim=0)
    expected_std = radius * math.sqrt(1 / 5)
    assert torch.allclose(std, torch.full_like(std, expected_std), atol=0.2)


def test_spherical_points_gradient_fixed_position_none() -> None:
    """Test that the points are not fixed when fixed_position is 'none'."""
    radius = 1.0
    num_points = 100
    points = spherical_points_gradient(radius, num_points, fixed_position="none")
    assert points.shape == (num_points, 3)


def test_spherical_points_gradient_fixed_position_vertical() -> None:
    """Test that the points are vertically aligned when fixed_position is 'vertical'."""
    radius = 1.0
    num_points = 100
    points = spherical_points_gradient(radius, num_points, fixed_position="vertical")

    # First point at center
    assert torch.allclose(points[0], torch.zeros(3))
    # Second and third points only have z component
    assert torch.allclose(points[1, :2], torch.zeros(2))
    assert torch.allclose(points[2, :2], torch.zeros(2))
    # Second point above center, third point below
    assert points[1, 2] > 0
    assert points[2, 2] < 0


def test_spherical_points_gradient_fixed_position_center() -> None:
    """Test that the points are centered when fixed_position is 'center'."""
    radius = 1.0
    num_points = 100
    points = spherical_points_gradient(radius, num_points, fixed_position="center")

    # First point should be at center
    assert torch.allclose(points[0], torch.zeros(3))


@pytest.mark.parametrize("fixed_position", ["none", "center", "vertical"])
def test_spherical_points_gradient_fixed_position_convergence(
    fixed_position: Literal["none", "center", "vertical"],
) -> None:
    """Test that optimization converges with small number of steps."""
    radius = 1.0
    num_points = 100
    _, grad_norms = spherical_points_gradient(
        radius,
        num_points,
        fixed_position=fixed_position,
        max_steps=1000,
        step_size=0.01,
        step_decay=0.9995,
        convergence_threshold=0.00001,
        max_step_size=None,
        return_grad_norms=True,
    )

    # Verify convergence criteria
    diff = torch.abs(grad_norms[-2] - grad_norms[-1])
    assert torch.allclose(diff, torch.tensor(0.0), atol=1e-2)


def test_spherical_points_lloyd_basic() -> None:
    """Test basic functionality of spherical_points_lloyd."""
    radius = 1.0
    num_points = 100
    points = spherical_points_lloyd(radius, num_points)

    # Check output shape
    assert points.shape == (num_points, 3)

    # Check points are within expected radius
    distances = torch.norm(points, dim=1)
    assert torch.all(distances <= radius)


def test_spherical_points_lloyd_distribution() -> None:
    """Test that points are roughly uniformly distributed in the sphere."""
    radius = 1.0
    num_points = 100
    points = spherical_points_lloyd(radius, num_points)

    # Check that the mean is close to the origin
    mean = torch.mean(points, dim=0)
    assert torch.allclose(mean, torch.zeros(3), atol=0.2)

    # For a uniform distribution in a sphere of radius R,
    # the standard deviation along any axis is: σ = R * sqrt(1/5)
    std = torch.std(points, dim=0)
    expected_std = radius * math.sqrt(1 / 5)
    assert torch.allclose(std, torch.full_like(std, expected_std), atol=0.2)


def test_spherical_points_lloyd_fixed_position_center() -> None:
    """Test that the points are centered when fixed_position is 'center'."""
    radius = 1.0
    num_points = 100
    points = spherical_points_lloyd(radius, num_points, fixed_position="center")

    # First point should be at center
    assert torch.allclose(points[0], torch.zeros(3))


def test_spherical_points_lloyd_fixed_position_vertical() -> None:
    """Test that the points are vertically aligned when fixed_position is 'vertical'."""
    radius = 1.0
    num_points = 100
    points = spherical_points_lloyd(radius, num_points, fixed_position="vertical")

    # First point at center
    assert torch.allclose(points[0], torch.zeros(3))
    # Second and third points only have z component
    assert torch.allclose(points[1, :2], torch.zeros(2))
    assert torch.allclose(points[2, :2], torch.zeros(2))
    # Free points keep a nonzero XY spread; only the fixed points are constrained to the axis
    assert points[3:, :2].abs().max() > 0.1
    # Second point above center, third point below
    assert points[1, 2] > 0
    assert points[2, 2] < 0


@pytest.mark.parametrize("approximation", ["discretization", "monte-carlo"])
def test_spherical_points_lloyd_approximation(approximation: Literal["discretization", "monte-carlo"]) -> None:
    """Test different approximation methods."""
    radius = 1.0
    num_points = 100
    points = spherical_points_lloyd(
        radius,
        num_points,
        approximation=approximation,
        approx_n=1000,
        max_iter=100,
        momentum=0.9,
    )

    # Check points are within expected radius
    distances = torch.norm(points, dim=1)
    assert torch.all(distances <= radius)


def test_random_spherical_points_int_bounds() -> None:
    points = random_spherical_points(1.0, 50, bounds=1)
    assert points.shape == (50, 3)
    assert torch.all(points.norm(dim=1) <= 1.0)


def test_spherical_points_gradient_honors_radius() -> None:
    torch.manual_seed(0)
    radius = 0.05
    points = spherical_points_gradient(radius, 16, max_steps=50)
    distances = torch.norm(points, dim=1)
    assert torch.allclose(torch.mean(distances[1:]), torch.tensor(0.66 * radius), atol=1e-4)


@pytest.mark.parametrize(
    "rotvecs",
    [
        pytest.param(Rotation.random(200, random_state=0).as_rotvec(), id="random"),
        pytest.param(np.eye(3) * np.pi, id="half-turn-about-each-axis"),
        pytest.param(_unit_axes(50) * np.pi, id="half-turn"),
        pytest.param(_unit_axes(50) * np.deg2rad(179.99), id="near-half-turn"),
        pytest.param(np.zeros((1, 3)), id="identity"),
    ],
)
def test_rotation_matrix_to_quaternion_matches_scipy(rotvecs: np.ndarray) -> None:
    rotations = Rotation.from_rotvec(rotvecs)
    quaternion = rotation_matrix_to_quaternion(torch.tensor(rotations.as_matrix(), dtype=torch.float64))
    expected = rotations.as_quat(canonical=True)[:, [3, 0, 1, 2]]
    assert np.allclose(quaternion.numpy(), expected, atol=1e-12)


@pytest.mark.parametrize(
    "pos, expected",
    [
        pytest.param(torch.tensor([[1.0, 0.0, 2.0]]), torch.tensor([[1.0, 0.0, 2.0]]), id="positive-x-axis"),
        pytest.param(torch.tensor([[0.0, 2.0, -1.0]]), torch.tensor([[2.0, math.pi / 2, -1.0]]), id="positive-y-axis"),
        pytest.param(torch.tensor([[-3.0, 0.0, 0.0]]), torch.tensor([[3.0, math.pi, 0.0]]), id="negative-x-axis"),
        pytest.param(
            torch.tensor([[-3.0, -0.0, 0.0]]),
            torch.tensor([[3.0, -math.pi, 0.0]]),
            id="negative-x-axis-negative-zero-y",
        ),
        pytest.param(torch.tensor([[0.0, 0.0, 5.0]]), torch.tensor([[0.0, 0.0, 5.0]]), id="on-the-axis"),
    ],
)
def test_cartesian_to_cylindrical(pos: Tensor, expected: Tensor) -> None:
    assert torch.allclose(cartesian_to_cylindrical(pos), expected)


def test_cartesian_to_cylindrical_round_trip() -> None:
    torch.manual_seed(0)
    pos = torch.randn(100, 3) * 10
    cylindrical = cartesian_to_cylindrical(pos)
    rho, phi, z = cylindrical.unbind(dim=1)
    restored = torch.stack([rho * torch.cos(phi), rho * torch.sin(phi), z], dim=1)
    assert torch.allclose(restored, pos, atol=1e-5)
    assert (phi >= -math.pi).all() and (phi <= math.pi).all()


def test_transform_points_broadcasts_one_transform_over_patches() -> None:
    torch.manual_seed(0)
    pos = torch.rand(4, 5, 3)
    transform = torch.eye(4)
    transform[:3, :3] = torch.linalg.qr(torch.randn(3, 3)).Q
    transform[:3, 3] = torch.tensor([0.5, -0.2, 0.1])
    moved = transform_points(pos, transform)
    assert moved.shape == (4, 5, 3)
    assert torch.allclose(moved, pos @ transform[:3, :3].T + transform[:3, 3], atol=1e-6)


def test_transform_points_applies_a_batch_of_transforms() -> None:
    torch.manual_seed(0)
    pos = torch.rand(2, 6, 3)
    offsets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    transforms = torch.eye(4).repeat(2, 1, 1)
    transforms[:, :3, 3] = offsets
    moved = transform_points(pos, transforms)
    assert torch.allclose(moved, pos + offsets.unsqueeze(1))


def test_transform_points_runs_outside_autocast() -> None:
    pos, transform = torch.rand(100, 3) * 3.0, torch.eye(4)
    transform[:3, 3] = torch.tensor([0.01, 0.02, 0.03])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        moved = transform_points(pos, transform)
    assert torch.equal(moved, transform_points(pos, transform))


def test_transform_points_former_argument_is_deprecated() -> None:
    torch.manual_seed(0)
    pos, transform = torch.rand(10, 3), torch.eye(4)
    transform[:3, 3] = torch.tensor([0.5, -0.2, 0.1])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        expected = transform_points(pos, transform)
        assert torch.equal(transform_points(pos=pos, transform=transform), expected)

    with pytest.warns(FutureWarning, match="`points` of `transform_points` is deprecated .* use `pos`") as record:
        actual = transform_points(points=pos, transform=transform)  # type: ignore[call-arg]
    assert record[0].filename == __file__
    assert torch.equal(actual, expected)

    with pytest.raises(TypeError, match="points"):
        transform_points(pos=pos, points=pos, transform=transform)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="pos"):
        transform_points(transform=transform)  # type: ignore[call-arg]
