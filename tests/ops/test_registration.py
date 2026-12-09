import math
from typing import Tuple

import pytest
import torch
from torch import Tensor

from torch_pointcloud.ops.geometry import transform_points
from torch_pointcloud.ops.registration import (
    local_to_global_registration,
    mutual_topk_correspondences,
    node_correspondences,
    pairwise_squared_distance,
    point_to_node_partition,
    ransac_registration,
    rotation_angle,
    weighted_procrustes,
)
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE


def _rotation(axis: str, degrees: float) -> torch.Tensor:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    if axis == "z":
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _transform(rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    transform = torch.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def test_pairwise_squared_distance_matches_cdist() -> None:
    torch.manual_seed(0)
    x, y = torch.randn(5, 3), torch.randn(7, 3)
    expected = torch.cdist(x, y) ** 2
    assert torch.allclose(pairwise_squared_distance(x, y), expected, atol=1e-5)


def test_pairwise_squared_distance_normalized() -> None:
    torch.manual_seed(0)
    x = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    y = torch.nn.functional.normalize(torch.randn(6, 8), dim=1)
    assert torch.allclose(pairwise_squared_distance(x, y, normalized=True), pairwise_squared_distance(x, y), atol=1e-5)


def test_weighted_procrustes_recovers_rigid_transform() -> None:
    torch.manual_seed(0)
    src = torch.randn(50, 3)
    transform = _transform(_rotation("z", 40.0) @ _rotation("x", -25.0), torch.tensor([0.5, -1.0, 2.0]))
    ref = transform_points(src, transform)
    estimated = weighted_procrustes(src, ref)
    assert torch.allclose(estimated, transform, atol=1e-5)


def test_weighted_procrustes_ignores_zero_weight_outliers() -> None:
    torch.manual_seed(0)
    src = torch.randn(40, 3)
    transform = _transform(_rotation("z", 90.0), torch.tensor([1.0, 0.0, 0.0]))
    ref = transform_points(src, transform)
    ref[:5] += 10.0  # outliers
    weights = torch.ones(40)
    weights[:5] = 0.0
    estimated = weighted_procrustes(src, ref, weights)
    assert torch.allclose(estimated, transform, atol=1e-4)


def test_weighted_procrustes_batched_matches_single() -> None:
    torch.manual_seed(0)
    src = torch.randn(2, 30, 3)
    transforms = torch.stack(
        [
            _transform(_rotation("z", 10.0), torch.tensor([0.1, 0.2, 0.3])),
            _transform(_rotation("x", 70.0), torch.tensor([-1.0, 0.0, 1.0])),
        ]
    )
    ref = transform_points(src, transforms)
    batched = weighted_procrustes(src, ref)
    assert batched.shape == (2, 4, 4)
    assert torch.allclose(batched, transforms, atol=1e-5)
    assert torch.allclose(batched[1], weighted_procrustes(src[1], ref[1]), atol=1e-6)


def test_weighted_procrustes_broadcasts_leading_dimensions() -> None:
    torch.manual_seed(0)
    src = torch.rand(2, 3, 10, 3)
    ref = src + torch.tensor([0.1, 0.2, 0.3])
    weights = torch.rand(2, 3, 10)
    transforms = weighted_procrustes(src, ref, weights)
    assert transforms.shape == (2, 3, 4, 4)
    assert torch.allclose(transforms[1, 2], weighted_procrustes(src[1, 2], ref[1, 2], weights[1, 2]), atol=1e-6)


def test_point_to_node_partition_pads_small_patches() -> None:
    points = torch.tensor([[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [5.0, 0, 0]])
    nodes = torch.tensor([[0.0, 0, 0], [5.0, 0, 0], [20.0, 0, 0]])
    point_to_node, node_masks, knn_indices, knn_masks = point_to_node_partition(points, nodes, point_limit=2)
    assert point_to_node.tolist() == [0, 0, 0, 1]
    assert node_masks.tolist() == [True, True, False]
    # Node 0 keeps its two nearest points, node 1 its single point padded with the shadow index, node 2 is empty.
    assert knn_indices.tolist() == [[0, 1], [3, 4], [4, 4]]
    assert knn_masks.tolist() == [[True, True], [True, False], [False, False]]


def test_node_correspondences_overlap_under_transform() -> None:
    """The pairs come as `(source node, reference node)`, ordered by reference node."""
    ref_nodes = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [10.0, 0, 0]])
    offsets = torch.tensor([[[0.0, 0, 0], [0.02, 0, 0], [0.0, 0.02, 0]]])
    ref_patches = ref_nodes.unsqueeze(1) + offsets
    transform = _transform(torch.eye(3), torch.tensor([0.0, 0.0, 0.3]))
    order = torch.tensor([2, 0, 1])  # source node i is reference node order[i]
    src_nodes = transform_points(ref_nodes[order], torch.linalg.inv(transform))
    src_patches = transform_points(ref_patches[order], torch.linalg.inv(transform))
    corr, overlaps = node_correspondences(src_nodes, ref_nodes, src_patches, ref_patches, transform, radius=0.05)
    assert corr.tolist() == [[1, 0], [2, 1], [0, 2]]
    assert torch.allclose(overlaps, torch.ones(3))


def test_node_correspondences_masks_empty_nodes() -> None:
    nodes = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]])
    patches = nodes.unsqueeze(1).repeat(1, 2, 1)
    knn_masks = torch.tensor([[True, True], [True, False]])
    node_masks = torch.tensor([True, False])
    corr, _ = node_correspondences(
        nodes, nodes, patches, patches, torch.eye(4), 0.05, node_masks, node_masks, knn_masks, knn_masks
    )
    assert corr.tolist() == [[0, 0]]


@pytest.mark.parametrize("degrees", [0.0, 30.0, 120.0, 180.0])
def test_rotation_angle(degrees: float) -> None:
    rotation = _rotation("z", degrees)
    assert rotation_angle(rotation).item() == pytest.approx(degrees, abs=1e-3)
    assert rotation_angle(rotation, rotation).item() == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("degrees", [0.0, 0.01, 0.24, 179.99])
def test_rotation_angle_is_accurate_in_single_precision(degrees: float) -> None:
    torch.manual_seed(0)
    base = torch.linalg.qr(torch.randn(64, 3, 3, dtype=torch.float64)).Q
    moved = base @ _rotation("z", degrees).double()
    angles = rotation_angle(base.float(), moved.float())
    assert angles.dtype == torch.float32
    assert (angles - degrees).abs().max().item() < 1e-4


def test_rotation_angle_has_a_finite_gradient_at_the_identity() -> None:
    rotation = torch.eye(3, requires_grad=True)
    rotation_angle(rotation, torch.eye(3)).backward()
    assert rotation.grad is not None and torch.isfinite(rotation.grad).all()


def test_point_to_node_partition_pads_to_point_limit_with_few_points() -> None:
    points = torch.tensor([[0.0, 0, 0], [5.0, 0, 0]])
    nodes = torch.tensor([[0.0, 0, 0], [5.0, 0, 0]])
    _, _, knn_indices, knn_masks = point_to_node_partition(points, nodes, point_limit=4)
    assert knn_indices.shape == (2, 4) and knn_masks.shape == (2, 4)
    assert knn_indices.tolist() == [[0, 2, 2, 2], [1, 2, 2, 2]]
    assert knn_masks.tolist() == [[True, False, False, False], [True, False, False, False]]


def test_mutual_topk_correspondences_keeps_mutual_entries_above_threshold() -> None:
    scores = torch.tensor([[[0.9, 0.0, 0.0], [0.7, 0.1, 0.03], [0.0, 0.6, 0.02]]])
    selected = mutual_topk_correspondences(scores, k=1, threshold=0.05)
    # (1, 0) is the best of its row but not of its column.
    assert selected.tolist() == [[[True, False, False], [False, False, False], [False, True, False]]]
    assert not mutual_topk_correspondences(scores, k=1, threshold=0.95).any()
    masked = mutual_topk_correspondences(scores, k=2, threshold=0.05, row_mask=torch.tensor([[True, False, True]]))
    assert not masked[0, 1].any()
    masked = mutual_topk_correspondences(scores, k=2, threshold=0.05, col_mask=torch.tensor([[False, True, True]]))
    assert not masked[0, :, 0].any() and masked[0, 2, 1]
    assert mutual_topk_correspondences(scores, k=10, threshold=0.0).shape == (1, 3, 3)


def test_mutual_topk_correspondences_ranks_the_valid_entries_only() -> None:
    scores = torch.tensor([[[0.9, 0.5, 0.0], [0.8, 0.0, 0.0], [0.0, 0.3, 0.6]]])
    # Without column 0, row 0 is matched through its second best entry.
    masked = mutual_topk_correspondences(scores, k=1, threshold=0.05, col_mask=torch.tensor([[False, True, True]]))
    assert masked.tolist() == [[[False, True, False], [False, False, False], [False, False, True]]]


@pytest.mark.parametrize("threshold", [-1.0, -3.0])
def test_mutual_topk_correspondences_ranks_log_scores(threshold: float) -> None:
    scores = torch.tensor([[[0.9, 0.5, 0.01], [0.8, 0.2, 0.01], [0.01, 0.3, 0.6]]]).log()
    selected = mutual_topk_correspondences(scores, k=1, threshold=threshold)
    assert selected.tolist() == [[[True, False, False], [False, False, False], [False, False, True]]]


def test_weighted_procrustes_does_not_depend_on_the_scale_of_the_weights() -> None:
    torch.manual_seed(0)
    transform = _transform(_rotation("z", 40.0), torch.tensor([1.0, -1.0, 0.7]))
    src = torch.rand(50, 3)
    ref = transform_points(src, transform)
    for scale in (1.0, 1e-3):
        estimated = weighted_procrustes(src, ref, torch.full((50,), scale))
        assert torch.allclose(estimated, transform, atol=1e-5)
    assert torch.equal(weighted_procrustes(src, ref, torch.zeros(50)), torch.eye(4))


def test_local_to_global_registration_selects_the_consistent_hypothesis() -> None:
    torch.manual_seed(0)
    transform = _transform(_rotation("z", 30.0), torch.tensor([0.5, -0.2, 0.1]))
    src = torch.rand(30, 3)
    ref = transform_points(src, transform)
    ref[20:] += torch.rand(10, 3) + 1.0  # the third hypothesis is all outliers
    group = torch.arange(3).repeat_interleave(10)
    estimate = local_to_global_registration(src, ref, torch.ones(30), group, 0.05, 3, 5)
    assert torch.allclose(estimate, transform, atol=1e-4)


def test_local_to_global_registration_without_large_groups_fits_all_correspondences() -> None:
    src = torch.rand(6, 3)
    transform = _transform(torch.eye(3), torch.tensor([0.3, 0.0, 0.0]))
    estimate = local_to_global_registration(
        src, transform_points(src, transform), torch.ones(6), torch.arange(6), 0.05, 3, 2
    )
    assert torch.allclose(estimate, transform, atol=1e-5)


def test_local_to_global_registration_without_correspondences_is_identity() -> None:
    empty = torch.zeros(0, 3)
    group = torch.zeros(0, dtype=torch.long)
    estimate = local_to_global_registration(empty, empty, torch.zeros(0), group, 0.05, 3, 5)
    assert torch.equal(estimate, torch.eye(4))


def test_local_to_global_registration_measures_residuals_outside_autocast() -> None:
    """In bfloat16 the residuals of points a few units from the origin would round past the acceptance radius."""
    torch.manual_seed(0)
    transform = _transform(_rotation("z", 30.0), torch.tensor([0.5, -0.2, 0.1]))
    src = torch.rand(30, 3) * 4.0
    ref = transform_points(src, transform)
    ref[20:] += torch.rand(10, 3) + 1.0
    group = torch.arange(3).repeat_interleave(10)
    expected = local_to_global_registration(src, ref, torch.ones(30), group, 0.01, 3, 5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        estimate = local_to_global_registration(src, ref, torch.ones(30), group, 0.01, 3, 5)
    assert estimate.dtype == torch.float32
    assert torch.equal(estimate, expected)


def test_weighted_procrustes_without_points_is_identity() -> None:
    estimate = weighted_procrustes(torch.zeros(0, 3), torch.zeros(0, 3))
    assert torch.equal(estimate, torch.eye(4))
    assert weighted_procrustes(torch.zeros(2, 0, 3), torch.zeros(2, 0, 3), torch.zeros(2, 0)).shape == (2, 4, 4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_weighted_procrustes_fits_half_precision_in_float32(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    src = torch.randn(40, 3)
    transform = _transform(_rotation("z", 40.0), torch.tensor([0.5, -1.0, 0.2]))
    ref = transform_points(src, transform)
    estimate = weighted_procrustes(src.to(dtype), ref.to(dtype), torch.ones(40, dtype=dtype))
    assert estimate.dtype == dtype
    assert torch.allclose(estimate.float(), transform, atol=5e-2)


def test_point_to_node_partition_batches_clouds() -> None:
    torch.manual_seed(0)
    points, nodes = [torch.rand(30, 3), torch.rand(20, 3)], [torch.rand(4, 3), torch.rand(6, 3)]
    batch = torch.tensor([0] * 30 + [1] * 20)
    node_batch = torch.tensor([0] * 4 + [1] * 6)
    point_to_node, node_masks, knn_indices, knn_masks = point_to_node_partition(
        torch.cat(points), torch.cat(nodes), 8, batch=batch, node_batch=node_batch
    )
    first = point_to_node_partition(points[0], nodes[0], 8)
    second = point_to_node_partition(points[1], nodes[1], 8)
    assert torch.equal(point_to_node, torch.cat([first[0], second[0] + 4]))
    assert torch.equal(node_masks, torch.cat([first[1], second[1]]))
    # Patch indices are global, padded with the total number of points.
    first_indices = first[2].masked_fill(~first[3], 50)
    second_indices = (second[2] + 30).masked_fill(~second[3], 50)
    assert torch.equal(knn_indices, torch.cat([first_indices, second_indices]))
    assert torch.equal(knn_masks, torch.cat([first[3], second[3]]))


def test_node_correspondences_batches_pairs() -> None:
    nodes = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [10.0, 0, 0]])
    patches = nodes.unsqueeze(1) + torch.tensor([[[0.0, 0, 0], [0.02, 0, 0]]])
    shift = _transform(torch.eye(3), torch.tensor([0.0, 0.0, 0.3]))
    src_nodes = torch.cat([nodes, transform_points(nodes[:2], torch.linalg.inv(shift))])
    src_patches = torch.cat([patches, transform_points(patches[:2], torch.linalg.inv(shift))])
    transform = torch.stack([torch.eye(4), shift])
    corr, overlaps = node_correspondences(
        src_nodes,
        torch.cat([nodes, nodes]),
        src_patches,
        torch.cat([patches, patches]),
        transform,
        radius=0.05,
        src_batch=torch.tensor([0, 0, 0, 1, 1]),
        ref_batch=torch.tensor([0, 0, 0, 1, 1, 1]),
    )
    assert corr.tolist() == [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]]
    assert torch.allclose(overlaps, torch.ones(5))


def _outlier_pair(num_points: int, outlier_ratio: float, seed: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    src = torch.rand(num_points, 3, generator=generator)
    transform = _transform(_rotation("z", 30.0) @ _rotation("x", 20.0), torch.tensor([0.3, -0.2, 0.1]))
    ref = transform_points(src, transform)
    correspondences = torch.arange(num_points).repeat(2, 1)
    num_outliers = int(outlier_ratio * num_points)
    correspondences[1, :num_outliers] = torch.randint(0, num_points, (num_outliers,), generator=generator)
    return src, ref, correspondences, transform


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_ransac_registration_recovers_the_transform_among_outliers() -> None:
    src, ref, correspondences, transform = _outlier_pair(300, 0.6, seed=0)
    estimate = ransac_registration(src, ref, correspondences, 0.02, generator=torch.Generator().manual_seed(0))
    assert estimate.shape == (1, 4, 4)
    assert torch.allclose(estimate[0], transform, atol=1e-4)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_ransac_registration_batches_pairs() -> None:
    src_a, ref_a, corr_a, transform_a = _outlier_pair(200, 0.5, seed=1)
    src_b, ref_b, corr_b, transform_b = _outlier_pair(150, 0.5, seed=2)
    estimate = ransac_registration(
        torch.cat([src_a, src_b]),
        torch.cat([ref_a, ref_b]),
        torch.cat([corr_a, corr_b + 200], dim=1),
        0.02,
        batch=torch.cat([torch.zeros(200, dtype=torch.long), torch.ones(150, dtype=torch.long)]),
        ref_batch=torch.cat([torch.zeros(200, dtype=torch.long), torch.ones(150, dtype=torch.long)]),
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.allclose(estimate[0], transform_a, atol=1e-4)
    assert torch.allclose(estimate[1], transform_b, atol=1e-4)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_ransac_registration_is_reproducible_with_a_generator() -> None:
    src, ref, correspondences, _ = _outlier_pair(100, 0.8, seed=3)
    first = ransac_registration(src, ref, correspondences, 0.02, generator=torch.Generator().manual_seed(7))
    second = ransac_registration(src, ref, correspondences, 0.02, generator=torch.Generator().manual_seed(7))
    assert torch.equal(first, second)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_ransac_registration_rejects_inconsistent_edges() -> None:
    """Correspondences that all scale the cloud by two never pass the edge length check: the identity is returned."""
    src = torch.rand(50, 3)
    correspondences = torch.arange(50).repeat(2, 1)
    estimate = ransac_registration(src, 2.0 * src, correspondences, 0.01, max_iterations=200)
    assert torch.equal(estimate, torch.eye(4).unsqueeze(0))


def test_ransac_registration_without_correspondences_is_identity() -> None:
    estimate = ransac_registration(
        torch.rand(10, 3), torch.rand(10, 3), torch.zeros(2, 0, dtype=torch.long), 0.05, batch_size=2
    )
    assert torch.equal(estimate, torch.eye(4).repeat(2, 1, 1))


def test_ransac_registration_rejects_small_samples() -> None:
    with pytest.raises(ValueError, match="sample_size"):
        ransac_registration(torch.rand(10, 3), torch.rand(10, 3), torch.arange(10).repeat(2, 1), 0.05, sample_size=2)
