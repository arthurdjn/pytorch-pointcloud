r"""Rigid registration primitives: pairwise distances, the weighted Procrustes fit, correspondence selection, the
local-to-global registration, and coarse-to-fine patch partitions.

A rigid transform is a $4 \times 4$ matrix $T = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}$ mapping the source cloud
into the reference frame, $q = R p + t$; `ops.geometry.transform_points` applies it.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.utils import cumsum, degree, index_to_mask, mask_to_index, scatter, to_dense_batch

from torch_pointcloud.ops.cluster import knn
from torch_pointcloud.ops.geometry import transform_points
from torch_pointcloud.utils.types import OptTensor


def pairwise_squared_distance(x: Tensor, y: Tensor, normalized: bool = False) -> Tensor:
    r"""Squared Euclidean distance between every row of `x` and every row of `y`.

    Expanded as $\lVert x \rVert^2 - 2 x \cdot y + \lVert y \rVert^2$ and clamped at $0$; for unit-norm rows
    (`normalized=True`) the squared norms are known and only the inner product is computed.

    Args:
        x: Points or features, shape $(\ldots, N, C)$.
        y: Points or features, shape $(\ldots, M, C)$.
        normalized: Whether every row of `x` and `y` has unit norm.

    Returns:
        The squared distances, shape $(\ldots, N, M)$.

    Shape:
        - x: $(\ldots, N, C)$
        - y: $(\ldots, M, C)$
        - output: $(\ldots, N, M)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.registration import pairwise_squared_distance
        >>> x = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        >>> pairwise_squared_distance(x, x)
        tensor([[0., 1.],
                [1., 0.]])

        ```
    """
    xy = torch.matmul(x, y.transpose(-1, -2))
    if normalized:
        sq_distances = 2.0 - 2.0 * xy
    else:
        x2 = torch.sum(x**2, dim=-1).unsqueeze(-1)
        y2 = torch.sum(y**2, dim=-1).unsqueeze(-2)
        sq_distances = x2 - 2 * xy + y2
    return sq_distances.clamp(min=0.0)


# inspired by: https://github.com/XuyangBai/PointDSC/blob/5ca8ce5e2a4f9d0cec4b8e4dd46ce7a1be2d8e52/models/common.py#L36
def weighted_procrustes(
    src_points: Tensor,
    ref_points: Tensor,
    weights: OptTensor = None,
    weight_threshold: float = 0.0,
    eps: float = 1e-5,
) -> Tensor:
    r"""Rigid transform aligning `src_points` onto `ref_points` by weighted SVD (the Kabsch solution).

    Weights below `weight_threshold` are zeroed, then normalized to sum to one per set (a sum under `eps` is divided
    by `eps`, so a set without any positive weight gets the identity). The rotation is the closest proper rotation to
    the weighted cross-covariance, with the reflection corrected through the sign of its determinant. The fit runs in
    at least float32, outside autocast, and the transforms come back in the dtype of `src_points`.

    Args:
        src_points: Source correspondences, shape $(\ldots, N, 3)$.
        ref_points: Reference correspondences aligned to `src_points`, same shape.
        weights: Per-correspondence weights, shape $(\ldots, N)$; `None` weights every pair equally.
        weight_threshold: Weights strictly below it are ignored.
        eps: Lower bound of the weight normalizer.

    Returns:
        The transforms mapping the source onto the reference, shape $(\ldots, 4, 4)$.

    Shape:
        - src_points: $(\ldots, N, 3)$
        - ref_points: $(\ldots, N, 3)$
        - weights: $(\ldots, N)$
        - output: $(\ldots, 4, 4)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.registration import weighted_procrustes
        >>> src = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        >>> transform = weighted_procrustes(src, src + 1.0)
        >>> torch.allclose(transform[:3, 3], torch.ones(3))
        True

        ```
    """
    # SVD and determinant have no half-precision kernels, so the fit runs in at least float32 and outside autocast.
    dtype = src_points.dtype
    compute_dtype = torch.promote_types(dtype, torch.float32)
    batch_shape, num_points = src_points.shape[:-2], src_points.size(-2)
    num_sets = math.prod(batch_shape)
    with torch.autocast(src_points.device.type, enabled=False):
        src_points = src_points.reshape(num_sets, num_points, 3).to(compute_dtype)
        ref_points = ref_points.reshape(num_sets, num_points, 3).to(compute_dtype)
        if weights is None:
            weights = torch.ones_like(src_points[:, :, 0])
        weights = weights.reshape(num_sets, num_points).to(compute_dtype)
        weights = torch.where(weights < weight_threshold, torch.zeros_like(weights), weights)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=eps)
        weights = weights.unsqueeze(2)  # (B, N, 1)

        src_centroid = torch.sum(src_points * weights, dim=1, keepdim=True)  # (B, 1, 3)
        ref_centroid = torch.sum(ref_points * weights, dim=1, keepdim=True)  # (B, 1, 3)
        src_centered = src_points - src_centroid
        ref_centered = ref_points - ref_centroid

        covariance = src_centered.transpose(1, 2) @ (weights * ref_centered)  # (B, 3, 3)
        u, _, vh = torch.linalg.svd(covariance)
        v = vh.transpose(1, 2)
        ut = u.transpose(1, 2)
        sign = torch.eye(3, dtype=covariance.dtype, device=covariance.device).repeat(covariance.size(0), 1, 1)
        sign[:, 2, 2] = torch.sign(torch.det(v @ ut))
        rotation = v @ sign @ ut

        translation = ref_centroid.transpose(1, 2) - rotation @ src_centroid.transpose(1, 2)  # (B, 3, 1)
        transform = torch.eye(4, dtype=covariance.dtype, device=covariance.device).repeat(covariance.size(0), 1, 1)
        transform[:, :3, :3] = rotation
        transform[:, :3, 3] = translation.squeeze(2)
    return transform.reshape(*batch_shape, 4, 4).to(dtype)


def mutual_topk_correspondences(
    scores: Tensor,
    k: int,
    threshold: float,
    row_mask: OptTensor = None,
    col_mask: OptTensor = None,
) -> Tensor:
    r"""Entries of score matrices among the top-$k$ of both their row and their column, and above `threshold`.

    Masked rows and columns are left out of the ranking.

    Args:
        scores: Score matrices, shape $(B, N, M)$.
        k: Number of entries kept per row and per column; capped at the matrix size.
        threshold: Minimum score of a kept entry, exclusive.
        row_mask: Valid rows, shape $(B, N)$; every row when `None`.
        col_mask: Valid columns, shape $(B, M)$; every column when `None`.

    Returns:
        The selected entries, a boolean tensor of shape $(B, N, M)$.

    Shape:
        - scores: $(B, N, M)$
        - row_mask: $(B, N)$
        - col_mask: $(B, M)$
        - output: $(B, N, M)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.registration import mutual_topk_correspondences
        >>> scores = torch.tensor([[[0.9, 0.1], [0.2, 0.8]]])
        >>> mutual_topk_correspondences(scores, k=1, threshold=0.05).tolist()
        [[[True, False], [False, True]]]

        ```
    """
    k = min(k, scores.size(1), scores.size(2))
    if row_mask is not None:
        scores = scores.masked_fill(~row_mask.unsqueeze(2), -torch.inf)
    if col_mask is not None:
        scores = scores.masked_fill(~col_mask.unsqueeze(1), -torch.inf)

    selected = torch.zeros_like(scores, dtype=torch.bool)
    row_selected = selected.scatter(2, scores.topk(k=k, dim=2).indices, True)
    col_selected = selected.scatter(1, scores.topk(k=k, dim=1).indices, True)
    return row_selected & col_selected & (scores > threshold)


@torch.no_grad()
def local_to_global_registration(
    src_points: Tensor,
    ref_points: Tensor,
    scores: Tensor,
    group: Tensor,
    acceptance_radius: float,
    min_group_size: int,
    num_refinement_steps: int,
) -> Tensor:
    r"""Rigid transform of one pair from correspondences grouped into local hypotheses.

    Every group of at least `min_group_size` correspondences proposes the `weighted_procrustes` transform of its
    own correspondences; the proposal with the most inliers among all the correspondences (residual under
    `acceptance_radius`) is refit on those inliers, then refit `num_refinement_steps - 1` more times on the inliers
    of the previous fit. Without any large enough group, the first fit uses all the correspondences, and without any
    correspondence the transform is the identity. The registration runs outside autocast.

    Args:
        src_points: Source point of every correspondence, shape $(C, 3)$.
        ref_points: Reference point of every correspondence, shape $(C, 3)$.
        scores: Weight of every correspondence, shape $(C,)$.
        group: Hypothesis every correspondence belongs to, shape $(C,)$, sorted.
        acceptance_radius: Residual under which a correspondence is an inlier of a transform.
        min_group_size: Number of correspondences a group needs to propose a transform.
        num_refinement_steps: Number of fits on the inliers of the selected transform.

    Returns:
        The transform moving the source onto the reference, shape $(4, 4)$.

    Shape:
        - src_points: $(C, 3)$
        - ref_points: $(C, 3)$
        - scores: $(C,)$
        - group: $(C,)$
        - output: $(4, 4)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.registration import local_to_global_registration
        >>> src = torch.rand(8, 3)
        >>> group = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        >>> transform = local_to_global_registration(src, src + 0.5, torch.ones(8), group, 0.1, 3, 5)
        >>> torch.allclose(transform[:3, 3], torch.full((3,), 0.5), atol=1e-4)
        True

        ```
    """
    if src_points.size(0) == 0:
        return torch.eye(4, dtype=src_points.dtype, device=src_points.device)

    def inlier_scores(transform: Tensor) -> Tensor:
        residuals = torch.linalg.norm(ref_points - transform_points(src_points, transform), dim=1)
        return scores * (residuals < acceptance_radius).float()

    # Residuals in half precision would blur the inlier test, so the registration runs outside autocast.
    with torch.autocast(src_points.device.type, enabled=False):
        counts = torch.bincount(group)
        proposals = mask_to_index(counts >= min_group_size)
        if proposals.numel() > 0:
            max_group_size = int(counts[proposals].max())
            group_src_points, _ = to_dense_batch(src_points, group, max_num_nodes=max_group_size)
            group_ref_points, _ = to_dense_batch(ref_points, group, max_num_nodes=max_group_size)
            group_scores, _ = to_dense_batch(scores, group, max_num_nodes=max_group_size)
            transforms = weighted_procrustes(
                group_src_points[proposals], group_ref_points[proposals], group_scores[proposals]
            )
            aligned = transform_points(src_points.unsqueeze(0), transforms)  # (P, C, 3)
            inliers = torch.linalg.norm(ref_points.unsqueeze(0) - aligned, dim=2) < acceptance_radius
            current_scores = scores * inliers[inliers.sum(dim=1).argmax()].float()
        else:
            current_scores = inlier_scores(weighted_procrustes(src_points, ref_points, scores))

        transform = weighted_procrustes(src_points, ref_points, current_scores)
        for _ in range(num_refinement_steps - 1):
            transform = weighted_procrustes(src_points, ref_points, inlier_scores(transform))
    return transform


@torch.no_grad()
def ransac_registration(
    src_points: Tensor,
    ref_points: Tensor,
    correspondences: Tensor,
    distance_threshold: float,
    sample_size: int = 3,
    max_iterations: int = 50000,
    max_validations: int = 1000,
    edge_length_ratio: float = 0.9,
    batch: OptTensor = None,
    ref_batch: OptTensor = None,
    batch_size: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    r"""Rigid transform of every pair by RANSAC over putative correspondences, scored by the overlap of the clouds.

    Every pair draws `max_iterations` hypotheses of `sample_size` of its correspondences, uniformly at random. A
    hypothesis is validated when the lengths of every edge between its source points and between its reference points
    agree within `edge_length_ratio`, and when the `weighted_procrustes` fit of its correspondences moves each of its
    source points within `distance_threshold` of its reference point. The first `max_validations` validated
    hypotheses of every pair, in draw order, are scored by their fitness, the fraction of the source points of the
    pair whose nearest reference point lies closer than `distance_threshold` once moved, ties broken by the root mean
    square of those distances; the best one is returned as fitted, without refinement. A pair without any validated
    hypothesis gets the identity. The registration runs outside autocast.

    Args:
        src_points: Source points, shape $(N, 3)$.
        ref_points: Reference points, shape $(M, 3)$.
        correspondences: Putative `[source, reference]` correspondences, indices into `src_points` and
            `ref_points` of the same pair, shape $(2, C)$.
        distance_threshold: Residual under which a point is an inlier of a transform.
        sample_size: Number of correspondences of a hypothesis, at least 3.
        max_iterations: Number of hypotheses drawn for every pair.
        max_validations: Number of validated hypotheses of a pair that are scored.
        edge_length_ratio: Minimum ratio between the lengths of an edge in the two clouds.
        batch: Pair of every source point, shape $(N,)$, sorted; `None` for a single pair.
        ref_batch: Pair of every reference point, shape $(M,)$, sorted; `None` for a single pair.
        batch_size: Number of pairs $B$; inferred from `batch` when `None`.
        generator: Random generator of the draws.

    Returns:
        The transform moving the source onto the reference of every pair, shape $(B, 4, 4)$.

    Shape:
        - src_points: $(N, 3)$
        - ref_points: $(M, 3)$
        - correspondences: $(2, C)$
        - batch: $(N,)$
        - ref_batch: $(M,)$
        - output: $(B, 4, 4)$

    Example:
        ```python
        import torch
        from torch_pointcloud.ops.registration import ransac_registration

        src = torch.rand(50, 3)
        correspondences = torch.arange(50).repeat(2, 1)
        transform = ransac_registration(src, src + 0.5, correspondences, 0.05, max_iterations=100)
        print(transform[0, :3, 3])  # close to (0.5, 0.5, 0.5)
        ```
    """
    if sample_size < 3:
        raise ValueError(f"`sample_size` must be at least 3, got {sample_size}.")

    if batch is None:
        batch = src_points.new_zeros(src_points.size(0), dtype=torch.long)
    if ref_batch is None:
        ref_batch = ref_points.new_zeros(ref_points.size(0), dtype=torch.long)
    if batch_size is None:
        batch_size = int(batch.max()) + 1 if batch.numel() else 1

    identity = torch.eye(4, dtype=src_points.dtype, device=src_points.device).repeat(batch_size, 1, 1)
    if correspondences.size(1) == 0:
        return identity

    with torch.autocast(src_points.device.type, enabled=False):
        src_points, ref_points = src_points.float(), ref_points.float()
        corr_batch = batch[correspondences[0]]
        order = torch.argsort(corr_batch, stable=True)
        src_corr, ref_corr = correspondences[:, order]
        counts = degree(corr_batch, batch_size, dtype=torch.long)
        ptr = cumsum(counts)[:-1]

        # A pair without correspondences draws from the last one of the previous pair and keeps none of its draws.
        draws = torch.rand(batch_size, max_iterations, sample_size, generator=generator, device=src_points.device)
        picks = (draws * counts.view(-1, 1, 1)).long().clamp(max=(counts - 1).clamp(min=0).view(-1, 1, 1))
        picks = (picks + ptr.view(-1, 1, 1)).clamp(max=src_corr.numel() - 1)
        has_corr = (counts > 0).view(-1, 1).expand(-1, max_iterations)

        sample_src, sample_ref = src_points[src_corr[picks]], ref_points[ref_corr[picks]]  # (B, I, S, 3)
        src_lengths = torch.linalg.norm(sample_src.unsqueeze(-2) - sample_src.unsqueeze(-3), dim=-1)  # (B, I, S, S)
        ref_lengths = torch.linalg.norm(sample_ref.unsqueeze(-2) - sample_ref.unsqueeze(-3), dim=-1)
        similar = (src_lengths >= ref_lengths * edge_length_ratio) & (ref_lengths >= src_lengths * edge_length_ratio)
        candidates = similar.flatten(2).all(dim=2) & has_corr
        flat = mask_to_index(candidates.flatten())
        pairs, draws_index = flat // max_iterations, flat % max_iterations

        transforms = weighted_procrustes(sample_src[pairs, draws_index], sample_ref[pairs, draws_index])  # (H, 4, 4)
        residuals = torch.linalg.norm(
            transform_points(sample_src[pairs, draws_index], transforms) - sample_ref[pairs, draws_index], dim=-1
        )
        valid = (residuals <= distance_threshold).all(dim=1)
        pairs, transforms = pairs[valid], transforms[valid]
        # Hypotheses come out ordered by pair then draw, so the first `max_validations` of every pair are scored.
        rank = (
            torch.arange(pairs.numel(), device=pairs.device)
            - cumsum(degree(pairs, batch_size, dtype=torch.long))[pairs]
        )
        scored = rank < max_validations
        pairs, transforms = pairs[scored], transforms[scored]
        if pairs.numel() == 0:
            return identity

        num_hypotheses = pairs.numel()
        src_dense, src_mask = to_dense_batch(src_points, batch, batch_size=batch_size)  # (B, N_max, 3)
        ref_dense, ref_mask = to_dense_batch(ref_points, ref_batch, batch_size=batch_size)  # (B, M_max, 3)
        moved = transform_points(src_dense[pairs], transforms)[src_mask[pairs]]  # (H * N_b, 3)
        moved_batch = mask_to_index(src_mask[pairs].flatten()) // src_mask.size(1)
        targets = ref_dense[pairs][ref_mask[pairs]]  # (H * M_b, 3)
        targets_batch = mask_to_index(ref_mask[pairs].flatten()) // ref_mask.size(1)
        query, nearest = knn(targets, moved, k=1, batch_x=targets_batch, batch_y=moved_batch, batch_size=num_hypotheses)
        sq_distances = torch.sum((moved[query] - targets[nearest]) ** 2, dim=1)
        inliers = sq_distances < distance_threshold**2
        hypothesis = moved_batch[query]
        num_inliers = scatter(inliers.float(), hypothesis, dim=0, dim_size=num_hypotheses, reduce="sum")
        fitness = num_inliers / src_mask.sum(dim=1)[pairs]
        inlier_sq = scatter(sq_distances * inliers, hypothesis, dim=0, dim_size=num_hypotheses, reduce="sum")
        rmse = torch.sqrt(inlier_sq / num_inliers.clamp(min=1))

        # Best fitness, then lowest RMSE, then first drawn: stable sorts from the last key to the first.
        best = torch.argsort(rmse, stable=True)
        best = best[torch.argsort(-fitness[best], stable=True)]
        best = best[torch.argsort(pairs[best], stable=True)]
        first = cumsum(degree(pairs, batch_size, dtype=torch.long))[:-1]
        has_hypothesis = degree(pairs, batch_size, dtype=torch.long) > 0
        selected = transforms[best[first.clamp(max=num_hypotheses - 1)]]
        return torch.where(has_hypothesis.view(-1, 1, 1), selected.to(identity.dtype), identity)


@torch.no_grad()
def point_to_node_partition(
    points: Tensor,
    nodes: Tensor,
    point_limit: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Assign every point to its nearest node and gather each node's patch of at most `point_limit` points.

    A patch holds the points assigned to the node, nearest first; a node with more points than `point_limit`
    keeps the nearest ones, a node with fewer is padded with the index $N$ (a shadow row) and masked.

    Args:
        points: Fine points, shape $(N, 3)$.
        nodes: Coarse points, shape $(M, 3)$.
        point_limit: Patch size $K$.

    Returns:
        A tuple `(point_to_node, node_masks, node_knn_indices, node_knn_masks)`: the node of every point $(N,)$,
        whether each node received at least one point $(M,)$, the patch point indices $(M, K)$ padded with $N$, and
        the validity of every patch slot $(M, K)$.

    Shape:
        - points: $(N, 3)$
        - nodes: $(M, 3)$
        - output: $(N,)$, $(M,)$, $(M, K)$ and $(M, K)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.registration import point_to_node_partition
        >>> points = torch.tensor([[0.0, 0, 0], [0.1, 0, 0], [5.0, 0, 0]])
        >>> nodes = torch.tensor([[0.0, 0, 0], [5.0, 0, 0]])
        >>> point_to_node, node_masks, knn_indices, knn_masks = point_to_node_partition(points, nodes, 2)
        >>> point_to_node.tolist(), knn_indices.tolist(), knn_masks.tolist()
        ([0, 0, 1], [[0, 1], [2, 3]], [[True, True], [True, False]])

        ```
    """
    sq_dist_mat = pairwise_squared_distance(nodes, points)  # (M, N)
    point_to_node = sq_dist_mat.min(dim=0)[1]  # (N,)
    node_masks = index_to_mask(point_to_node, size=nodes.size(0))

    matching_masks = torch.zeros_like(sq_dist_mat, dtype=torch.bool)
    point_indices = torch.arange(points.size(0), device=points.device)
    matching_masks[point_to_node, point_indices] = True
    sq_dist_mat.masked_fill_(~matching_masks, 1e12)

    k = min(point_limit, points.size(0))
    node_knn_indices = sq_dist_mat.topk(k=k, dim=1, largest=False)[1]  # (M, k)
    node_knn_node_indices = point_to_node[node_knn_indices]  # (M, k)
    node_indices = torch.arange(nodes.size(0), device=nodes.device).unsqueeze(1).expand(-1, k)
    node_knn_masks = node_knn_node_indices == node_indices
    node_knn_indices.masked_fill_(~node_knn_masks, points.size(0))
    if k < point_limit:
        node_knn_indices = F.pad(node_knn_indices, (0, point_limit - k), value=points.size(0))
        node_knn_masks = F.pad(node_knn_masks, (0, point_limit - k), value=False)
    return point_to_node, node_masks, node_knn_indices, node_knn_masks


@torch.no_grad()
def node_correspondences(
    src_nodes: Tensor,
    ref_nodes: Tensor,
    src_knn_points: Tensor,
    ref_knn_points: Tensor,
    transform: Tensor,
    radius: float,
    src_masks: OptTensor = None,
    ref_masks: OptTensor = None,
    src_knn_masks: OptTensor = None,
    ref_knn_masks: OptTensor = None,
) -> Tuple[Tensor, Tensor]:
    r"""Ground-truth node (patch) correspondences and their overlap ratios under a known transform.

    Two patches correspond when, after moving the source into the reference frame, they share points closer than
    `radius`. The overlap of a pair is the mean of the fraction of reference patch points with a match and the
    fraction of source patch points with a match. Pairs whose enclosing spheres cannot intersect are skipped.

    Args:
        src_nodes: Source nodes, shape $(N, 3)$.
        ref_nodes: Reference nodes, shape $(M, 3)$.
        src_knn_points: Source patches, shape $(N, K, 3)$.
        ref_knn_points: Reference patches, shape $(M, K, 3)$.
        transform: Ground-truth transform of the source onto the reference, shape $(4, 4)$.
        radius: Distance under which two points match.
        src_masks: Nodes of the source with a non-empty patch, shape $(N,)$.
        ref_masks: Nodes of the reference with a non-empty patch, shape $(M,)$.
        src_knn_masks: Validity of the source patch slots, shape $(N, K)$.
        ref_knn_masks: Validity of the reference patch slots, shape $(M, K)$.

    Returns:
        A tuple `(corr_indices, corr_overlaps)`: the `(source node, reference node)` index pairs with a positive
        overlap, shape $(C, 2)$, ordered by reference node, and their overlap ratios, shape $(C,)$.

    Shape:
        - src_nodes: $(N, 3)$
        - ref_nodes: $(M, 3)$
        - src_knn_points: $(N, K, 3)$
        - ref_knn_points: $(M, K, 3)$
        - transform: $(4, 4)$
        - src_masks: $(N,)$
        - ref_masks: $(M,)$
        - src_knn_masks: $(N, K)$
        - ref_knn_masks: $(M, K)$
        - output: $(C, 2)$ and $(C,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.registration import node_correspondences
        >>> nodes = torch.tensor([[0.0, 0, 0], [5.0, 0, 0]])
        >>> patches = nodes.unsqueeze(1) + torch.tensor([[[0.0, 0, 0], [0.1, 0, 0]]])
        >>> corr, overlaps = node_correspondences(nodes, nodes, patches, patches, torch.eye(4), radius=0.05)
        >>> corr.tolist(), overlaps.tolist()
        ([[0, 0], [1, 1]], [1.0, 1.0])

        ```
    """
    src_nodes = transform_points(src_nodes, transform)
    src_knn_points = transform_points(src_knn_points, transform)

    if ref_masks is None:
        ref_masks = torch.ones(ref_nodes.size(0), dtype=torch.bool, device=ref_nodes.device)
    if src_masks is None:
        src_masks = torch.ones(src_nodes.size(0), dtype=torch.bool, device=src_nodes.device)
    if ref_knn_masks is None:
        ref_knn_masks = torch.ones(ref_knn_points.shape[:2], dtype=torch.bool, device=ref_nodes.device)
    if src_knn_masks is None:
        src_knn_masks = torch.ones(src_knn_points.shape[:2], dtype=torch.bool, device=src_nodes.device)

    node_mask_mat = ref_masks.unsqueeze(1) & src_masks.unsqueeze(0)  # (M, N)

    ref_knn_dists = torch.linalg.norm(ref_knn_points - ref_nodes.unsqueeze(1), dim=-1)  # (M, K)
    ref_knn_dists.masked_fill_(~ref_knn_masks, 0.0)
    ref_max_dists = ref_knn_dists.max(1)[0]
    src_knn_dists = torch.linalg.norm(src_knn_points - src_nodes.unsqueeze(1), dim=-1)  # (N, K)
    src_knn_dists.masked_fill_(~src_knn_masks, 0.0)
    src_max_dists = src_knn_dists.max(1)[0]
    dist_mat = torch.sqrt(pairwise_squared_distance(ref_nodes, src_nodes))  # (M, N)
    intersect_mat = (ref_max_dists.unsqueeze(1) + src_max_dists.unsqueeze(0) + radius - dist_mat) > 0
    intersect_mat = intersect_mat & node_mask_mat
    sel_ref_indices, sel_src_indices = torch.nonzero(intersect_mat, as_tuple=True)

    ref_knn_masks = ref_knn_masks[sel_ref_indices]  # (P, K)
    src_knn_masks = src_knn_masks[sel_src_indices]  # (P, K)
    ref_knn_points = ref_knn_points[sel_ref_indices]  # (P, K, 3)
    src_knn_points = src_knn_points[sel_src_indices]  # (P, K, 3)
    point_mask_mat = ref_knn_masks.unsqueeze(2) & src_knn_masks.unsqueeze(1)  # (P, K, K)

    dist_mat = pairwise_squared_distance(ref_knn_points, src_knn_points)  # (P, K, K)
    dist_mat.masked_fill_(~point_mask_mat, 1e12)
    point_overlap_mat = dist_mat < radius**2
    ref_overlap_counts = torch.count_nonzero(point_overlap_mat.sum(-1), dim=-1).float()
    src_overlap_counts = torch.count_nonzero(point_overlap_mat.sum(-2), dim=-1).float()
    ref_overlaps = ref_overlap_counts / ref_knn_masks.sum(-1).float()
    src_overlaps = src_overlap_counts / src_knn_masks.sum(-1).float()
    overlaps = (ref_overlaps + src_overlaps) / 2

    overlap_masks = overlaps > 0
    corr_indices = torch.stack([sel_src_indices[overlap_masks], sel_ref_indices[overlap_masks]], dim=1)
    return corr_indices, overlaps[overlap_masks]


def rotation_angle(rotation: Tensor, other: Optional[Tensor] = None) -> Tensor:
    r"""Angle of a rotation, or of the relative rotation between two rotations, in degrees.

    With $R = R_1^\top R_2$, $\theta = \operatorname{atan2}\left(\frac{\lVert R - R^\top \rVert_F}{2 \sqrt{2}},
    \frac{\operatorname{tr}(R) - 1}{2}\right)$, the isotropic rotation error of registration benchmarks when `other`
    is the ground truth. The sine keeps the angle accurate near $0$ and $180$ degrees, where the arccosine of the
    trace alone loses most of its digits in single precision.

    Args:
        rotation: Rotation matrices, shape $(\ldots, 3, 3)$.
        other: Rotation matrices to compare with, same shape; `None` measures `rotation` against the identity.

    Returns:
        The angles in degrees, shape $(\ldots)$.

    Shape:
        - rotation: $(\ldots, 3, 3)$
        - other: $(\ldots, 3, 3)$
        - output: $(\ldots)$

    Example:
        ```pycon
        >>> import math
        >>> import torch
        >>> from torch_pointcloud.ops.registration import rotation_angle
        >>> c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
        >>> rotation_angle(torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])).round().item()
        30.0

        ```
    """
    relative = rotation if other is None else rotation.transpose(-1, -2) @ other
    trace = relative[..., 0, 0] + relative[..., 1, 1] + relative[..., 2, 2]
    sine = torch.linalg.norm(relative - relative.transpose(-1, -2), dim=(-2, -1)) / (2 * math.sqrt(2))
    return torch.rad2deg(torch.atan2(sine, 0.5 * (trace - 1.0)))
