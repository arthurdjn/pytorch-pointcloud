import math
from typing import Literal

import pytest
import torch

from torch_pointcloud.ops.mask import instance_to_mask, mask_iou, mask_nms, mask_to_instance, matrix_nms


def test_mask_iou_matches_dense_counts() -> None:
    masks = torch.rand(40, 300, generator=torch.Generator().manual_seed(0)) < 0.1
    masks[3] = False
    dense = masks.float()
    intersection = dense @ dense.T
    sizes = dense.sum(dim=1)
    expected = intersection / (sizes[:, None] + sizes[None, :] - intersection).clamp(min=1)
    mask_index = masks.nonzero().t()
    shuffled = mask_index[:, torch.randperm(mask_index.size(1), generator=torch.Generator().manual_seed(1))]
    torch.testing.assert_close(mask_iou(mask_index, 40), expected)
    torch.testing.assert_close(mask_iou(shuffled, 40), expected)


def test_mask_iou_without_masks() -> None:
    assert mask_iou(torch.zeros(2, 0, dtype=torch.long), 0).shape == (0, 0)


def test_mask_nms_keeps_the_best_of_each_overlapping_group() -> None:
    masks = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, False, False, False],
            [False, False, False, True, True],
            [False, False, False, False, True],
        ]
    )
    keep = mask_nms(masks.nonzero().t(), torch.tensor([0.5, 0.9, 0.7, 0.8]), iou_threshold=0.4)
    assert keep.tolist() == [1, 3]


@pytest.mark.parametrize("threshold", [pytest.param(0.0, id="any-overlap"), pytest.param(1.0, id="never")])
def test_mask_nms_threshold_bounds(threshold: float) -> None:
    masks = torch.tensor([[True, True, False], [False, True, True]])
    keep = mask_nms(masks.nonzero().t(), torch.tensor([0.2, 0.6]), iou_threshold=threshold)
    assert keep.tolist() == ([1] if threshold == 0.0 else [1, 0])


def test_mask_nms_visits_equal_scores_by_increasing_index() -> None:
    """Among masks of equal score the first one is kept, and the kept masks come back in index order."""
    copies = torch.ones(64, 3, dtype=torch.bool)
    apart = torch.eye(64, dtype=torch.bool)

    assert mask_nms(copies.nonzero().t(), torch.full((64,), 0.5), iou_threshold=0.5).tolist() == [0]
    assert mask_nms(apart.nonzero().t(), torch.full((64,), 0.5), iou_threshold=0.5).tolist() == list(range(64))


def test_mask_nms_with_labels_suppresses_within_a_class() -> None:
    mask_index = torch.ones(3, 4, dtype=torch.bool).nonzero().t()
    scores, labels = torch.tensor([0.7, 0.9, 0.8]), torch.tensor([2, 5, 2])
    assert mask_nms(mask_index, scores, iou_threshold=0.5).tolist() == [1]
    assert mask_nms(mask_index, scores, iou_threshold=0.5, labels=labels).tolist() == [1, 2]


def test_mask_nms_without_masks() -> None:
    assert mask_nms(torch.zeros(2, 0, dtype=torch.long), torch.zeros(0), iou_threshold=0.5).tolist() == []


def test_mask_to_instance_gives_shared_rows_to_the_best_mask() -> None:
    masks = torch.tensor([[True, True, False, False], [False, True, True, False], [False, True, False, False]])
    out = mask_to_instance(masks.nonzero().t(), torch.tensor([0.4, 0.9, 0.9]), num_rows=4)
    assert out.tolist() == [0, 2, 1, -1]


def test_mask_to_instance_without_masks() -> None:
    out = mask_to_instance(torch.zeros(2, 0, dtype=torch.long), torch.zeros(0), num_rows=3)
    assert out.tolist() == [-1, -1, -1]


def test_instance_to_mask_numbers_the_masks_by_increasing_id() -> None:
    mask_index, ids = instance_to_mask(torch.tensor([9, -1, 2, 9, -3, 2, 5]))
    assert ids.tolist() == [2, 5, 9]
    assert mask_index.tolist() == [[2, 0, 2, 0, 1], [0, 2, 3, 5, 6]]


def test_instance_to_mask_inverts_mask_to_instance() -> None:
    instance = torch.randint(-1, 6, (200,), generator=torch.Generator().manual_seed(0))
    mask_index, ids = instance_to_mask(instance)
    back = mask_to_instance(mask_index, torch.ones(ids.numel()), num_rows=200)
    assert torch.equal(torch.where(back >= 0, ids[back.clamp(min=0)], -1), torch.where(instance >= 0, instance, -1))


def test_instance_to_mask_without_instances() -> None:
    mask_index, ids = instance_to_mask(torch.full((4,), -1))
    assert mask_index.shape == (2, 0) and ids.shape == (0,)


def test_matrix_nms_decays_the_overlaps_of_higher_scored_masks() -> None:
    """Mask 1 overlaps mask 0 (IoU 2/3); mask 2 overlaps mask 1 (IoU 1/4), already decayed by mask 0."""
    masks = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])

    scores = matrix_nms(masks, torch.tensor([0, 0, 0]), torch.tensor([0.9, 0.8, 0.7]))

    # Mask 2 takes min((1 - 0) / (1 - 0), (1 - 1/4) / (1 - 2/3)) = 1 over masks 0 and 1.
    torch.testing.assert_close(scores, torch.tensor([0.9, 0.8 / 3, 0.7]))


def test_matrix_nms_gaussian_kernel() -> None:
    masks = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]])

    scores = matrix_nms(masks, torch.tensor([0, 0]), torch.tensor([0.9, 0.8]), kernel="gaussian", sigma=2.0)

    torch.testing.assert_close(scores, torch.tensor([0.9, 0.8 * math.exp(-2.0 * (2 / 3) ** 2)]))


def test_matrix_nms_leaves_other_classes_alone() -> None:
    masks = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])

    scores = matrix_nms(masks, torch.tensor([0, 1]), torch.tensor([0.9, 0.8]))

    torch.testing.assert_close(scores, torch.tensor([0.9, 0.8]))


def test_matrix_nms_returns_the_scores_in_the_input_order() -> None:
    torch.manual_seed(0)
    masks = torch.rand(20, 50)
    labels = torch.randint(0, 3, (20,))
    scores = torch.rand(20)
    perm = torch.randperm(20)

    out = matrix_nms(masks, labels, scores)

    torch.testing.assert_close(matrix_nms(masks[perm], labels[perm], scores[perm]), out[perm])
    assert bool((out <= scores).all())
    assert out[scores.argmax()] == scores.max()


def test_matrix_nms_empty() -> None:
    scores = matrix_nms(torch.empty(0, 4), torch.empty(0, dtype=torch.long), torch.empty(0))

    assert scores.shape == (0,)


def test_matrix_nms_scores_stay_finite_with_empty_masks() -> None:
    masks = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    scores = matrix_nms(masks, torch.tensor([0, 0, 0]), torch.tensor([0.9, 0.8, 0.7]))

    torch.testing.assert_close(scores, torch.tensor([0.9, 0.8, 0.7]))


@pytest.mark.parametrize("kernel", [pytest.param("linear", id="linear"), pytest.param("gaussian", id="gaussian")])
def test_matrix_nms_scores_stay_finite_with_duplicate_masks(kernel: Literal["linear", "gaussian"]) -> None:
    masks = torch.tensor([[1.0, 1.0, 0.0]]).repeat(3, 1)

    scores = matrix_nms(masks, torch.tensor([0, 0, 0]), torch.tensor([0.9, 0.8, 0.7]), kernel=kernel)

    assert torch.isfinite(scores).all()
    assert scores[0] == 0.9
    assert (scores[1:] < 0.2).all()


@pytest.mark.parametrize(
    "mask_dtype, score_dtype",
    [
        pytest.param(torch.float16, torch.float16, id="half"),
        pytest.param(torch.bool, torch.float32, id="bool-masks"),
        pytest.param(torch.float64, torch.float32, id="double-masks"),
        pytest.param(torch.float32, torch.float64, id="double-scores"),
    ],
)
def test_matrix_nms_returns_the_dtype_of_the_scores(mask_dtype: torch.dtype, score_dtype: torch.dtype) -> None:
    masks = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])

    scores = matrix_nms(masks.to(mask_dtype), torch.tensor([0, 0, 0]), torch.tensor([0.9, 0.8, 0.7]).to(score_dtype))

    assert scores.dtype == score_dtype
    torch.testing.assert_close(scores.float(), torch.tensor([0.9, 0.8 / 3, 0.7]), atol=1e-3, rtol=0)


def test_matrix_nms_sums_half_precision_masks_in_single_precision() -> None:
    """Half-precision masks give the scores of their single-precision copy."""
    torch.manual_seed(0)
    masks = torch.rand(6, 5000).half()
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    scores = torch.rand(6)

    out = matrix_nms(masks, labels, scores)

    assert torch.equal(out, matrix_nms(masks.float(), labels, scores))


def test_matrix_nms_in_an_autocast_region() -> None:
    torch.manual_seed(0)
    masks, labels, scores = torch.rand(6, 5000), torch.tensor([0, 0, 0, 1, 1, 1]), torch.rand(6)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = matrix_nms(masks, labels, scores)

    assert torch.equal(out, matrix_nms(masks, labels, scores))


def test_matrix_nms_ranks_equal_scores_in_the_input_order() -> None:
    """Of 100 copies of a mask with one score, the first keeps it."""
    scores = matrix_nms(torch.ones(100, 4), torch.zeros(100, dtype=torch.long), torch.full((100,), 0.5))

    assert scores[0] == 0.5
    assert (scores[1:] == 0).all()


def test_matrix_nms_rejects_an_unknown_kernel() -> None:
    with pytest.raises(ValueError, match="kernel"):
        matrix_nms(torch.ones(1, 2), torch.zeros(1, dtype=torch.long), torch.ones(1), kernel="box")  # type: ignore[arg-type]
