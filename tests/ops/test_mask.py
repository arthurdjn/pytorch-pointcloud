import pytest
import torch

from torch_pointcloud.ops.mask import instance_to_mask, mask_iou, mask_nms, mask_to_instance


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
