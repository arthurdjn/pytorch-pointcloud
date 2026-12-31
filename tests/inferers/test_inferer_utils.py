"""Tests for inferer shared utilities."""

from typing import Any, Dict

import pytest
import torch

from torch_pointcloud.inferers._utils import (
    apply_transform,
    check_batch_alignment,
    gaussian_weights,
    index_select_dict,
    split_chunks,
    split_clouds,
)


def test_split_chunks_no_cap_returns_single_in_order_chunk() -> None:
    """`max_size=None` yields one chunk holding every index in order."""
    chunks = split_chunks(10, None, torch.Generator(), torch.device("cpu"))
    assert len(chunks) == 1
    assert torch.equal(chunks[0], torch.arange(10))


def test_split_chunks_below_cap_returns_single_chunk() -> None:
    """A count within the cap is not split."""
    chunks = split_chunks(5, 20, torch.Generator(), torch.device("cpu"))
    assert len(chunks) == 1
    assert torch.equal(chunks[0], torch.arange(5))


def test_split_chunks_above_cap_partitions_within_cap() -> None:
    """A count above the cap splits into ceil(n / max_size) chunks, each within the
    cap, together covering every index exactly once."""
    chunks = split_chunks(64, 20, torch.Generator().manual_seed(0), torch.device("cpu"))
    assert len(chunks) == 4  # ceil(64 / 20)
    assert sorted(c.numel() for c in chunks) == [4, 20, 20, 20]
    assert all(c.numel() <= 20 for c in chunks)
    assert torch.equal(torch.cat(chunks).sort().values, torch.arange(64))


def test_split_chunks_same_seed_is_reproducible() -> None:
    """The same generator seed produces the same partition."""
    chunks_a = split_chunks(64, 20, torch.Generator().manual_seed(7), torch.device("cpu"))
    chunks_b = split_chunks(64, 20, torch.Generator().manual_seed(7), torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(chunks_a, chunks_b))


def test_index_select_dict_slices_matching_tensors_only() -> None:
    """Tensors whose first dim equals `n_points` are indexed; tensors with a different
    leading dim and non-tensor entries pass through unchanged."""
    data: Dict[str, Any] = {
        "pos": torch.arange(12).reshape(4, 3),
        "label": torch.tensor([10, 11]),  # first dim 2 != 4: passthrough
        "name": "scene",  # non-tensor: passthrough
    }
    out = index_select_dict(data, torch.tensor([0, 2]), n_points=4)
    assert torch.equal(out["pos"], torch.tensor([[0, 1, 2], [6, 7, 8]]))
    assert torch.equal(out["label"], data["label"])
    assert out["name"] == "scene"


def test_gaussian_weights_matches_closed_form() -> None:
    """Weights equal exp(-d^2 / 2 sigma^2) for a scalar sigma."""
    d = torch.tensor([0.0, 1.0, 3.0])
    sigma = 1.5
    expected = torch.exp(-0.5 * (d / sigma) ** 2)
    assert torch.allclose(gaussian_weights(d, sigma=sigma), expected)


def test_gaussian_weights_accepts_per_row_tensor_sigma() -> None:
    """A tensor sigma broadcastable against `distances` applies a per-row radius:
    a wider sigma yields a larger weight at the same distance."""
    d = torch.ones(2, 2)
    sigma = torch.tensor([[1.0], [4.0]])  # row 0 narrow, row 1 wide
    w = gaussian_weights(d, sigma=sigma)
    assert w.shape == d.shape
    assert (w[1] > w[0]).all()


def test_gaussian_weights_zero_sigma_stays_finite() -> None:
    """A zero sigma is floored by `eps`, so weights stay finite instead of dividing
    by zero."""
    w = gaussian_weights(torch.tensor([0.0, 1.0]), sigma=0.0)
    assert torch.isfinite(w).all()


def test_check_batch_alignment_accepts_a_matching_index() -> None:
    """A batch index with one row per point passes."""
    check_batch_alignment(torch.zeros(6, 3), torch.zeros(6, dtype=torch.long), "pos", "batch")


def test_check_batch_alignment_rejects_a_shorter_index() -> None:
    """A batch index over voxels rather than points raises instead of leaving the tail unpredicted."""
    with pytest.raises(ValueError, match="has 4 rows but `data\\['pos'\\]` has 6"):
        check_batch_alignment(torch.zeros(6, 3), torch.zeros(4, dtype=torch.long), "pos", "batch")


def test_apply_transform_without_transform_returns_the_sample_and_no_map() -> None:
    """`transform=None` leaves the rows untouched and reports no inverse map."""
    sample: Dict[str, Any] = {"pos": torch.rand(5, 3)}
    out, inverse_map = apply_transform(sample, None, pos_key="pos", inverse_key="inverse")
    assert inverse_map is None
    assert torch.equal(out["pos"], sample["pos"])


def test_apply_transform_pops_the_map_and_drops_a_scene_level_one() -> None:
    """The fragment's own map is returned, never the stale scene-level value, and the caller's dict is untouched."""
    sample: Dict[str, Any] = {"pos": torch.arange(3.0).unsqueeze(-1), "inverse": torch.tensor([9, 9, 9, 9])}
    seen: Dict[str, Any] = {}

    def duplicate(data: Dict[str, Any]) -> Dict[str, Any]:
        seen.update(data)
        return {"pos": data["pos"].repeat(2, 1), "inverse": torch.arange(3)}

    out, inverse_map = apply_transform(sample, duplicate, pos_key="pos", inverse_key="inverse")
    assert "inverse" not in seen
    assert "inverse" not in out
    assert inverse_map is not None
    assert torch.equal(inverse_map, torch.arange(3))
    assert torch.equal(out["pos"][inverse_map], sample["pos"])
    assert torch.equal(sample["inverse"], torch.tensor([9, 9, 9, 9]))


def test_apply_transform_rejects_a_row_change_without_a_map() -> None:
    """A row-altering transform with no recorded map raises, with or without an `inverse_key`."""
    sample: Dict[str, Any] = {"pos": torch.rand(5, 3)}

    def drop_last(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"pos": data["pos"][:-1]}

    with pytest.raises(ValueError, match="row count \\(5 -> 4\\)"):
        apply_transform(sample, drop_last, pos_key="pos", inverse_key=None)
    with pytest.raises(ValueError, match="row count \\(5 -> 4\\)"):
        apply_transform(sample, drop_last, pos_key="pos", inverse_key="inverse")


def test_split_clouds_yields_the_rows_of_each_cloud() -> None:
    """Ids are not contiguous: the second cloud takes the second row of a per-cloud tensor."""
    data: Dict[str, Any] = {
        "pos": torch.arange(5.0).view(5, 1),
        "batch": torch.tensor([4, 1, 4, 1, 1]),
        "category": torch.tensor([10, 20]),
        "category_name": ["chair", "lamp"],
        "scale": torch.tensor(0.5),
    }
    cloud_keys = ("category", "category_name")
    clouds = list(split_clouds(data, cloud_keys=cloud_keys, pos_key="pos", batch_key="batch"))
    assert [b for b, _, _ in clouds] == [1, 4]
    assert [idx.tolist() for _, idx, _ in clouds] == [[1, 3, 4], [0, 2]]
    assert [cloud["pos"].flatten().tolist() for _, _, cloud in clouds] == [[1.0, 3.0, 4.0], [0.0, 2.0]]
    assert [cloud["batch"].tolist() for _, _, cloud in clouds] == [[0, 0, 0], [0, 0]]
    assert [cloud["category"].tolist() for _, _, cloud in clouds] == [[10], [20]]
    assert [cloud["category_name"] for _, _, cloud in clouds] == [["chair"], ["lamp"]]
    assert all(cloud["scale"] is data["scale"] for _, _, cloud in clouds)


@pytest.mark.parametrize(
    "category",
    [
        pytest.param(torch.zeros(3, 4), id="tensor"),
        pytest.param(["chair", "lamp", "mug"], id="list"),
    ],
)
def test_split_clouds_rejects_cloud_keys_without_one_row_per_cloud(category: Any) -> None:
    """The cloud 1 has no points, so the rows cannot be matched to the clouds."""
    data: Dict[str, Any] = {"pos": torch.rand(5, 3), "batch": torch.tensor([0, 0, 0, 2, 2]), "category": category}
    with pytest.raises(ValueError, match="has 3 for 2"):
        next(split_clouds(data, cloud_keys="category", pos_key="pos", batch_key="batch"))


def test_split_clouds_passes_a_tensor_with_as_many_rows_as_clouds_through() -> None:
    """Two boxes over two clouds match the number of clouds by chance."""
    data: Dict[str, Any] = {"pos": torch.rand(5, 3), "batch": torch.tensor([0, 0, 0, 1, 1]), "box": torch.zeros(2, 7)}
    with pytest.warns(UserWarning, match="Add 'box' to `cloud_keys`"):
        clouds = list(split_clouds(data, cloud_keys=(), pos_key="pos", batch_key="batch"))
    assert all(cloud["box"] is data["box"] for _, _, cloud in clouds)
