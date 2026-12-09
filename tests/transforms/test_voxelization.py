from unittest.mock import Mock, patch

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.transforms import GridSampling

import torch_pointcloud.transforms as T
import torch_pointcloud.transforms.functional as F
from torch_pointcloud.transforms.voxelization import VoxelMethod, VoxelOrigin, VoxelPosReduce
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE, _SPCONV_AVAILABLE


def test_voxel_grid_basic() -> None:
    # Two points that fall in the same voxel + one in another voxel
    pos = torch.tensor([[0.05, 0.05, 0.05], [0.06, 0.06, 0.06], [1.0, 1.0, 1.0]])
    data = {"pos": pos, "feat": torch.tensor([[1.0], [3.0], [5.0]])}
    result = T.Voxelize(
        pos_key="pos",
        pos_reduce="mean",
        size=0.1,
        keys=["feat"],
        reduce=["mean"],
    )(data)
    assert result["pos"].shape[0] <= 3
    assert result["feat"].shape == (result["pos"].shape[0], 1)


def test_voxel_grid_with_dst_inverse_key() -> None:
    pos = torch.tensor([[0.05, 0.0, 0.0], [0.06, 0.0, 0.0], [1.0, 0.0, 0.0]])
    result = T.Voxelize(
        pos_key="pos",
        pos_reduce="mean",
        size=0.1,
        dst_inverse_key="inverse",
    )({"pos": pos})
    # `inverse` maps each original point to its voxel index
    assert result["inverse"].shape == (3,)
    assert result["inverse"][0] == result["inverse"][1]
    assert result["inverse"][0] != result["inverse"][2]


def test_voxel_grid_grid_pos_key() -> None:
    pos = torch.tensor([[0.05, 0.0, 0.0], [1.0, 0.0, 0.0]])
    result = T.Voxelize(
        pos_key="pos",
        pos_reduce="mean",
        size=0.1,
        dst_pos_grid_key="pos_grid",
    )({"pos": pos})
    assert "pos_grid" in result
    assert result["pos_grid"].dtype == torch.long
    assert result["pos_grid"].shape == result["pos"].shape


def test_voxel_grid_grid_pos_reduce() -> None:
    pos = torch.tensor([[0.05, 0.0, 0.0], [1.0, 0.0, 0.0]])
    result = T.Voxelize(
        pos_key="pos",
        pos_reduce="grid",
        size=0.1,
    )({"pos": pos})
    assert result["pos"].dtype == torch.long


def test_voxelize_default_reduce_works_and_keeps_integer_dtype() -> None:
    """`reduce=None` (the default) averages float keys and picks a representative for integer keys."""
    pos = torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [1.9, 1.9, 1.9]])
    segment = torch.tensor([4, 4, 7])
    color = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.25, 0.25, 0.25]])
    result = T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.5, keys=["segment", "color"])(
        {"pos": pos, "segment": segment, "color": color}
    )
    assert result["segment"].dtype == torch.long
    assert sorted(result["segment"].tolist()) == [4, 7]
    assert result["color"].dtype == torch.float32
    row = result["segment"].tolist().index(4)
    assert torch.allclose(result["color"][row], torch.tensor([0.5, 0.5, 0.5]))


def test_voxelize_integer_key_non_first_reduce_stays_integer() -> None:
    pos = torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [1.9, 1.9, 1.9]])
    segment = torch.tensor([4, 6, 7])
    result = T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.5, keys=["segment"], reduce="max")(
        {"pos": pos, "segment": segment}
    )
    assert result["segment"].dtype == torch.long
    assert sorted(result["segment"].tolist()) == [6, 7]


def test_voxelize_integer_min_max_exact_above_float32_precision() -> None:
    """Integer min/max reduce natively; a float32 detour would collapse values above $2^{24}$."""
    pos = torch.zeros(2, 3)
    result = T.Voxelize(pos_key="pos", pos_reduce="mean", size=1.0, keys=["segment"], reduce="min")(
        {"pos": pos, "segment": torch.tensor([2**24 + 1, 2**24 + 2])}
    )
    assert result["segment"].dtype == torch.int64
    assert result["segment"].tolist() == [2**24 + 1]
    result = T.Voxelize(pos_key="pos", pos_reduce="mean", size=1.0, keys=["segment"], reduce="max")(
        {"pos": pos, "segment": torch.tensor([2**24, 2**24 + 1])}
    )
    assert result["segment"].tolist() == [2**24 + 1]


def test_voxelize_first_reduce_picks_first_occurrence_in_input_order() -> None:
    """`first` is the stable first point per voxel, even when voxel members are interleaved."""
    pos = torch.tensor([[0.1, 0.0, 0.0], [1.2, 0.0, 0.0], [0.3, 0.0, 0.0], [1.4, 0.0, 0.0]])
    segment = torch.tensor([10, 20, 30, 40])
    result = T.Voxelize(pos_key="pos", pos_reduce="first", size=1.0, keys=["segment"], reduce="first")(
        {"pos": pos, "segment": segment}
    )
    assert torch.equal(result["pos"], pos[[0, 1]])
    assert torch.equal(result["segment"], torch.tensor([10, 20]))


def test_voxelize_invalid_arguments_raise() -> None:
    with pytest.raises(ValueError, match="size"):
        T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.0)
    with pytest.raises(ValueError, match="pos_reduce"):
        T.Voxelize(pos_key="pos", pos_reduce="median", size=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="method"):
        T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.5, method="hash")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="origin"):
        T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.5, origin="center")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reduce"):
        T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.5, keys=["segment"], reduce="median")  # type: ignore[arg-type]


def test_voxel_grid_empty_passthrough(empty_scene: dict) -> None:
    out = T.Voxelize(
        pos_key="pos",
        pos_reduce="mean",
        size=0.1,
        dst_inverse_key="inverse",
    )(empty_scene)
    assert out["pos"].shape[0] == 0
    assert out["inverse"].shape == (0,)


def test_divisible_pad_default_does_not_write_inverse_key() -> None:
    pos = torch.randn(5, 3)
    batch = torch.zeros(5, dtype=torch.long)
    out = T.DivisiblePad(num_samples=4)({"pos": pos, "batch": batch})
    assert out["pos"].shape[0] == 8  # padded to multiple of 4
    assert "inverse" not in out


def test_divisible_pad_writes_source_to_padded_inverse() -> None:
    """`dst_inverse_key` stores a $(N_\\text{src},) \\to [0, N_\\text{padded})$ map.

    Gathering the padded `pos` with the stored map must recover the original `pos`
    exactly: this is the contract relied on by sliding-window inference.
    """
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    batch = torch.zeros(5, dtype=torch.long)
    out = T.DivisiblePad(num_samples=4, dst_inverse_key="inverse")({"pos": pos.clone(), "batch": batch})
    inverse = out["inverse"]
    assert inverse.dtype == torch.long
    assert inverse.shape == (5,)
    assert int(inverse.min()) >= 0 and int(inverse.max()) < out["pos"].shape[0]
    # Round-trip: gather the padded positions back to the source rows
    assert torch.equal(out["pos"][inverse], pos)


def test_divisible_pad_composes_through_prior_inverse() -> None:
    """When `dst_inverse_key` already exists in the dict, the new map composes via gather.

    The composed map is the outer-source -> current-predictor index map: applying it to
    padded positions recovers the outer-source positions one-shot, without intermediate
    bookkeeping.
    """
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    batch = torch.zeros(3, dtype=torch.long)
    # Simulate a prior transform that already wrote an outer-source -> input-row map.
    prior = torch.tensor([0, 1, 2], dtype=torch.long)
    out = T.DivisiblePad(num_samples=4, dst_inverse_key="inverse")(
        {"pos": pos.clone(), "batch": batch, "inverse": prior}
    )
    inverse = out["inverse"]
    assert inverse.shape == (3,)  # length = outer source size, not pre-pad size
    # Composed map gathers from padded back to outer source.
    assert torch.equal(out["pos"][inverse], pos)


def test_divisible_pad_scalar_label_passthrough() -> None:
    """0-dim tensors (e.g. classification labels) are left untouched by the gather."""
    pos = torch.randn(5, 3)
    out = T.DivisiblePad(num_samples=4)({"pos": pos, "label": torch.tensor(3)})
    assert out["pos"].shape[0] == 8
    assert out["label"].ndim == 0
    assert int(out["label"]) == 3


def test_divisible_pad_zero_points_passthrough() -> None:
    pos = torch.zeros(0, 3)
    batch = torch.zeros(0, dtype=torch.long)
    out = T.DivisiblePad(num_samples=4, dst_inverse_key="inverse")({"pos": pos, "batch": batch})
    assert out["pos"].shape == (0, 3)
    # Empty input is a no-op; no inverse needs to be recorded.
    assert "inverse" not in out


def test_voxelize_dst_inverse_key_composes_through_prior() -> None:
    """`Voxelize` composes its source-to-voxel map with an existing inverse via gather."""
    pos = torch.tensor([[0.05, 0.0, 0.0], [0.06, 0.0, 0.0], [1.0, 0.0, 0.0]])
    prior = torch.tensor([0, 1, 2], dtype=torch.long)
    out = T.Voxelize(
        pos_key="pos",
        pos_reduce="mean",
        size=0.1,
        dst_inverse_key="inverse",
    )({"pos": pos, "inverse": prior})
    inverse = out["inverse"]
    assert inverse.shape == (3,)
    # Gather voxel-mean positions back to per-source rows; first two map to the same voxel.
    recovered = out["pos"][inverse]
    assert torch.allclose(recovered[0], recovered[1])
    assert not torch.allclose(recovered[0], recovered[2])


def test_voxelize_then_divisible_pad_chain_yields_single_combined_inverse() -> None:
    """Composing Voxelize -> DivisiblePad via a shared `dst_inverse_key` collapses to one map.

    The composed inverse maps each original source row directly to a padded predictor row,
    so a one-shot gather recovers per-source predictions without any intermediate state.
    Voxelize runs pre-collate (no `batch` key), DivisiblePad synthesizes a zero batch.
    """
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [1.0, 0.0, 0.0], [1.01, 0.0, 0.0], [2.0, 0.0, 0.0]])
    pipeline = T.Compose(
        [
            T.Voxelize(
                pos_key="pos",
                pos_reduce="mean",
                size=0.1,
                dst_inverse_key="inverse",
            ),
            T.DivisiblePad(num_samples=4, dst_inverse_key="inverse"),
        ]
    )
    out = pipeline({"pos": pos.clone()})
    inverse = out["inverse"]
    assert inverse.shape == (5,)  # length = outer-source size
    n_padded = out["pos"].shape[0]
    assert int(inverse.min()) >= 0 and int(inverse.max()) < n_padded
    # Per-source gather: same-voxel sources land on the same padded row; different voxels split.
    rows = inverse.tolist()
    assert rows[0] == rows[1]  # both in voxel near origin
    assert rows[2] == rows[3]  # both in voxel near x=1
    assert len({rows[0], rows[2], rows[4]}) == 3  # three distinct voxels


def test_dynamic_voxelize_one_mean_point_per_voxel() -> None:
    pos = torch.tensor([[0.5, 0.5, 0.5], [0.7, 0.7, 0.7], [5.5, 5.5, 0.5]])
    x = torch.tensor([[1.0], [3.0], [5.0]])
    out = T.DynamicVoxelize(
        pos_key="pos",
        feature_key="x",
        voxel_size=(1.0, 1.0, 1.0),
        point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
    )({"pos": pos, "x": x})
    assert out["voxel"].shape == (2, 1, 4)
    assert out["voxel_num_points"].tolist() == [1, 1]
    assert out["pos_voxel"].tolist() == [[0, 0, 0], [0, 5, 5]]  # (z, y, x) grid indices
    assert torch.allclose(out["voxel"][0, 0], torch.tensor([0.6, 0.6, 0.6, 2.0]))
    assert torch.allclose(out["voxel"][1, 0], torch.tensor([5.5, 5.5, 0.5, 5.0]))
    assert torch.equal(out["pos"], pos)


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(
            T.DynamicVoxelize(
                pos_key="pos",
                feature_key="x",
                voxel_size=(1.0, 1.0, 1.0),
                point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
            ),
            id="dynamic",
        ),
        pytest.param(
            T.HardVoxelize(
                pos_key="pos",
                feature_key="x",
                voxel_size=(1.0, 1.0, 1.0),
                point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
                max_num_points=2,
                max_num_voxels=10,
            ),
            id="hard",
        ),
    ],
)
def test_voxelize_for_detectors_requires_the_named_feature_key(transform: T.Transform) -> None:
    with pytest.raises(KeyError, match="x"):
        transform({"pos": torch.rand(4, 3)})


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(
            T.DynamicVoxelize(
                pos_key="pos",
                voxel_size=(1.0, 1.0, 1.0),
                point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
            ),
            id="dynamic",
        ),
        pytest.param(
            T.HardVoxelize(
                pos_key="pos",
                voxel_size=(1.0, 1.0, 1.0),
                point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
                max_num_points=2,
                max_num_voxels=10,
            ),
            id="hard",
        ),
    ],
)
def test_voxelize_for_detectors_missing_pos_key_raises(transform: T.Transform) -> None:
    with pytest.raises(KeyError, match="'pos'"):
        transform({"x": torch.rand(4, 1)})


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(
            T.DynamicVoxelize(
                pos_key="pos",
                voxel_size=(1.0, 1.0, 1.0),
                point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
                allow_missing_keys=True,
            ),
            id="dynamic",
        ),
        pytest.param(
            T.HardVoxelize(
                pos_key="pos",
                voxel_size=(1.0, 1.0, 1.0),
                point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
                max_num_points=2,
                max_num_voxels=10,
                allow_missing_keys=True,
            ),
            id="hard",
        ),
    ],
)
def test_voxelize_for_detectors_missing_pos_key_raises_even_when_allowed(transform: T.Transform) -> None:
    with pytest.raises(KeyError, match="'pos'"):
        transform({"x": torch.rand(4, 1)})


def test_dynamic_voxelize_missing_feature_key_allowed_voxelizes_the_positions() -> None:
    pos = torch.tensor([[0.5, 0.5, 0.5], [5.5, 5.5, 0.5]])
    out = T.DynamicVoxelize(
        pos_key="pos",
        feature_key="x",
        voxel_size=(1.0, 1.0, 1.0),
        point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
        allow_missing_keys=True,
    )({"pos": pos})
    assert out["voxel"].shape == (2, 1, 3)


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_hard_voxelize_missing_feature_key_allowed_voxelizes_the_positions() -> None:
    pos = torch.tensor([[0.5, 0.5, 0.5], [5.5, 5.5, 0.5]])
    out = T.HardVoxelize(
        pos_key="pos",
        feature_key="x",
        voxel_size=(1.0, 1.0, 1.0),
        point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
        max_num_points=2,
        max_num_voxels=10,
        allow_missing_keys=True,
    )({"pos": pos})
    assert out["voxel"].shape == (2, 2, 3)


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_hard_voxelize_stacks_points_per_voxel() -> None:
    pos = torch.tensor([[0.5, 0.5, 0.5], [0.6, 0.6, 0.6], [5.5, 5.5, 0.5]])
    x = torch.tensor([[1.0], [2.0], [3.0]])
    out = T.HardVoxelize(
        pos_key="pos",
        feature_key="x",
        voxel_size=(1.0, 1.0, 1.0),
        point_cloud_range=(0.0, 0.0, 0.0, 8.0, 8.0, 8.0),
        max_num_points=2,
        max_num_voxels=10,
    )({"pos": pos, "x": x})
    assert out["voxel"].shape == (2, 2, 4)
    assert out["voxel_num_points"].tolist() == [2, 1]
    assert out["pos_voxel"].tolist() == [[0, 0, 0], [0, 5, 5]]  # (z, y, x) grid indices
    assert torch.allclose(out["voxel"][0, 0], torch.tensor([0.5, 0.5, 0.5, 1.0]))
    assert torch.allclose(out["voxel"][0, 1], torch.tensor([0.6, 0.6, 0.6, 2.0]))
    assert torch.allclose(out["voxel"][1, 0], torch.tensor([5.5, 5.5, 0.5, 3.0]))
    assert torch.allclose(out["voxel"][1, 1], torch.zeros(4))  # padding past the voxel's point count
    assert torch.equal(out["pos"], pos)


def test_voxelize_default_does_not_write_inverse_key() -> None:
    pos = torch.tensor([[0.05, 0.0, 0.0], [0.06, 0.0, 0.0], [1.0, 0.0, 0.0]])
    out = T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.1)({"pos": pos})
    assert out["pos"].shape[0] == 2
    assert "inverse" not in out


def test_voxelize_dst_pos_grid_key_written_for_every_pos_reduce() -> None:
    pos = torch.tensor([[0.05, 0.0, 0.0], [0.06, 0.0, 0.0], [1.0, 0.0, 0.0]])
    grid = T.Voxelize(pos_key="pos", pos_reduce="grid", size=0.1, dst_pos_grid_key="pos_grid")({"pos": pos})
    first = T.Voxelize(pos_key="pos", pos_reduce="first", size=0.1, dst_pos_grid_key="pos_grid")({"pos": pos})
    assert torch.equal(grid["pos_grid"], grid["pos"])
    assert torch.equal(first["pos_grid"], grid["pos"])
    assert torch.equal(first["pos"], pos[[0, 2]])


@pytest.mark.parametrize(
    "origin, inverse",
    [
        pytest.param("grid", [0, 0, 1], id="grid"),
        pytest.param("min", [0, 0, 0], id="min"),
    ],
)
def test_voxelize_origin_places_the_grid(origin: VoxelOrigin, inverse: list) -> None:
    """The `grid` origin puts a voxel boundary at 0.25, the `min` origin starts the first voxel at 0.1."""
    pos = torch.tensor([[0.1], [0.2], [0.3]])
    _, result = F.voxelize(pos, size=0.25, origin=origin, return_inverse=True)
    assert result.tolist() == inverse


def test_voxelize_grid_origin_starts_at_or_below_the_minimum() -> None:
    """`floor(0.9 / 0.1) * 0.1` rounds above 0.9 in float32: the minimum lies in the cell below that start."""
    pos = torch.tensor([[0.9, 0.0, 0.0], [0.95, 0.0, 0.0], [1.05, 0.0, 0.0], [0.92, 0.31, 0.0]])
    voxels, inverse = F.voxelize(pos, size=0.1, reduce="grid", return_inverse=True)
    assert voxels[inverse].tolist() == [[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 3, 0]]


@pytest.mark.parametrize(
    "method",
    [
        pytest.param("grid", id="grid"),
        pytest.param("fnv", id="fnv"),
    ],
)
def test_voxelize_counts_the_cells_from_the_lowest_occupied_one(method: VoxelMethod) -> None:
    """`floor(-2.24 / 0.02) * 0.02` is -2.26 in float64: the grid starts a whole cell below the minimum."""
    pos = torch.tensor([[-2.24, 0.0, 0.0], [-2.23, 0.0, 0.0], [-2.21, 0.0, 0.0]], dtype=torch.float64)
    voxels, inverse = F.voxelize(pos, size=0.02, reduce="grid", method=method, return_inverse=True)
    assert voxels[inverse].tolist() == [[0, 0, 0], [0, 0, 0], [1, 0, 0]]


@pytest.mark.parametrize(
    "method, voxels, inverse",
    [
        pytest.param("grid", [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [3, 2, 1, 0], id="grid"),
        pytest.param("fnv", [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], [2, 1, 0, 3], id="fnv"),
    ],
)
def test_voxelize_method_orders_the_voxels(method: VoxelMethod, voxels: list, inverse: list) -> None:
    """The `grid` method sorts the voxels with the first axis varying fastest, the `fnv` method by their hash."""
    pos = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    result, result_inverse = F.voxelize(pos, size=1.0, reduce="grid", method=method, return_inverse=True)
    assert result.tolist() == voxels
    assert result_inverse.tolist() == inverse


def test_voxelize_positions_without_an_axis_dimension() -> None:
    voxels, inverse = F.voxelize(torch.tensor([0.1, 0.2, 0.3, 0.9]), size=0.25, reduce="grid", return_inverse=True)
    assert voxels.tolist() == [0, 1, 3]
    assert inverse.tolist() == [0, 0, 1, 2]


def test_voxelize_integer_positions_with_a_fractional_size() -> None:
    voxels, inverse = F.voxelize(torch.arange(7).unsqueeze(1), size=2.5, reduce="grid", return_inverse=True)
    assert voxels.tolist() == [[0], [1], [2]]
    assert inverse.tolist() == [0, 0, 0, 1, 1, 2, 2]


def test_voxelize_half_precision_positions_get_the_cells_of_single_precision() -> None:
    generator = torch.Generator().manual_seed(0)
    pos = (torch.rand(1000, 3, generator=generator) * 4.0).half()
    voxels, inverse = F.voxelize(pos, size=0.02, reduce="grid", return_inverse=True)
    expected_voxels, expected_inverse = F.voxelize(pos.float(), size=0.02, reduce="grid", return_inverse=True)
    assert torch.equal(voxels, expected_voxels)
    assert torch.equal(inverse, expected_inverse)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available"))],
)
@pytest.mark.parametrize(
    "origin, method",
    [
        pytest.param("grid", "grid", id="origin-grid-method-grid"),
        pytest.param("grid", "fnv", id="origin-grid-method-fnv"),
        pytest.param("min", "grid", id="origin-min-method-grid"),
        pytest.param("min", "fnv", id="origin-min-method-fnv"),
    ],
)
def test_voxelize_gives_each_voxel_the_cell_of_its_points(
    device: str,
    origin: VoxelOrigin,
    method: VoxelMethod,
) -> None:
    """Points on the boundaries of 0.02 cells and between them, on a line and in space, with the minimum at zero."""
    k = torch.arange(100, dtype=torch.float32)
    x = torch.cat([k, k + 0.5]) * 0.02
    line = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=1)
    pos = torch.cat([line, torch.stack([x, x.flip(0), x.roll(7)], dim=1)])
    cells = torch.floor(pos / 0.02).long()

    voxels, inverse = F.voxelize(
        pos.to(device),
        size=0.02,
        reduce="grid",
        origin=origin,
        method=method,
        return_inverse=True,
    )
    assert len(torch.unique(voxels, dim=0)) == len(voxels)
    assert torch.equal(voxels[inverse].cpu(), cells)

    transform = T.Voxelize(
        pos_key="pos",
        pos_reduce="first",
        size=0.02,
        origin=origin,
        method=method,
        dst_inverse_key="inverse",
        dst_pos_grid_key="pos_grid",
    )
    data = transform({"pos": pos.to(device)})
    assert len(torch.unique(data["pos_grid"], dim=0)) == len(data["pos_grid"])
    assert torch.equal(data["pos_grid"][data["inverse"]].cpu(), cells)


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
@pytest.mark.parametrize(
    "origin, method",
    [
        pytest.param("grid", "grid", id="origin-grid-method-grid"),
        pytest.param("grid", "fnv", id="origin-grid-method-fnv"),
        pytest.param("min", "grid", id="origin-min-method-grid"),
        pytest.param("min", "fnv", id="origin-min-method-fnv"),
    ],
)
def test_voxelize_is_the_same_on_cuda_and_cpu(origin: VoxelOrigin, method: VoxelMethod) -> None:
    """A lattice of 0.3 cells away from the origin: both devices put every point in the same voxel."""
    k = torch.arange(100, dtype=torch.float32)
    x = torch.cat([k, k + 0.5]) * 0.3
    pos = torch.stack([x + 0.9, x.flip(0) + 3.3, x.roll(7) - 1.5], dim=1)
    voxels, inverse = F.voxelize(pos, size=0.3, reduce="grid", origin=origin, method=method, return_inverse=True)
    voxels_cuda, inverse_cuda = F.voxelize(
        pos.cuda(),
        size=0.3,
        reduce="grid",
        origin=origin,
        method=method,
        return_inverse=True,
    )
    assert torch.equal(voxels_cuda.cpu(), voxels)
    assert torch.equal(inverse_cuda.cpu(), inverse)


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
def test_voxelize_origin_min_matches_grid_sampling() -> None:
    """With the grid starting at the minimum of the points, the voxel positions are those of PyG's `GridSampling`."""
    generator = torch.Generator().manual_seed(0)
    pos = torch.rand(2000, 3, generator=generator) * 10.0 + 0.1
    expected = GridSampling(0.25)(Data(pos=pos.clone())).pos
    assert torch.equal(F.voxelize(pos, size=0.25, origin="min"), expected)
    result = T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.25, origin="min")({"pos": pos})
    assert torch.equal(result["pos"], expected)


@pytest.mark.parametrize(
    "reduce",
    [
        pytest.param("mean", id="mean"),
        pytest.param("min", id="min"),
        pytest.param("max", id="max"),
        pytest.param("sum", id="sum"),
        pytest.param("first", id="first"),
        pytest.param("grid", id="grid"),
    ],
)
def test_voxelize_functional_matches_transform(reduce: VoxelPosReduce) -> None:
    generator = torch.Generator().manual_seed(0)
    pos = torch.rand(500, 3, generator=generator)
    voxels, inverse = F.voxelize(pos, size=0.2, reduce=reduce, return_inverse=True)
    result = T.Voxelize(pos_key="pos", pos_reduce=reduce, size=0.2, dst_inverse_key="inverse")({"pos": pos})
    assert torch.equal(voxels, result["pos"])
    assert torch.equal(inverse, result["inverse"])


def test_voxelize_functional_empty_input() -> None:
    voxels, inverse = F.voxelize(torch.empty(0, 3), size=0.1, return_inverse=True)
    assert voxels.shape == (0, 3)
    assert inverse.shape == (0,)
    assert F.voxelize(torch.empty(0, 3), size=0.1, reduce="grid").dtype == torch.long


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param({"size": 0.0}, "size", id="size"),
        pytest.param({"size": 0.1, "reduce": "median"}, "reduce", id="reduce"),
        pytest.param({"size": 0.1, "origin": "center"}, "origin", id="origin"),
        pytest.param({"size": 0.1, "method": "hash"}, "method", id="method"),
    ],
)
def test_voxelize_functional_invalid_arguments_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        F.voxelize(torch.rand(10, 3), **kwargs)


@pytest.fixture
def batch() -> Tensor:
    return torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4])


def test_divisible_pad() -> None:
    """Test that the divisible pad functions pads the batch correctly and returns the correct inverse indices."""
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    k = 3

    expected_padded_idxs = torch.tensor([0, 1, 2, 3, 4, 3, 5, 5, 5, 6, 7, 8, 9, 6, 7])
    expected_inverse_idxs = torch.tensor([0, 1, 2, 3, 4, 6, 9, 10, 11, 12])
    expected_padded_batch = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3])

    padded_idxs, padded_inverse, padded_batch = F.divisible_pad(batch, k, return_inverse=True)
    assert torch.equal(padded_idxs, expected_padded_idxs)
    assert torch.equal(padded_inverse, expected_inverse_idxs)
    assert torch.equal(padded_batch, expected_padded_batch)
    assert torch.equal(batch, padded_batch[padded_inverse])


def test_divisible_pad_grouped_non_ascending_batch() -> None:
    batch = torch.tensor([2, 2, 2, 0, 0, 0, 0, 0])
    indices, inverse, padded_batch = F.divisible_pad(batch, 4, return_inverse=True)

    assert torch.equal(padded_batch, torch.tensor([2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0]))
    assert torch.equal(batch[indices], padded_batch)
    assert torch.equal(indices[inverse], torch.arange(8))


def test_divisible_pad_no_inverse() -> None:
    """Test that the divisible pad functions pads the batch correctly without returning inverse indices."""
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    k = 3

    expected_padded_idxs = torch.tensor([0, 1, 2, 3, 4, 3, 5, 5, 5, 6, 7, 8, 9, 6, 7])
    expected_padded_batch = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3])

    padded_idxs, padded_batch = F.divisible_pad(batch, k, return_inverse=False)
    assert torch.equal(padded_idxs, expected_padded_idxs)
    assert torch.equal(padded_batch, expected_padded_batch)


def test_divisible_pad_with_mode_below() -> None:
    """Test that the divisible pad functions pads the batch correctly for batches with less than k points."""
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    k = 3

    expected_padded_idxs = torch.tensor([0, 1, 2, 3, 4, 3, 5, 5, 5, 6, 7, 8, 9])
    expected_inverse_idxs = torch.tensor([0, 1, 2, 3, 4, 6, 9, 10, 11, 12])
    expected_padded_batch = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3])

    padded_idxs, padded_inverse, padded_batch = F.divisible_pad(batch, k, mode="below", return_inverse=True)
    assert torch.equal(padded_idxs, expected_padded_idxs)
    assert torch.equal(padded_inverse, expected_inverse_idxs)
    assert torch.equal(padded_batch, expected_padded_batch)
    assert torch.equal(batch, padded_batch[padded_inverse])


def test_divisible_pad_with_mode_above() -> None:
    """Test that the divisible pad functions pads the batch correctly for batches with more than k points."""
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    k = 3

    expected_padded_idxs = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 7])
    expected_inverse_idxs = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    expected_padded_batch = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 3, 3])

    padded_idxs, padded_inverse, padded_batch = F.divisible_pad(batch, k, mode="above", return_inverse=True)
    assert torch.equal(padded_idxs, expected_padded_idxs)
    assert torch.equal(padded_inverse, expected_inverse_idxs)
    assert torch.equal(padded_batch, expected_padded_batch)


def test_divisible_pad_invalid_mode() -> None:
    """Test that divisible_pad raises ValueError for an unknown mode."""
    batch = torch.tensor([0, 0, 0])
    with pytest.raises(ValueError, match="Unknown mode"):
        F.divisible_pad(batch, k=2, mode="invalid")  # type: ignore[call-overload]


def test_divisible_pad_already_divisible() -> None:
    """Test that divisible_pad is a no-op when all batches are already divisible by k."""
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    k = 3

    padded_idxs, padded_batch = F.divisible_pad(batch, k)
    assert torch.equal(padded_idxs, torch.tensor([0, 1, 2, 3, 4, 5]))
    assert torch.equal(padded_batch, batch)


def test_divisible_pad_k_equals_1() -> None:
    """Test that divisible_pad with k=1 is always a no-op (everything is divisible by 1)."""
    batch = torch.tensor([0, 0, 1, 1, 1])
    padded_idxs, padded_batch = F.divisible_pad(batch, k=1)
    assert torch.equal(padded_idxs, torch.arange(len(batch)))
    assert torch.equal(padded_batch, batch)


def test_divisible_pad_invalid_pad_fill() -> None:
    """Test that divisible_pad raises ValueError for an unknown pad_fill."""
    batch = torch.tensor([0, 0, 0])
    with pytest.raises(ValueError, match="Unknown pad_fill"):
        F.divisible_pad(batch, k=2, pad_fill="invalid")  # type: ignore[call-overload]


def test_divisible_pad_replicate_basic() -> None:
    """Test replicate fill copies from the previous patch at the same offsets."""
    # 7 points in one batch, k=3: 3 full patches (9), needs 2 padding slots
    # Patches: [0,1,2] [3,4,5] [6, pad, pad]
    # Replicate: copy offsets 1,2 from previous patch [3,4,5] -> pad = [4, 5]
    batch = torch.tensor([0, 0, 0, 0, 0, 0, 0])
    k = 3
    padded_idxs, padded_batch = F.divisible_pad(batch, k, pad_fill="replicate")
    assert len(padded_idxs) == 9
    # Real portion is identity
    assert torch.equal(padded_idxs[:7], torch.arange(7))
    # Padding: previous patch is [3,4,5]; remainder=1, so offsets 1,2 -> indices 4,5
    assert torch.equal(padded_idxs[7:], torch.tensor([4, 5]))


def test_divisible_pad_replicate_falls_back_to_cycle_for_small_batch() -> None:
    """When batch_size <= k, replicate has no previous patch and falls back to cycle."""
    batch = torch.tensor([0, 0])
    k = 3
    padded_idxs_rep, padded_batch_rep = F.divisible_pad(batch, k, pad_fill="replicate")
    padded_idxs_cyc, padded_batch_cyc = F.divisible_pad(batch, k, pad_fill="cycle")
    assert torch.equal(padded_idxs_rep, padded_idxs_cyc)
    assert torch.equal(padded_batch_rep, padded_batch_cyc)


def test_divisible_pad_replicate_no_padding_needed() -> None:
    """When already divisible, replicate produces the same result as cycle (no padding)."""
    batch = torch.tensor([0, 0, 0, 0, 0, 0])
    k = 3
    padded_idxs, padded_batch = F.divisible_pad(batch, k, pad_fill="replicate")
    assert torch.equal(padded_idxs, torch.arange(6))
    assert torch.equal(padded_batch, batch)


def test_divisible_pad_replicate_multi_batch() -> None:
    """Test replicate fill with multiple batches."""
    # batch 0: 5 points (k=3 -> pad 1), batch 1: 4 points (k=3 -> pad 2)
    batch = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1])
    k = 3
    padded_idxs, padded_batch = F.divisible_pad(batch, k, pad_fill="replicate")
    # batch 0: 5 pts -> 6 padded. Patches: [0,1,2] [3,4,pad]
    # rem=2, prev patch=[0,1,2], copy offset 2 -> index 2
    assert padded_idxs[5] == 2
    # batch 1: 4 pts (orig indices 5,6,7,8) -> 6 padded. Patches: [5,6,7] [8,pad,pad]
    # rem=1, prev patch=[5,6,7], copy offsets 1,2 -> indices 6,7
    b1_start = 6  # new_start for batch 1 (6 padded for batch 0)
    assert padded_idxs[b1_start + 4] == 6
    assert padded_idxs[b1_start + 5] == 7


def test_divisible_pad_replicate_with_mode_above() -> None:
    """Test replicate fill with mode='above' (only pad batches >= k)."""
    # batch 0: 2 points (< k=3, skip), batch 1: 7 points (>= k=3, pad to 9)
    batch = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1])
    k = 3
    padded_idxs, padded_batch = F.divisible_pad(batch, k, mode="above", pad_fill="replicate")
    # batch 0: 2 points, not padded
    assert torch.equal(padded_idxs[:2], torch.tensor([0, 1]))
    # batch 1: 7 points (orig 2..8) -> 9 padded
    # Patches: [2,3,4] [5,6,7] [8, pad, pad]
    # rem=1, prev patch=[5,6,7], copy offsets 1,2 -> indices 6,7
    assert padded_idxs[9] == 6
    assert padded_idxs[10] == 7
    assert len(padded_idxs) == 11  # 2 + 9


def test_divisible_pad_replicate_inverse() -> None:
    """Test that inverse indices correctly recover original batch with replicate fill."""
    batch = torch.tensor([0, 0, 0, 0, 0, 0, 0])
    k = 3
    padded_idxs, inverse, padded_batch = F.divisible_pad(batch, k, pad_fill="replicate", return_inverse=True)
    assert torch.equal(batch, padded_batch[inverse])


def test_voxelize_keeps_float64_precision() -> None:
    generator = torch.Generator().manual_seed(0)
    offset = torch.tensor([650000.0, 6500000.0, 100.0], dtype=torch.float64)
    pos = offset + torch.rand(1000, 3, dtype=torch.float64, generator=generator) * 5
    voxels, inverse = F.voxelize(pos, size=0.5, reduce="mean", return_inverse=True)
    expected = torch.zeros_like(voxels).index_add_(0, inverse, pos) / torch.bincount(inverse).unsqueeze(1)
    assert voxels.dtype == torch.float64
    assert torch.allclose(voxels, expected, rtol=0.0, atol=1e-6)

    out = T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.5, keys="x")({"pos": pos, "x": pos.clone()})
    assert out["pos"].dtype == torch.float64 and out["x"].dtype == torch.float64
    assert torch.allclose(out["pos"], expected, rtol=0.0, atol=1e-6)


def test_voxelize_empty_grid_positions_are_long() -> None:
    data = {"pos": torch.empty(0, 3), "segment": torch.empty(0, dtype=torch.long)}
    out = T.Voxelize(pos_key="pos", pos_reduce="grid", size=0.5, keys="segment")(data)
    assert out["pos"].shape == (0, 3) and out["pos"].dtype == torch.long
    assert data["pos"].dtype == torch.float32


def test_voxelize_accepts_pos_key_in_keys() -> None:
    generator = torch.Generator().manual_seed(0)
    data = {"pos": torch.rand(100, 3, generator=generator) * 3, "x": torch.rand(100, 3, generator=generator)}
    expected = T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.5, keys="x")(data)
    out = T.Voxelize(pos_key="pos", pos_reduce="mean", size=0.5, keys=("pos", "x"))(data)
    assert torch.equal(out["pos"], expected["pos"])
    assert torch.equal(out["x"], expected["x"])


def test_divisible_pad_random_fill_draws_on_the_generator_device() -> None:
    generator = Mock(spec=torch.Generator)
    generator.device = torch.device("meta")
    batch = torch.tensor([0, 0, 0, 1, 1])

    with patch.object(torch, "rand", side_effect=lambda *size, **kwargs: torch.full(size, 0.5)) as rand:
        indices, padded_batch = F.divisible_pad(batch, 4, pad_fill="random", generator=generator)

    assert rand.call_args.kwargs["device"] == generator.device
    assert indices.tolist() == [0, 1, 2, 1, 3, 4, 4, 4]
    assert padded_batch.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_voxelize_random_first_draws_on_the_generator_device() -> None:
    transform = T.Voxelize(pos_key="pos", pos_reduce="first", size=1.0, random_first=True, seed=0)
    transform.R = Mock(spec=torch.Generator)
    transform.R.device = torch.device("meta")
    pos = torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [1.5, 0.1, 0.1]])

    with patch.object(torch, "rand", side_effect=lambda *size, **kwargs: torch.full(size, 0.5)) as rand:
        data = transform({"pos": pos})

    assert rand.call_args.kwargs["device"] == transform.R.device
    assert data["pos"].device == pos.device
