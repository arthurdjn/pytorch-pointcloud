from typing import Any
from unittest.mock import ANY, Mock, patch

import pytest
import torch
from torch import Tensor

from torch_pointcloud.ops.serialization import SerializationOrder, serialization_depth, serialize, serialize_pos
from torch_pointcloud.utils.imports import _OCNN_AVAILABLE


class TensorArg:
    def __init__(self, tensor: Tensor) -> None:
        self.tensor = tensor

    def __eq__(self, other: Any) -> bool:
        return torch.equal(self.tensor, other)


@pytest.fixture
def pos_grid() -> Tensor:
    return torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)


@pytest.fixture
def batch() -> Tensor:
    return torch.tensor([0, 1], dtype=torch.long)


@pytest.fixture
def depth() -> int:
    return 5


def test_z_order_encoding_interleaves_the_bits_of_the_coordinates(pos_grid: Tensor, depth: int) -> None:
    # Bit i of x, y and z lands at bits 3i + 2, 3i + 1 and 3i: (1, 2, 3) gives 0b11101 and (4, 5, 6) 0b111001010.
    assert serialize_pos(pos_grid, None, depth, order="z").tolist() == [29, 458]
    assert serialize_pos(pos_grid, None, depth, order="z-trans").tolist() == [43, 460]


def test_z_order_encoding_at_the_largest_depth() -> None:
    top = 1 << 20
    pos_grid = torch.tensor([[top, 0, 0], [0, top, 0], [0, 0, top], [2 * top - 1, 2 * top - 1, 2 * top - 1]])
    assert serialize_pos(pos_grid, None, depth=21, order="z").tolist() == [1 << 62, 1 << 61, 1 << 60, (1 << 63) - 1]


@pytest.mark.skipif(not _OCNN_AVAILABLE, reason="OCNN is not installed")
@pytest.mark.parametrize("depth", [1, 5, 8, 9, 16])
def test_z_order_encoding_matches_ocnn(depth: int) -> None:
    from ocnn.octree import xyz2key

    pos_grid = torch.randint(0, 1 << depth, (1000, 3), generator=torch.Generator().manual_seed(depth))
    expected = xyz2key(pos_grid[:, 0], pos_grid[:, 1], pos_grid[:, 2], b=None, depth=depth)
    assert torch.equal(serialize_pos(pos_grid, None, depth, order="z"), expected)


@patch("torch_pointcloud.ops.serialization.hilbert_encode")
def test_hilbert_encoding(mock_hilbert: Mock, pos_grid: Tensor, batch: Tensor, depth: int) -> None:
    serialize_pos(pos_grid, batch, depth, order="hilbert")
    mock_hilbert.assert_called_once_with(ANY, num_dims=3, num_bits=depth)

    args = mock_hilbert.call_args[0]
    assert len(args) == 1
    assert torch.equal(args[0], pos_grid)


@patch("torch_pointcloud.ops.serialization.hilbert_encode")
def test_hilbert_trans_encoding(mock_hilbert: Mock, pos_grid: Tensor, batch: Tensor, depth: int) -> None:
    serialize_pos(pos_grid, batch, depth, order="hilbert-trans")
    mock_hilbert.assert_called_once_with(ANY, num_dims=3, num_bits=depth)

    args = mock_hilbert.call_args[0]
    assert len(args) == 1
    assert torch.equal(args[0], pos_grid[:, [1, 0, 2]])


def test_invalid_order(pos_grid: Tensor, batch: Tensor, depth: int) -> None:
    with pytest.raises(ValueError, match="Unsupported serialization order"):
        serialize_pos(pos_grid, batch, depth, order="invalid")  # type: ignore[arg-type]


def test_batch_shift_overflow_raises(pos_grid: Tensor, batch: Tensor) -> None:
    # depth 21 uses all 63 code bits for coordinates, leaving no room for a nonzero batch index.
    with pytest.raises(ValueError, match="63-bit code capacity"):
        serialize_pos(pos_grid, batch, depth=21, order="hilbert")


def test_batch_shift_max_valid_depth(pos_grid: Tensor, batch: Tensor) -> None:
    code = serialize_pos(pos_grid, batch, depth=20, order="hilbert")
    assert bool((code >= 0).all())
    assert int(code[1].item()) >> 60 == 1


def test_batch_shift_zero_batch_supports_full_depth(pos_grid: Tensor) -> None:
    batch = torch.zeros(2, dtype=torch.long)
    code = serialize_pos(pos_grid, batch, depth=21, order="hilbert")
    assert bool((code >= 0).all())


@pytest.mark.parametrize("order", ["z", "z-trans", "hilbert", "hilbert-trans"])
def test_depth_above_the_code_capacity_raises(order: SerializationOrder) -> None:
    with pytest.raises(ValueError, match="63-bit code capacity"):
        serialize_pos(torch.tensor([[1, 2, 3]]), None, depth=22, order=order)


def test_serialize_single_voxel_scene() -> None:
    grid = torch.zeros(6, 3, dtype=torch.long)
    batch = torch.zeros(6, dtype=torch.long)
    code, order, inverse = serialize(grid, batch, orders=["hilbert"])
    assert code.shape == (1, 6)
    assert torch.equal(order.gather(1, inverse), torch.arange(6).unsqueeze(0))


def test_serialize_negative_grid_raises() -> None:
    """Negative grid coordinates would silently wrap to valid codes; serialize rejects them."""
    grid = torch.tensor([[-1, 0, 0], [1, 2, 3]], dtype=torch.long)
    batch = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="non-negative"):
        serialize(grid, batch, orders=["hilbert"])


def test_serialize_single_point() -> None:
    code, order, inverse = serialize(torch.tensor([[1, 2, 3]]), torch.zeros(1, dtype=torch.long), orders=["hilbert"])
    assert code.shape == order.shape == inverse.shape == (1, 1)
    assert torch.equal(serialize_pos(torch.tensor([[1, 2, 3]]), None, depth=3, order="hilbert"), code[0])


@pytest.mark.parametrize(
    ("max_coordinate", "depth"),
    [
        pytest.param(0, 1, id="single-voxel"),
        pytest.param(6, 3, id="below-power-of-two"),
        pytest.param(7, 4, id="power-of-two-minus-one"),
        pytest.param(8, 4, id="power-of-two"),
    ],
)
def test_serialize_depth_is_bit_length_of_max_plus_one(max_coordinate: int, depth: int) -> None:
    grid = torch.tensor([[0, 0, 0], [max_coordinate, 0, max_coordinate]])
    batch = torch.zeros(2, dtype=torch.long)
    code, _, _ = serialize(grid, batch, orders=["hilbert"])
    assert torch.equal(code[0], serialize_pos(grid, batch, depth=depth, order="hilbert"))
    assert serialization_depth(grid) == depth


def test_serialize_uses_the_given_depth() -> None:
    grid = torch.tensor([[0, 0, 0], [5, 1, 2]])
    batch = torch.tensor([0, 1])
    code, _, _ = serialize(grid, batch, orders=["hilbert"], depth=6)
    assert torch.equal(code[0], serialize_pos(grid, batch, depth=6, order="hilbert"))


@pytest.mark.parametrize("coordinate", [-1, 4])
def test_serialize_coordinate_outside_the_given_depth_raises(coordinate: int) -> None:
    """A coordinate outside [0, 2**depth) would silently wrap to a valid code; serialize rejects it."""
    grid = torch.tensor([[0, 0, 0], [coordinate, 0, 0]])
    with pytest.raises(ValueError, match="non-negative and below 2\\*\\*2"):
        serialize(grid, torch.zeros(2, dtype=torch.long), orders=["hilbert"], depth=2)


def test_serialize_accepts_the_largest_coordinate_of_the_given_depth() -> None:
    grid = torch.tensor([[0, 0, 0], [3, 3, 3]])
    batch = torch.zeros(2, dtype=torch.long)
    code, _, _ = serialize(grid, batch, orders=["hilbert"], depth=2)
    assert torch.equal(code[0], serialize_pos(grid, batch, depth=2, order="hilbert"))


def test_serialize_empty_cloud() -> None:
    grid = torch.zeros(0, 3, dtype=torch.long)
    batch = torch.zeros(0, dtype=torch.long)
    code, order, inverse = serialize(grid, batch, orders=["hilbert", "hilbert-trans"])
    assert code.shape == order.shape == inverse.shape == (2, 0)


def test_serialize_keeps_the_scenes_of_an_int32_batch_apart() -> None:
    grid = torch.randint(0, 2000, (64, 3), generator=torch.Generator().manual_seed(0))
    batch = torch.arange(8).repeat_interleave(8)
    code, order, _ = serialize(grid, batch.int(), orders=["hilbert"])
    assert torch.equal(code, serialize(grid, batch, orders=["hilbert"])[0])
    assert torch.equal(batch[order[0]], batch)
