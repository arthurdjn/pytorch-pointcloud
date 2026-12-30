import io
import os
import pickle
from pathlib import Path
from typing import Any, Callable, Tuple

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from torch_pointcloud.utils.io import (
    ArrayUnpickler,
    load_json,
    load_obj,
    load_off,
    load_pcd,
    load_pickle,
    load_ply,
    load_safetensors,
    save_ply,
    save_safetensors,
)

OFF_CONTENT = """OFF
# a full-line comment
4 2 0
0.0 0.0 0.0  # an inline comment
1.0 0.0 0.0
1.0 1.0 0.0
0.0 1.0 0.0
3 0 1 2
4 0 1 2 3
"""

OBJ_CONTENT = """# a comment
v 0.0 0.0 0.0 0.5 0.5 0.5
v 1.0 0.0 0.0 0.5 0.5 0.5
v 1.0 1.0 0.0 0.5 0.5 0.5
v 0.0 1.0 0.0 0.5 0.5 0.5
vn 0.0 0.0 1.0
f 1 2 3
f 1/1/1 2/2/1 3/3/1 4/4/1
f -4//1 -2//1 -1//1
"""


def test_load_json(tmp_path: Path) -> None:
    file_path = tmp_path / "meta.json"
    file_path.write_text('{"a": 1, "b": [1, 2]}')
    assert load_json(file_path) == {"a": 1, "b": [1, 2]}


def test_load_off_parses_vertices_and_triangulates_quads(tmp_path: Path) -> None:
    file_path = tmp_path / "mesh.off"
    file_path.write_text(OFF_CONTENT)
    nodes, faces = load_off(file_path)
    expected_nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    expected_faces = np.array([[0, 1, 2], [0, 1, 2], [0, 2, 3]])  # the quad splits into two triangles
    np.testing.assert_array_equal(nodes, expected_nodes)
    np.testing.assert_array_equal(faces, expected_faces)


def test_load_off_single_line_header(tmp_path: Path) -> None:
    file_path = tmp_path / "mesh.off"
    file_path.write_text("OFF4 2 0\n" + OFF_CONTENT.split("\n", 3)[3])
    nodes, faces = load_off(file_path)
    assert nodes.shape == (4, 3)
    assert faces.shape == (3, 3)


def test_load_off_empty_file_raises(tmp_path: Path) -> None:
    file_path = tmp_path / "empty.off"
    file_path.write_text("OFF\n")
    with pytest.raises(ValueError, match="empty"):
        load_off(file_path)


def test_load_obj_parses_vertices_and_triangulates_quads(tmp_path: Path) -> None:
    file_path = tmp_path / "mesh.obj"
    file_path.write_text(OBJ_CONTENT)
    nodes, faces = load_obj(file_path)
    expected_nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    # the quad splits into two triangles, and negative indices count back from the last vertex
    expected_faces = np.array([[0, 1, 2], [0, 1, 2], [0, 2, 3], [0, 2, 3]])
    np.testing.assert_array_equal(nodes, expected_nodes)
    np.testing.assert_array_equal(faces, expected_faces)


def test_load_obj_tab_separated_records(tmp_path: Path) -> None:
    file_path = tmp_path / "mesh.obj"
    file_path.write_text(OBJ_CONTENT)
    tab_path = tmp_path / "tabs.obj"
    tab_path.write_text(OBJ_CONTENT.replace(" ", "\t"))
    nodes, faces = load_obj(file_path)
    tab_nodes, tab_faces = load_obj(tab_path)
    np.testing.assert_array_equal(tab_nodes, nodes)
    np.testing.assert_array_equal(tab_faces, faces)


def test_load_obj_without_faces(tmp_path: Path) -> None:
    file_path = tmp_path / "points.obj"
    file_path.write_text("v 0.0 1.0 2.0\nv 3.0 4.0 5.0\n")
    nodes, faces = load_obj(file_path)
    assert nodes.shape == (2, 3)
    assert faces.shape == (0, 3)


def test_load_obj_without_vertices_raises(tmp_path: Path) -> None:
    file_path = tmp_path / "empty.obj"
    file_path.write_text("# nothing\n")
    with pytest.raises(ValueError, match="no vertex"):
        load_obj(file_path)


def test_safetensors_roundtrip(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.safetensors"
    pos = torch.randn(4, 3)
    data = {"pos": pos, "count": 7, "ratio": 0.5, "flag": True, "name": "scene0"}
    save_safetensors(file_path, data)

    loaded = load_safetensors(file_path)
    assert set(loaded.keys()) == set(data.keys())
    assert loaded["name"] == "scene0"
    torch.testing.assert_close(loaded["pos"], pos)
    torch.testing.assert_close(loaded["count"], torch.tensor(7))
    torch.testing.assert_close(loaded["ratio"], torch.tensor(0.5))
    flag = loaded["flag"]
    assert isinstance(flag, torch.Tensor)
    assert torch.equal(flag, torch.tensor(True))


def test_load_safetensors_reads_a_file_without_metadata(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.safetensors"
    pos = torch.randn(4, 3)
    save_file({"pos": pos}, file_path)

    loaded = load_safetensors(file_path)
    assert set(loaded.keys()) == {"pos"}
    torch.testing.assert_close(loaded["pos"], pos)


def test_save_safetensors_accepts_non_contiguous_tensors(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.safetensors"
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert not x.is_contiguous()
    save_safetensors(file_path, {"x": x})
    loaded = load_safetensors(file_path)
    torch.testing.assert_close(loaded["x"], x)


def test_ply_roundtrip_binary(tmp_path: Path) -> None:
    file_path = tmp_path / "mesh.ply"
    vertex = np.array([(0.0, 1.5, 7), (2.0, -1.0, 255)], dtype=[("x", "f4"), ("y", "f8"), ("label", "u1")])
    face = np.array([([0, 1, 2],), ([2, 1, 0],)], dtype=[("vertex_indices", "i4", (3,))])
    save_ply(file_path, {"vertex": vertex, "face": face})

    assert file_path.read_bytes().startswith(b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n")
    loaded = load_ply(file_path)
    assert list(loaded) == ["vertex", "face"]
    assert loaded["vertex"].dtype == vertex.dtype
    np.testing.assert_array_equal(loaded["vertex"], vertex)
    assert loaded["face"]["vertex_indices"].shape == (2, 3)
    np.testing.assert_array_equal(loaded["face"]["vertex_indices"], face["vertex_indices"])


def test_ply_roundtrip_ascii(tmp_path: Path) -> None:
    file_path = tmp_path / "mesh.ply"
    vertex = np.array([(0.25, -3, 7), (1e-3, 4, 0)], dtype=[("x", "f4"), ("y", "i2"), ("label", "u1")])
    face = np.array([([0, 1, 2],)], dtype=[("vertex_indices", "i4", (3,))])
    save_ply(file_path, {"vertex": vertex, "face": face}, text=True)

    text = file_path.read_text()
    assert text.startswith("ply\nformat ascii 1.0\n")
    assert text.endswith("end_header\n0.25 -3 7\n0.001 4 0\n3 0 1 2\n")
    loaded = load_ply(file_path)
    np.testing.assert_array_equal(loaded["vertex"], vertex)
    np.testing.assert_array_equal(loaded["face"]["vertex_indices"], face["vertex_indices"])


def test_load_ply_big_endian(tmp_path: Path) -> None:
    file_path = tmp_path / "cloud.ply"
    header = b"ply\nformat binary_big_endian 1.0\ncomment made by hand\nelement vertex 2\nproperty float x\nproperty int label\nend_header\n"
    body = np.array([(1.5, -2), (0.0, 7)], dtype=[("x", ">f4"), ("label", ">i4")]).tobytes()
    file_path.write_bytes(header + body)

    loaded = load_ply(file_path)["vertex"]
    assert loaded.dtype.isnative
    np.testing.assert_array_equal(loaded["x"], np.array([1.5, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(loaded["label"], np.array([-2, 7]))


def test_load_ply_varying_list_lengths(tmp_path: Path) -> None:
    file_path = tmp_path / "polygons.ply"
    file_path.write_text(
        "ply\nformat ascii 1.0\nelement face 2\nproperty list uchar int vertex_indices\nend_header\n3 0 1 2\n4 0 1 2 3\n"
    )
    face = load_ply(file_path)["face"]
    assert face.dtype["vertex_indices"].kind == "O"
    np.testing.assert_array_equal(face["vertex_indices"][0], [0, 1, 2])
    np.testing.assert_array_equal(face["vertex_indices"][1], [0, 1, 2, 3])


def test_load_ply_truncated_raises(tmp_path: Path) -> None:
    file_path = tmp_path / "cloud.ply"
    header = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nend_header\n"
    file_path.write_bytes(header + np.array([1.0], dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="Truncated"):
        load_ply(file_path)


def test_save_ply_rejects_unsupported_dtype(tmp_path: Path) -> None:
    vertex = np.array([(1,)], dtype=[("label", "i8")])
    with pytest.raises(ValueError, match="no type"):
        save_ply(tmp_path / "cloud.ply", {"vertex": vertex})


def test_load_ply_skips_blank_lines_in_ascii(tmp_path: Path) -> None:
    file_path = tmp_path / "cloud.ply"
    file_path.write_bytes(
        b"ply\r\nformat ascii 1.0\r\nelement vertex 2\r\nproperty float x\r\nend_header\r\n1.0\r\n\r\n2.0\r\n"
    )
    np.testing.assert_array_equal(load_ply(file_path)["vertex"]["x"], np.array([1.0, 2.0], dtype=np.float32))


def test_ply_list_next_to_a_property_named_like_its_count(tmp_path: Path) -> None:
    face = np.array([(9, [0, 1, 2]), (8, [2, 1, 0])], dtype=[("v count", "i4"), ("v", "i4", (3,))])
    face.dtype.names = ("v_count", "v")
    file_path = tmp_path / "mesh.ply"
    save_ply(file_path, {"face": face})
    loaded = load_ply(file_path)["face"]
    np.testing.assert_array_equal(loaded["v_count"], [9, 8])
    np.testing.assert_array_equal(loaded["v"], face["v"])


def test_load_ply_without_format_line_raises(tmp_path: Path) -> None:
    file_path = tmp_path / "cloud.ply"
    file_path.write_bytes(b"ply\nelement vertex 1\nproperty float x\nend_header\n1.0\n")
    with pytest.raises(ValueError, match="format"):
        load_ply(file_path)


def test_save_ply_rejects_whitespace_in_names(tmp_path: Path) -> None:
    vertex = np.array([(1.5,)], dtype=[("my field", "f4")])
    with pytest.raises(ValueError, match="whitespace"):
        save_ply(tmp_path / "cloud.ply", {"vertex": vertex})


class CallsGetcwd:
    def __reduce__(self) -> Tuple[Any, ...]:
        return (os.getcwd, ())


class PersistentPickler(pickle.Pickler):
    def persistent_id(self, obj: Any) -> Any:
        return "external" if isinstance(obj, str) else None


@pytest.mark.parametrize("protocol", range(2, pickle.HIGHEST_PROTOCOL + 1))
def test_load_pickle_reads_arrays_scalars_and_containers(tmp_path: Path, protocol: int) -> None:
    points = np.arange(6, dtype=np.float32).reshape(2, 3)
    path = tmp_path / "data.pkl"
    content = {"points": points, "frame": np.int64(3), "names": ["a", "b"]}
    path.write_bytes(pickle.dumps(content, protocol=protocol))
    loaded = load_pickle(path)
    assert np.array_equal(loaded["points"], points) and loaded["points"].dtype == np.float32
    assert loaded["frame"] == 3 and loaded["names"] == ["a", "b"]


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(CallsGetcwd(), id="global"),
        pytest.param({"nested": [CallsGetcwd()]}, id="nested-global"),
        pytest.param(np.array([CallsGetcwd()], dtype=object), id="object-array"),
    ],
)
@pytest.mark.parametrize("protocol", range(2, pickle.HIGHEST_PROTOCOL + 1))
def test_array_unpickler_refuses_other_globals(payload: Any, protocol: int) -> None:
    with pytest.raises(pickle.UnpicklingError, match="Refusing to unpickle the global"):
        ArrayUnpickler(io.BytesIO(pickle.dumps(payload, protocol=protocol))).load()


def test_array_unpickler_refuses_persistent_ids() -> None:
    buffer = io.BytesIO()
    PersistentPickler(buffer).dump(["external"])
    with pytest.raises(pickle.UnpicklingError, match="persistent ids"):
        ArrayUnpickler(io.BytesIO(buffer.getvalue())).load()


def _pcd_header(fields: str, size: str, kind: str, count: str, points: int, data: str) -> bytes:
    lines = [
        "# .PCD v0.7 - Point Cloud Data file format",
        "VERSION 0.7",
        f"FIELDS {fields}",
        f"SIZE {size}",
        f"TYPE {kind}",
        f"COUNT {count}",
        f"WIDTH {points}",
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        f"POINTS {points}",
        f"DATA {data}",
    ]
    return ("\n".join(lines) + "\n").encode("ascii")


def test_load_pcd_binary_with_packed_rgb(tmp_path: Path) -> None:
    xyz = np.random.default_rng(0).standard_normal((5, 3)).astype(np.float32)
    rgb = np.array([0x0000FF, 0x00FF00, 0xFF0000, 0x102030, 0], dtype=np.uint32)
    body = np.concatenate([xyz, rgb.view(np.float32)[:, None]], axis=1).astype("<f4").tobytes()
    path = tmp_path / "cloud.pcd"
    path.write_bytes(_pcd_header("x y z rgb", "4 4 4 4", "F F F F", "1 1 1 1", 5, "binary") + body)
    points = load_pcd(path)
    assert points.dtype.names == ("x", "y", "z", "rgb")
    assert np.array_equal(np.stack([points["x"], points["y"], points["z"]], axis=1), xyz)
    packed = points["rgb"].view(np.uint32)
    assert np.array_equal(packed, rgb)
    assert np.array_equal((packed >> 16) & 255, [0, 0, 255, 16, 0])


def test_load_pcd_ascii_with_mixed_types_and_counts(tmp_path: Path) -> None:
    header = _pcd_header("x y z label feature", "4 4 4 4 8", "F F F U F", "1 1 1 1 2", 2, "ascii")
    path = tmp_path / "cloud.pcd"
    path.write_bytes(header + b"0.5 1.0 -2.0 7 0.25 0.75\n1.5 2.0 3.0 1 -1.0 2.0\n")
    points = load_pcd(path)
    assert points["label"].dtype == np.uint32 and points["feature"].dtype == np.float64
    assert np.array_equal(points["label"], [7, 1])
    assert np.array_equal(points["feature"], [[0.25, 0.75], [-1.0, 2.0]])
    assert np.allclose(points["z"], [-2.0, 3.0])


def test_load_pcd_ascii_keeps_64_bit_integers(tmp_path: Path) -> None:
    path = tmp_path / "cloud.pcd"
    path.write_bytes(_pcd_header("x id", "4 8", "F U", "1 1", 2, "ascii") + b"0.5 9007199254740993\nnan 7\n")
    points = load_pcd(path)
    assert points["id"].tolist() == [9007199254740993, 7]
    assert np.isnan(points["x"][1])


@pytest.mark.filterwarnings("error")
def test_load_pcd_ascii_checks_the_declared_number_of_points(tmp_path: Path) -> None:
    path = tmp_path / "cloud.pcd"
    path.write_bytes(_pcd_header("x y", "4 4", "F F", "1 1", 0, "ascii"))
    assert load_pcd(path).shape == (0,)
    path.write_bytes(_pcd_header("x y", "4 4", "F F", "1 1", 3, "ascii") + b"0 1\n2 3\n")
    with pytest.raises(ValueError, match="declares 3 points, the file holds 2"):
        load_pcd(path)


def test_load_pcd_skips_the_padding_fields_of_a_binary_layout(tmp_path: Path) -> None:
    """PCL names every padding run of a point layout `_`; the fields between them keep their offsets."""
    layout = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("a", "u1", (4,)), ("intensity", "<f4"), ("b", "u1", (12,))]
    )
    rows = np.zeros(3, dtype=layout)
    rows["x"], rows["z"], rows["intensity"] = [1.0, 2.0, 3.0], [-1.0, -2.0, -3.0], [0.5, 0.25, 0.125]
    rows["a"], rows["b"] = 255, 7
    path = tmp_path / "cloud.pcd"
    path.write_bytes(
        _pcd_header("x y z _ intensity _", "4 4 4 1 4 1", "F F F U F U", "1 1 1 4 1 12", 3, "binary") + rows.tobytes()
    )
    points = load_pcd(path)
    assert points.dtype.names == ("x", "y", "z", "intensity")
    assert points.dtype.itemsize == 16
    assert np.array_equal(points["x"], rows["x"]) and np.array_equal(points["z"], rows["z"])
    assert np.array_equal(points["intensity"], rows["intensity"])


def test_load_pcd_binary_compressed_raises(tmp_path: Path) -> None:
    path = tmp_path / "cloud.pcd"
    path.write_bytes(_pcd_header("x y z", "4 4 4", "F F F", "1 1 1", 1, "binary_compressed") + b"\x00" * 12)
    with pytest.raises(ValueError, match="Unsupported PCD encoding"):
        load_pcd(path)


def test_load_pcd_truncated_raises(tmp_path: Path) -> None:
    path = tmp_path / "cloud.pcd"
    path.write_bytes(_pcd_header("x y z", "4 4 4", "F F F", "1 1 1", 4, "binary") + b"\x00" * 12)
    with pytest.raises(ValueError, match="Truncated PCD file"):
        load_pcd(path)
    path.write_bytes(b"VERSION 0.7\nFIELDS x\n")
    with pytest.raises(ValueError, match="no 'DATA' line"):
        load_pcd(path)


@pytest.mark.parametrize("field", ["rgb", "rgba"])
@pytest.mark.parametrize(
    "kind,token",
    [
        pytest.param("F", lambda bits: str(int(bits)), id="float-as-integer"),
        pytest.param("F", lambda bits: repr(float(bits.view(np.float32))), id="float-as-exponent"),
        pytest.param("F", lambda bits: f"{bits.view(np.float32):.60f}", id="float-as-decimal"),
        pytest.param("U", lambda bits: str(int(bits)), id="unsigned"),
    ],
)
def test_load_pcd_ascii_with_packed_rgb(
    tmp_path: Path, field: str, kind: str, token: Callable[[np.uint32], str]
) -> None:
    """Every spelling of a packed color gives its bits; an opaque one is a large negative float."""
    rgb = np.array([0xFF0000, 0x00FF00, 0x0000FF, 0x102030, 0xFF102030, 0], dtype=np.uint32)
    rows = "".join(f"0.0 0.5 -1.0 {token(bits)}\n" for bits in rgb)
    path = tmp_path / "cloud.pcd"
    header = _pcd_header(f"x y z {field}", "4 4 4 4", f"F F F {kind}", "1 1 1 1", len(rgb), "ascii")
    path.write_bytes(header + rows.encode())
    points = load_pcd(path)
    assert points[field].dtype == (np.float32 if kind == "F" else np.uint32)
    assert np.array_equal(points[field].view(np.uint32), rgb)
