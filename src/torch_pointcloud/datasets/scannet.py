"""The ScanNet dataset as described in the paper
:arxiv: [ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes](https://arxiv.org/abs/1702.04405).

{{ paper("1702.04405") }}
"""

import math
import re
import shutil
import warnings
from collections import defaultdict
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict, Union
from urllib.parse import urljoin
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from numpy.lib.recfunctions import structured_to_unstructured
from torch import Tensor
from tqdm import tqdm
from typing_extensions import NotRequired, override

import torch_pointcloud.transforms as T
from torch_pointcloud.ops.geometry import transform_points, vertex_normals
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.io import load_json, load_ply
from torch_pointcloud.utils.misc import parallel_map
from torch_pointcloud.utils.types import PathLike

from .pointcloud import PointCloudDataset
from .utils import atomic_path, check_terms_accepted, download_url, remove_stale_temporaries

SCANNET_UNK_CLS = "<unk>"
SCANNET_UNK_IDX = 0

_SCAN_ID_PATTERN = re.compile(r"^scene\d{4}_\d{2}$")

SCANNET20_LABELS = [SCANNET_UNK_IDX, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]

# Benchmark class names for `SCANNET20_LABELS[1:]`, i.e. `SCANNET20_CLASSES[i]` names segmentation label i.
SCANNET20_CLASSES = [
    "wall",
    "floor",
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "desk",
    "curtain",
    "refrigerator",
    "showercurtain",
    "toilet",
    "sink",
    "bathtub",
    "otherfurniture",
]

# 18-class ScanNet detection taxonomy (the standard detection benchmark set): the SCANNET20 NYU40
# ids minus the two "stuff" classes wall (1) and floor (2). Feed `SCANNET_DETECTION_LABELS` to `Relabel`
# (with `default=-1`) so the segmentation labels map to 0..17 and everything else to -1, then `InstanceToBox`
# (with `ignore_index=-1`) derives one box per remaining instance.
SCANNET_DETECTION_LABELS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]
SCANNET_DETECTION_CLASSES = [
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "desk",
    "curtain",
    "refrigerator",
    "showercurtain",
    "toilet",
    "sink",
    "bathtub",
    "garbagebin",
]

SCANNET_DETECTION_MEAN_SIZES = [
    [0.769667, 0.811602, 0.925737],
    [1.876858, 1.842560, 1.193157],
    [0.613280, 0.614861, 0.718270],
    [1.395501, 1.512155, 0.834436],
    [0.979496, 1.067515, 0.632969],
    [0.531663, 0.595558, 1.750015],
    [0.962471, 0.724623, 1.148187],
    [0.832219, 1.049094, 1.687566],
    [0.211322, 0.420616, 0.537285],
    [1.444007, 1.897083, 0.269857],
    [1.029426, 1.404080, 0.875543],
    [1.376641, 0.655218, 1.681313],
    [0.665082, 0.711119, 1.298853],
    [0.419992, 0.379069, 1.751397],
    [0.593596, 0.591249, 0.739190],
    [0.508676, 0.506561, 0.301362],
    [1.151153, 1.054630, 0.497068],
    [0.475353, 0.492495, 0.580212],
]

SCANNET200_LABELS = [
    SCANNET_UNK_IDX,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    21,
    22,
    23,
    24,
    26,
    27,
    28,
    29,
    31,
    32,
    33,
    34,
    35,
    36,
    38,
    39,
    40,
    41,
    42,
    44,
    45,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    54,
    55,
    56,
    57,
    58,
    59,
    62,
    63,
    64,
    65,
    66,
    67,
    68,
    69,
    70,
    71,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    82,
    84,
    86,
    87,
    88,
    89,
    90,
    93,
    95,
    96,
    97,
    98,
    99,
    100,
    101,
    102,
    103,
    104,
    105,
    106,
    107,
    110,
    112,
    115,
    116,
    118,
    120,
    121,
    122,
    125,
    128,
    130,
    131,
    132,
    134,
    136,
    138,
    139,
    140,
    141,
    145,
    148,
    154,
    155,
    156,
    157,
    159,
    161,
    163,
    165,
    166,
    168,
    169,
    170,
    177,
    180,
    185,
    188,
    191,
    193,
    195,
    202,
    208,
    213,
    214,
    221,
    229,
    230,
    232,
    233,
    242,
    250,
    261,
    264,
    276,
    283,
    286,
    300,
    304,
    312,
    323,
    325,
    331,
    342,
    356,
    370,
    392,
    395,
    399,
    408,
    417,
    488,
    540,
    562,
    570,
    572,
    581,
    609,
    748,
    776,
    1156,
    1163,
    1164,
    1165,
    1166,
    1167,
    1168,
    1169,
    1170,
    1171,
    1172,
    1173,
    1174,
    1175,
    1176,
    1178,
    1179,
    1180,
    1181,
    1182,
    1183,
    1184,
    1185,
    1186,
    1187,
    1188,
    1189,
    1190,
    1191,
]

# Benchmark class names for `SCANNET200_LABELS[1:]`, i.e. `SCANNET200_CLASSES[i]` names segmentation label i.
SCANNET200_CLASSES = [
    "wall",
    "chair",
    "floor",
    "table",
    "door",
    "couch",
    "cabinet",
    "shelf",
    "desk",
    "office chair",
    "bed",
    "pillow",
    "sink",
    "picture",
    "window",
    "toilet",
    "bookshelf",
    "monitor",
    "curtain",
    "book",
    "armchair",
    "coffee table",
    "box",
    "refrigerator",
    "lamp",
    "kitchen cabinet",
    "towel",
    "clothes",
    "tv",
    "nightstand",
    "counter",
    "dresser",
    "stool",
    "cushion",
    "plant",
    "ceiling",
    "bathtub",
    "end table",
    "dining table",
    "keyboard",
    "bag",
    "backpack",
    "toilet paper",
    "printer",
    "tv stand",
    "whiteboard",
    "blanket",
    "shower curtain",
    "trash can",
    "closet",
    "stairs",
    "microwave",
    "stove",
    "shoe",
    "computer tower",
    "bottle",
    "bin",
    "ottoman",
    "bench",
    "board",
    "washing machine",
    "mirror",
    "copier",
    "basket",
    "sofa chair",
    "file cabinet",
    "fan",
    "laptop",
    "shower",
    "paper",
    "person",
    "paper towel dispenser",
    "oven",
    "blinds",
    "rack",
    "plate",
    "blackboard",
    "piano",
    "suitcase",
    "rail",
    "radiator",
    "recycling bin",
    "container",
    "wardrobe",
    "soap dispenser",
    "telephone",
    "bucket",
    "clock",
    "stand",
    "light",
    "laundry basket",
    "pipe",
    "clothes dryer",
    "guitar",
    "toilet paper holder",
    "seat",
    "speaker",
    "column",
    "bicycle",
    "ladder",
    "bathroom stall",
    "shower wall",
    "cup",
    "jacket",
    "storage bin",
    "coffee maker",
    "dishwasher",
    "paper towel roll",
    "machine",
    "mat",
    "windowsill",
    "bar",
    "toaster",
    "bulletin board",
    "ironing board",
    "fireplace",
    "soap dish",
    "kitchen counter",
    "doorframe",
    "toilet paper dispenser",
    "mini fridge",
    "fire extinguisher",
    "ball",
    "hat",
    "shower curtain rod",
    "water cooler",
    "paper cutter",
    "tray",
    "shower door",
    "pillar",
    "ledge",
    "toaster oven",
    "mouse",
    "toilet seat cover dispenser",
    "furniture",
    "cart",
    "storage container",
    "scale",
    "tissue box",
    "light switch",
    "crate",
    "power outlet",
    "decoration",
    "sign",
    "projector",
    "closet door",
    "vacuum cleaner",
    "candle",
    "plunger",
    "stuffed animal",
    "headphones",
    "dish rack",
    "broom",
    "guitar case",
    "range hood",
    "dustpan",
    "hair dryer",
    "water bottle",
    "handicap bar",
    "purse",
    "vent",
    "shower floor",
    "water pitcher",
    "mailbox",
    "bowl",
    "paper bag",
    "alarm clock",
    "music stand",
    "projector screen",
    "divider",
    "laundry detergent",
    "bathroom counter",
    "stick",
    "bathroom vanity",
    "closet wall",
    "laundry hamper",
    "bathroom stall door",
    "ceiling light",
    "trash bin",
    "dumbbell",
    "stair rail",
    "tube",
    "bathroom cabinet",
    "cd case",
    "closet rod",
    "coffee kettle",
    "structure",
    "shower head",
    "keyboard piano",
    "case of water bottles",
    "coat rack",
    "storage organizer",
    "folded chair",
    "fire alarm",
    "power strip",
    "calendar",
    "poster",
    "potted plant",
    "luggage",
    "mattress",
]


class ScanNetData(TypedDict):
    """Per-point arrays of one ScanNet scene, as returned by `load_scannet_scene`."""

    pos: Tensor
    color: Tensor
    normal: Tensor
    instance: NotRequired[Tensor]
    segment: NotRequired[Tensor]
    scene: NotRequired[str]


def load_scannet_scene_mesh(file_path: PathLike) -> Tuple[Tensor, Tensor]:
    """Load a ScanNet PLY file and return the vertices and face.

    Args:
        file_path: The path to the PLY file.

    Returns:
        The vertices and face.

    Examples:
        ```pycon
        >>> vertices, face = load_scannet_scene_mesh(
        ...     "data/ScanNet/raw/v2/scans/scene0000_00/scene0000_00_vh_clean_2.ply"
        ... )  # doctest: +SKIP

        ```
    """
    plydata = load_ply(file_path)
    vertices = structured_to_unstructured(plydata["vertex"], dtype=np.float32)
    indices = plydata["face"]["vertex_indices"]
    face = np.stack(list(indices), axis=0) if indices.dtype.kind == "O" else indices
    return torch.from_numpy(vertices), torch.from_numpy(face).long()


def load_scannet_scene_metadata(meta_path: PathLike, /) -> Dict[str, Any]:
    """Load a ScanNet metadata file and return the metadata.

    Args:
        meta_path: The path to the metadata file, usually saved as `data/ScanNet/raw/v2/scans/{scan_id}/{scan_id}.txt`.

    Returns:
        The metadata.

    Examples:
        ```pycon
        >>> meta = load_scannet_scene_metadata(
        ...     "data/ScanNet/raw/v2/scans/scene0000_00/scene0000_00.txt"
        ... )  # doctest: +SKIP
        >>> meta.keys()  # doctest: +SKIP
        dict_keys(['axisAlignment', 'colorToDepthExtrinsics', 'colorHeight', 'colorWidth', 'depthHeight', 'depthWidth',
         'fx_color', 'fy_color', 'mx_color', 'my_color', 'numColorFrames', 'numDepthFrames', 'numIMUmeasurements',
         'sceneType'])

        ```
    """
    with open(meta_path) as f:
        lines = f.readlines()

    meta: Dict[str, Any] = {}
    for line in lines:
        if "=" not in line:
            continue

        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()

        if key in ["axisAlignment", "colorToDepthExtrinsics"]:
            matrix = np.fromstring(val, sep=" ", dtype=np.float32).reshape(4, 4)
            meta[key] = torch.from_numpy(matrix)
        elif val.isdigit():
            meta[key] = int(val)
        elif val.replace(".", "").isdigit():
            meta[key] = float(val)
        else:
            meta[key] = val

    return meta


def load_scannet_scene_aggregation_and_segs(
    aggregation_path: PathLike,
    segs_path: PathLike,
    label_to_idx: Optional[Dict[str, int]] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Read per-vertex instance ids and semantic labels from aggregation + segments.

    Args:
        aggregation_path: Path to the aggregation JSON file.
        segs_path: Path to the segments JSON file.
        label_to_idx: Optional mapping from `raw_category` string to NYU40 id
            (or any integer label). Built from the TSV with e.g.
            `{row["raw_category"]: int(row["nyu40id"]) for _, row in df.iterrows()}`.
            If provided, per-vertex semantic labels are returned.
            Unrecognized categories map to 0 (unlabeled).

    Returns:
        The per-vertex instance ids (the 0-based aggregation `objectId`, or `-1` for vertices in no
        segment group) and labels.

    Examples:
        ```pycon
        >>> scene_dir = "data/ScanNet/raw/v2/scans/scene0000_00"
        >>> instance, labels = load_scannet_scene_aggregation_and_segs(  # doctest: +SKIP
        ...     f"{scene_dir}/scene0000_00.aggregation.json",
        ...     f"{scene_dir}/scene0000_00.segs.json",
        ...     label_to_idx={"chair": 1, "floor": 2, "wall": 3},
        ... )

        ```
    """
    aggregation = load_json(aggregation_path)
    segments = load_json(segs_path)

    seg_indices = np.array(segments["segIndices"])
    num_vertices = len(seg_indices)

    # segment id -> list of vertex indices
    seg_to_verts: Dict[int, list[int]] = defaultdict(list)
    for vi, seg_id in enumerate(seg_indices):
        seg_to_verts[seg_id].append(vi)

    # ScanNet `objectId`s are 0-based, so unlabeled vertices must not default to 0 (they would merge with
    # the first object in per-instance grouping); -1 marks "no instance".
    instance = np.full(num_vertices, -1, dtype=np.int32)
    labels = np.full(num_vertices, SCANNET_UNK_IDX, dtype=np.int32) if label_to_idx is not None else None

    for group in aggregation["segGroups"]:
        object_id = group["objectId"]
        raw_label = group["label"]
        label = label_to_idx.get(raw_label, 0) if label_to_idx is not None else raw_label

        for seg_id in group["segments"]:
            for vi in seg_to_verts.get(seg_id, []):
                instance[vi] = object_id
                if labels is not None:
                    labels[vi] = label

    return (
        torch.from_numpy(instance),
        torch.from_numpy(labels) if labels is not None else None,
    )


def load_scannet_labels(file_path: PathLike) -> pd.DataFrame:
    """Load the ScanNet labels CSV file as a `pandas.DataFrame` object.

    Args:
        file_path: Path to the labels CSV file, usually located in the `raw` directory
            as `data/ScanNet/raw/metadata/scannetv2-labels.combined.tsv`

    Returns:
        The labels as a `pandas.DataFrame` object.

    Examples:
        ```pycon
        >>> file_path = "data/ScanNet/raw/metadata/scannetv2-labels.combined.tsv"
        >>> labels = load_scannet_labels(file_path)  # doctest: +SKIP

        ```
    """
    return pd.read_csv(file_path, sep="\t")


def select_scannet_classes(
    labels: pd.DataFrame,
    name: str,
    sort_by: Optional[str] = None,
    values: Union[Sequence[str], Literal["all"]] = "all",
) -> List[Any]:
    """Select the classes to load from the labels.

    Args:
        labels: The labels as a `pandas.DataFrame` object.
        name: The name of the column in the labels to select the classes from.
        sort_by: The column to sort the labels by.
        values: The values to select from the labels.

    Returns:
        The selected classes.

    Examples:
        ```pycon
        >>> labels = load_scannet_labels("data/ScanNet/raw/metadata/scannetv2-labels.combined.tsv")  # doctest: +SKIP
        >>> classes = select_scannet_classes(labels, "raw_category", sort_by="id", values=["wall", "floor"])  # doctest: +SKIP
        >>> nyu40classes = select_scannet_classes(labels, "nyu40class", sort_by="nyu40id", values="all")  # doctest: +SKIP

        ```
    """
    if sort_by is not None:
        labels = labels.sort_values(sort_by)

    original_values = labels[name].unique().tolist()

    if values == "all":
        return original_values
    elif isinstance(values, (list, tuple)):
        if not all(c in original_values for c in values):
            missing_values = ", ".join(set(values) - set(original_values))
            warnings.warn(
                f"Some values are not present in the labels {name!r}, "
                f"ignoring them: {missing_values}. "
                f"If you want to load all values, use 'all' instead.",
                stacklevel=2,
            )
            values = [c for c in values if c in original_values]

        return list(values)

    raise ValueError(
        f"Invalid values, expected 'all' or a sequence of strings associated to {name!r}, "
        f"but got {type(values).__name__}."
    )


def load_scannet_scene(
    mesh_path: PathLike,
    meta_path: Optional[PathLike] = None,
    aggregation_path: Optional[PathLike] = None,
    segments_path: Optional[PathLike] = None,
    label_to_idx: Optional[Dict[str, int]] = None,
    scene_id: Optional[str] = None,
    use_axis_alignment: bool = True,
) -> ScanNetData:
    """Load a ScanNet scene and return the parsed points, color, normal, instance, and labels
    in a dictionary format.

    Args:
        mesh_path: Path to the raw mesh file, usually saved as `data/ScanNet/raw/v2/scans/{scan_id}/{scan_id}.ply`.
        meta_path: Path to the metadata file, usually saved as `data/ScanNet/raw/v2/scans/{scan_id}/{scan_id}.txt`.
        aggregation_path: Path to the aggregation file, usually saved as `data/ScanNet/raw/v2/scans/{scan_id}/{scan_id}.aggregation.json`.
        segments_path: Path to the segments file, usually saved as `data/ScanNet/raw/v2/scans/{scan_id}/{scan_id}.segs.json`.
        label_to_idx: A dictionary mapping object labels to contiguous positive indices. The labels correspond to the `raw_category` column
            in the labels CSV file, or to the `label` key in the aggregation JSON file.
            This mapping is used to map object labels to their associated target indices.
        scene_id: Scene name stored under the `scene` key of the returned dictionary; `None` omits the key.
        use_axis_alignment: Whether to apply the axis alignment transformation from the
            scene metadata.  Set to `False` to keep the raw PLY coordinates.

    Returns:
        The loaded scene.

    Examples:
        ```pycon
        >>> labels_path = "data/ScanNet/raw/metadata/scannetv2-labels.combined.tsv"
        >>> labels = load_scannet_labels(labels_path)  # doctest: +SKIP
        >>> label_to_idx = {label: idx for idx, label in enumerate(labels["raw_category"].unique())}  # doctest: +SKIP
        >>> scene_dir = "data/ScanNet/raw/v2/scans/scene0000_00"
        >>> scene = load_scannet_scene(  # doctest: +SKIP
        ...     mesh_path=f"{scene_dir}/scene0000_00_vh_clean_2.ply",
        ...     meta_path=f"{scene_dir}/scene0000_00.txt",
        ...     aggregation_path=f"{scene_dir}/scene0000_00.aggregation.json",
        ...     segments_path=f"{scene_dir}/scene0000_00.segs.json",
        ...     label_to_idx=label_to_idx,
        ... )
        >>> scene  # doctest: +SKIP
        {'pos': tensor([[...]]), 'color': tensor([[...]]), 'normal': tensor([[...]]),
         'instance': tensor([...]), 'segment': tensor([...])}

        ```
    """
    label_to_idx = label_to_idx or {}

    # Load the points
    vertices, face = load_scannet_scene_mesh(mesh_path)
    pos, color = vertices[:, :3], vertices[:, 3:6].to(torch.uint8)

    # Optionally transform the points with the axis alignment matrix
    if use_axis_alignment:
        metadata = load_scannet_scene_metadata(meta_path) if meta_path else {}
        if "axisAlignment" in metadata:
            pos = transform_points(pos, metadata["axisAlignment"])

    normal = vertex_normals(pos, face)

    data: ScanNetData = {
        "pos": pos,
        "color": color,
        "normal": normal,
    }

    if aggregation_path and segments_path:
        instance, segment = load_scannet_scene_aggregation_and_segs(
            aggregation_path,
            segments_path,
            label_to_idx=label_to_idx,
        )
        data["instance"] = instance
        if segment is not None:
            data["segment"] = segment

    if scene_id:
        data["scene"] = scene_id

    return data


def tile_scannet_scene(
    scene: Dict[str, Any],
    block_size: float = 1.5,
    block_stride: float = 0.75,
    num_nodes: int = 8192,
    min_num_nodes: int = 100,
    scene_index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    r"""Split a single ScanNet scene dict into fixed-size spatial blocks.

    Sweeps a $\text{block\_size} \times \text{block\_size}$ window (full Z extent) over
    the scene with the given stride, matching the tiling procedure used in the
    DGCNN ScanNet evaluation protocol.

    Args:
        scene: Dict with at least `DataKeys.POS` (float32, $(N, 3)$).
            All other tensors with a leading dimension of $N$ are sliced in parallel.
        block_size: Side length of each square block in meters.
        block_stride: Step size for the sliding window in meters.
        num_nodes: Fixed number of nodes per block.
        min_num_nodes: Minimum number of raw nodes for a block to be kept.
        scene_index: If provided, each block will include `scene_index` and
            `num_scene_points` entries.

    Returns:
        List of dicts, one per retained block. Each block has exactly `num_nodes` nodes and extra
        `scene_max` (scene-level coordinate maxima, useful for downstream normalization),
        `block_center`, and `point_indices` entries.
    """
    pos = scene[DataKeys.POS]
    N = pos.shape[0]

    pos_min = pos.min(dim=0).values
    pos_max = pos.max(dim=0).values

    num_block_x = max(math.ceil((pos_max[0].item() - pos_min[0].item() - block_size) / block_stride) + 1, 1)
    num_block_y = max(math.ceil((pos_max[1].item() - pos_min[1].item() - block_size) / block_stride) + 1, 1)

    x = pos[:, 0]
    y = pos[:, 1]

    blocks: List[Dict[str, Any]] = []
    for i in range(num_block_x):
        for j in range(num_block_y):
            s_x = pos_min[0].item() + i * block_stride
            e_x = min(s_x + block_size, pos_max[0].item())
            s_x = e_x - block_size
            s_y = pos_min[1].item() + j * block_stride
            e_y = min(s_y + block_size, pos_max[1].item())
            s_y = e_y - block_size

            mask = (x >= s_x - 1e-8) & (x <= e_x + 1e-8) & (y >= s_y - 1e-8) & (y <= e_y + 1e-8)
            indices = mask.nonzero(as_tuple=True)[0]
            n = indices.numel()
            if n < min_num_nodes:
                continue

            if n >= num_nodes:
                chosen = indices[torch.randperm(n)[:num_nodes]]
            else:
                chosen = indices[torch.randint(0, n, (num_nodes,))]

            block: Dict[str, Any] = {}
            for key, val in scene.items():
                if isinstance(val, Tensor) and val.shape[0] == N:
                    block[key] = val[chosen].clone()
                else:
                    block[key] = val

            block[DataKeys.SCENE_MAX] = pos_max.clone()
            block[DataKeys.BLOCK_CENTER] = torch.tensor(
                [s_x + block_size / 2.0, s_y + block_size / 2.0, 0.0], dtype=pos.dtype
            )
            block[DataKeys.POINT_INDICES] = chosen
            if scene_index is not None:
                block[DataKeys.SCENE_INDEX] = scene_index
                block[DataKeys.NUM_SCENE_POINTS] = N
            blocks.append(block)

    return blocks


class ScanNet(PointCloudDataset):
    """The ScanNet dataset as described in the paper
    :arxiv: [ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes](https://arxiv.org/abs/1702.04405).
    This dataset contains 2.5M views in 1513 scans acquired in 707 distinct spaces.
    Each scan is annotated with 3D camera poses, meshes, object segmentation, and scene semantics for
    a total of 36,000 annotated object instance.

    The dataset is available in two versions:

    - `v1`: The original dataset with 1,513 scans.
    - `v2`: Improved annotation coverage to ~90% (from 63% in v1),
        with 100 more scans for test.

    Note:
        It is recommended to use the `v2` version, as it contains more annotated object instance.
        The `v1` version is kept for backward compatibility.

    Note:
        By default, the labels are taken from the `nyu40class` column in the labels CSV file,
        and the `nyu40id` column is used to sort the labels. Note than the `class_to_idx` property
        returns a dictionary mapping the class name to the contiguous index, and indices
        may not correspond to the `nyu40id` values.

        In most cases, the loaded labels are contiguous; see `class_to_idx` for the mapping from
        class name to index (indices may not match raw `nyu40id` values in the source files).

    The raw data is read from `<root>/ScanNet/raw`, in the layout of the ScanNet server: the test scans sit under
    `v2/scans` next to the train and val scans, and the labels under `v2/tasks`.

    ```text
    metadata/
        scannetv2_train.txt
        scannetv2_val.txt
        scannetv2_test.txt
    v2/
        scans/
            scene0000_00/
                scene0000_00.txt
                scene0000_00.aggregation.json
                scene0000_00_vh_clean_2.0.010000.segs.json
                scene0000_00_vh_clean_2.ply
            ...
        tasks/
            scannetv2-labels.combined.tsv
    ```

    The split lists under `metadata/` are not part of the ScanNet release: `download=True` fetches them from
    `meta_url`. The official download script writes `scans/`, `scans_test/` and the labels file at the top of its
    output directory, to be moved into this layout. With `version="v1"`, the train and val scans are read from
    `v1/scans` and the labels from `v1/tasks/scannet-labels.combined.tsv`.

    Args:
        root: The root directory of the dataset.
        version: The version of the dataset to use.
        split: The split to load, one of `train`, `val`, or `test`.
        label_name: The name of the label column in the labels CSV file.
        label_id: The name of the id column in the labels CSV file.
        use_axis_alignment: If True, apply ScanNet's axis-alignment transform to the mesh.
        return_superpoint: Also emit the per-point `superpoint` ids, read from the raw
            `scans/<scene>/<scene>_vh_clean_2.0.010000.segs.json` mesh segmentation (requires the raw scans).
        block_size: If set, split each scene into ground-plane blocks of this size (meters) for training.
        block_stride: Stride between adjacent blocks when `block_size` is set.
        num_nodes: Number of points sampled per block (when `block_size` is set) or per scene.
        min_num_nodes: Skip blocks with fewer than this many points.
        transform: A callable that transforms the data when retrieved from the dataset.
        download: Whether to download the raw data. Only the files missing from the raw tree are fetched, so an
            interrupted download resumes and another split adds its scans.
        force_download: Whether to force the download of the raw data.
        force_process: Whether to force the processing of the raw data.
        show_progress: Whether to show a progress bar during processing.
        num_workers: Worker processes for preprocessing, or `None` for sequential processing.
        accept_terms: Confirm that you have signed the ScanNet terms of use (`terms_url`). When left `False`,
            `download` asks for the confirmation on the terminal, once in every process that triggers the download.

    Example:
        Assuming you have downloaded the raw dataset from https://kaldir.vc.in.tum.de/scannet/,
        and laid it out as above under `data/ScanNet/raw`, you can load the dataset as follows:

        ```python
        from torch_pointcloud.datasets import ScanNet

        dataset = ScanNet(
            root="data",
            version="v2",
            split="train",
        )
        ```

        By default, the labels are taken from the `nyu40class` column in the labels CSV file,
        and the `nyu40id` column is used to map the labels to contiguous indices.
        You can change this by setting the `label_name` and `label_id` arguments.

        For example, to use the `raw_category` column and the `id` column, you can do:

        ```python
        from torch_pointcloud.datasets import ScanNet

        dataset = ScanNet(
            root="data",
            version="v2",
            split="train",
            label_name="raw_category",
            label_id="id",
        )
        ```
    """

    unk_cls = "<unk>"
    unk_idx = 0

    format_version = 2
    data_url = "https://kaldir.vc.in.tum.de/scannet/"
    terms_url = "https://kaldir.vc.in.tum.de/scannet/ScanNet_TOS.pdf"
    meta_url = "https://raw.githubusercontent.com/facebookresearch/votenet/master/scannet/meta_data/"
    label_resources = [
        "v1/tasks/scannet-labels.combined.tsv",  # v1 raw labels
        "v2/tasks/scannetv2-labels.combined.tsv",  # v2 raw labels
    ]
    scan_ids_resource = "{version}/scans.txt"
    scan_resources = [
        # "v1/scans/{scan_id}/{scan_id}.sens",  # NOTE: The `.sens` file from the v2 version is the same as the v1
        "{version}/scans/{scan_id}/{scan_id}.aggregation.json",
        "{version}/scans/{scan_id}/{scan_id}.txt",
        "{version}/scans/{scan_id}/{scan_id}_vh_clean_2.0.010000.segs.json",
        "{version}/scans/{scan_id}/{scan_id}_vh_clean_2.ply",
        # "{version}/scans/{scan_id}/{scan_id}_vh_clean.ply",
        # "{version}/scans/{scan_id}/{scan_id}_vh_clean.segs.json",
        "{version}/scans/{scan_id}/{scan_id}_vh_clean.aggregation.json",
        # "{version}/scans/{scan_id}/{scan_id}_vh_clean_2.labels.ply",
        # "{version}/scans/{scan_id}/{scan_id}_2d-instance.zip",
        # "{version}/scans/{scan_id}/{scan_id}_2d-instance-filt.zip",
        # "{version}/scans/{scan_id}/{scan_id}_2d-label.zip",
        # "{version}/scans/{scan_id}/{scan_id}_2d-label-filt.zip",
    ]
    test_scan_ids_resource = "v2/scans_test.txt"
    test_scan_resources = [
        # "v2/scans/{scan_id}/{scan_id}.sens",
        "v2/scans/{scan_id}/{scan_id}.txt",
        "v2/scans/{scan_id}/{scan_id}_vh_clean_2.ply",
        # "v2/scans/{scan_id}/{scan_id}_vh_clean.ply",
    ]
    meta_resources = [
        "scannetv2-labels.combined.tsv",
        "scannetv2_train.txt",
        "scannetv2_test.txt",
        "scannetv2_val.txt",
    ]

    def __init__(
        self,
        root: PathLike,
        *,
        version: Literal["v1", "v2"] = "v2",
        split: Literal["train", "test", "val"] = "train",
        label_name: str = "nyu40class",
        label_id: str = "nyu40id",
        use_axis_alignment: bool = True,
        return_superpoint: bool = False,
        block_size: Optional[float] = None,
        block_stride: float = 0.75,
        num_nodes: int = 8192,
        min_num_nodes: int = 100,
        transform: Optional[Callable] = None,
        download: bool = False,
        force_download: bool = False,
        force_process: bool = False,
        show_progress: bool = True,
        num_workers: Optional[int] = None,
        accept_terms: bool = False,
    ) -> None:
        super().__init__(root)
        if split not in ["train", "val", "test"]:
            raise ValueError(f"Invalid split {split!r}, expected one of 'train', 'val' or 'test'.")

        self.version = version
        self.split = split
        self.label_name = label_name
        self.label_id = label_id
        self.use_axis_alignment = use_axis_alignment
        self.return_superpoint = return_superpoint
        self.transform = transform
        self.show_progress = show_progress
        self.accept_terms = accept_terms

        if download or force_download:
            self.download(force=force_download)

        self.process(force=force_process, num_workers=num_workers, show_progress=show_progress)
        self.load(
            show_progress=show_progress,
            block_size=block_size,
            block_stride=block_stride,
            num_nodes=num_nodes,
            min_num_nodes=min_num_nodes,
        )

    @cached_property
    def labels(self) -> pd.DataFrame:
        """The raw label table, read from the version's combined labels TSV."""
        resource_path = self.label_resources[int(self.version == "v2")]
        resource_path = resource_path.format(version=self.version)
        labels_path = Path(self.raw_dir, resource_path)
        return load_scannet_labels(labels_path)

    @cached_property
    def _column_classes(self) -> List[str]:
        df = self.labels.sort_values(self.label_id, kind="stable")
        classes: List[str] = df[self.label_name].unique().tolist()
        return [self.unk_cls, *classes]

    @cached_property
    def classes(self) -> List[str]:
        """Class names in label order."""
        return list(self._column_classes)

    @cached_property
    def class_to_idx(self) -> Dict[str, int]:
        """Mapping from class name to label index."""
        return {cls: idx for idx, cls in enumerate(self.classes)}

    @cached_property
    def relabel(self) -> Optional[T.Relabel]:
        """Transform remapping the raw segment ids to the benchmark ids, or `None` when they are used as-is."""
        return None

    def raw_files_exist(self) -> bool:
        # Check that the labels file exists
        label_resource = self.label_resources[int(self.version == "v2")].format(version=self.version)
        labels_path = Path(self.raw_dir, label_resource)
        if not labels_path.exists():
            return False

        # Check that the scans directory exists
        version_dir = self.version if self.split in ["train", "val"] else "v2"
        scans_dir = Path(self.raw_dir, version_dir, "scans")
        if not scans_dir.exists():
            return False

        # Check that there is at least one scene directory
        scene_dirs = list(scans_dir.glob("scene*"))
        if len(scene_dirs) == 0:
            return False
        return True

    @property
    def processed_dir(self) -> str:
        """Path to the processed cache directory, suffixed `_noalign` when axis alignment is off."""
        base = Path(self.data_dir, "processed")
        if not self.use_axis_alignment:
            base = Path(str(base) + "_noalign")
        return base.absolute().as_posix()

    @property
    def processed_files(self) -> List[Path]:
        """Sorted list of the split's processed scene directories."""
        scene_paths = Path(self.processed_dir, self.split).glob("*/pos.npy")
        return sorted(p.parent for p in scene_paths if not p.parent.name.endswith(".tmp"))

    @property
    @override
    def cache_meta(self) -> Dict[str, Any]:
        return {
            **super().cache_meta,
            "version": self.version,
            "label_name": self.label_name,
            "label_id": self.label_id,
        }

    @property
    @override
    def cache_meta_paths(self) -> List[str]:
        return [Path(self.processed_dir, self.split, "meta.json").as_posix()]

    def processed_files_exist(self) -> bool:
        split_dir = Path(self.processed_dir, self.split)
        scene_dirs = self.processed_files
        if not scene_dirs:
            return False

        file_names = ("pos.npy", "color.npy", "normal.npy")
        incomplete = [d.name for d in scene_dirs if not all((d / name).exists() for name in file_names)]
        missing: List[str] = []
        split_file = Path(self.raw_dir, "metadata", f"scannetv2_{self.split}.txt")
        if split_file.exists():
            with open(split_file) as f:
                expected = {line.strip() for line in f if line.strip()}
            missing = sorted(expected - {d.name for d in scene_dirs})

        if incomplete or missing:
            scans_dir = self.raw_scans_dir
            absent = [scene for scene in missing if not (scans_dir / scene / f"{scene}_vh_clean_2.ply").exists()]
            hint = "Pass `force_process=True` to reprocess the raw data."
            if absent:
                hint = (
                    f"{len(absent)} of the missing scene(s) have no mesh under {scans_dir.as_posix()!r}: "
                    "pass `download=True` to fetch them, together with `force_process=True` to reprocess the raw data."
                )

            raise RuntimeError(
                f"Incomplete processed cache at {split_dir.as_posix()!r}: {len(missing)} missing scene(s) "
                f"{missing[:5]}, {len(incomplete)} incomplete scene(s) {incomplete[:5]}. {hint}"
            )

        return True

    @property
    def raw_scans_dir(self) -> Path:
        """Path to the raw scans of the split: `raw/<version>/scans`, or `raw/v2/scans` for the test split."""
        version_dir = self.version if self.split in ["train", "val"] else "v2"
        return Path(self.raw_dir, version_dir, "scans")

    def raw_split_files_exist(self) -> bool:
        """Check whether the raw tree holds the labels, the split list and the mesh of every scene of the split.

        Returns:
            True if nothing of the split is left to download, False otherwise.
        """
        split_file = Path(self.raw_dir, "metadata", f"scannetv2_{self.split}.txt")
        if not self.raw_files_exist() or not split_file.exists():
            return False

        scans_dir = self.raw_scans_dir
        scene_ids = split_file.read_text().split()
        return all((scans_dir / scene_id / f"{scene_id}_vh_clean_2.ply").exists() for scene_id in scene_ids)

    def download(self, force: bool = False) -> None:
        """Download the split lists, the labels and the scans that the raw tree does not hold yet.

        Nothing is requested when `raw_split_files_exist`. Otherwise the remote scan list is walked and the files
        already on disk are kept, so an interrupted download resumes and a second split adds its scans.

        Args:
            force: Download every file again, replacing the ones on disk.

        Raises:
            RuntimeError: If the terms of use are not accepted.
        """
        if self.raw_split_files_exist() and not force:
            return

        check_terms_accepted(self.accept_terms, type(self).__name__, self.terms_url)

        # Download the metadata, to get train / val / test splits
        # to reproduce SOTA benchmarks
        for resource_path in self.meta_resources:
            url = urljoin(self.meta_url, resource_path)
            file_name = Path(resource_path).name
            out_path = Path(self.raw_dir, "metadata", file_name)
            download_url(
                url,
                out_path,
                description=f"Downloading metadata {file_name!r}",
                show_progress=self.show_progress,
                overwrite=force,
            )

        # A tree downloaded by hand lacks only the split lists, which are not part of the ScanNet release.
        if self.raw_split_files_exist() and not force:
            return

        # Download associated labels and categories
        resource_path = self.label_resources[int(self.version == "v2")]
        resource_path = resource_path.format(version=self.version)
        url = urljoin(self.data_url, resource_path)
        out_path = Path(self.raw_dir, resource_path)
        download_url(
            url,
            out_path,
            description=f"Downloading labels {Path(out_path).name!r}",
            show_progress=self.show_progress,
            overwrite=True if force else "incomplete",
        )

        # Search for all available scans
        is_train_val = self.split in ["train", "val"]
        resource_path = self.scan_ids_resource if is_train_val else self.test_scan_ids_resource
        resource_path = resource_path.format(version=self.version)
        url = urljoin(self.data_url, resource_path)
        with urlopen(url) as f:
            scan_ids = [line.decode("utf-8").strip() for line in f]

        # Scan ids come from a remote list and are interpolated into local write paths.
        for scan_id in scan_ids:
            if not _SCAN_ID_PATTERN.match(scan_id):
                raise RuntimeError(f"Invalid scan id {scan_id!r} in the remote scan list.")

        # Download all resources per scan
        raw_dir = Path(self.raw_dir).resolve()
        resources = self.scan_resources if is_train_val else self.test_scan_resources
        for i, scan_id in enumerate(scan_ids):
            for resource_path in resources:
                resource_path = resource_path.format(version=self.version, scan_id=scan_id)
                url = urljoin(self.data_url, resource_path)
                out_path = Path(self.raw_dir, resource_path)
                if not out_path.resolve().is_relative_to(raw_dir):
                    raise RuntimeError(f"Scan id {scan_id!r} resolves outside the raw directory: {out_path}.")

                file_name = Path(resource_path).name
                download_url(
                    url,
                    out_path,
                    description=f"Downloading scans [{i + 1}/{len(scan_ids)}] {file_name!r}",
                    show_progress=self.show_progress,
                    overwrite=force,
                )

    def write_processed_files(self, num_workers: Optional[int] = None, show_progress: bool = True) -> bool:
        raw_dir = Path(self.raw_dir)
        if not self.raw_files_exist():
            labels_path = raw_dir / self.label_resources[int(self.version == "v2")]
            missing_path = labels_path if not labels_path.exists() else self.raw_scans_dir / "scene*"
            raise RuntimeError(
                f"Dataset not found at {self.root!r}: {missing_path.as_posix()!r} is missing. "
                f"You can download the raw dataset from {self.data_url!r}, "
                f"and extract it under {self.raw_dir!r} in the layout of the `{type(self).__name__}` docstring, "
                "or pass `download=True`."
            )

        # Create the mapping between object labels (also named "raw_category" in the CSV labels) and indices
        raw_col = "raw_category" if self.version == "v2" else "category"

        # Two-step mapping: raw_category -> self.label_name (e.g. nyu40class) -> contiguous index.
        # A direct raw_category lookup in class_to_idx is wrong when label_name != label_col
        # (e.g. label_name="nyu40class"): "couch" would miss "sofa", "fridge" would miss
        # "refrigerator", etc. Iterating the TSV rows provides the correct intermediate mapping.
        name_to_idx = {name: idx for idx, name in enumerate(self._column_classes)}
        label_to_idx = {raw: name_to_idx[name] for raw, name in zip(self.labels[raw_col], self.labels[self.label_name])}
        label_to_idx[self.unk_cls] = self.unk_idx

        # Look for the associated scene IDs for the specified split
        is_train_val = self.split in ["train", "val"]
        scans_dir = Path(raw_dir, self.version if is_train_val else "v2", "scans")
        split_file = raw_dir / "metadata" / f"scannetv2_{self.split}.txt"
        if not split_file.exists():
            raise RuntimeError(
                f"Split list not found at {split_file.as_posix()!r}. It is not part of the ScanNet release: "
                f"pass `download=True` to fetch it, or download it from {urljoin(self.meta_url, split_file.name)!r}."
            )

        with open(split_file) as f:
            scene_ids = sorted([line.strip() for line in f])

        for scene_id in scene_ids:
            if not _SCAN_ID_PATTERN.match(scene_id):
                raise RuntimeError(f"Invalid scan id {scene_id!r} in {split_file.as_posix()!r}.")

        split_dir = Path(self.processed_dir, self.split)
        split_dir.mkdir(parents=True, exist_ok=True)
        remove_stale_temporaries(split_dir)

        def process_scene(scene_id: str) -> bool:
            meta_path = next(scans_dir.glob(f"{scene_id}/{scene_id}.txt"), None)
            mesh_path = next(scans_dir.glob(f"{scene_id}/{scene_id}_vh_clean_2.ply"), None)
            aggregation_path = next(scans_dir.glob(f"{scene_id}/{scene_id}.aggregation.json"), None)
            segments_path = next(scans_dir.glob(f"{scene_id}/{scene_id}_vh_clean_2.0.010000.segs.json"), None)

            if not mesh_path:
                warnings.warn(
                    f"Scene {scene_id!r} is missing a mesh file. "
                    f"Make sure the scene has a {scene_id}_vh_clean_2.ply file.",
                    category=RuntimeWarning,
                    stacklevel=2,
                )
                return False

            try:
                data = load_scannet_scene(
                    mesh_path=mesh_path,
                    meta_path=meta_path,
                    aggregation_path=aggregation_path,
                    segments_path=segments_path,
                    label_to_idx=label_to_idx,
                    scene_id=scene_id,
                    use_axis_alignment=self.use_axis_alignment,
                )
            except Exception as e:
                warnings.warn(
                    f"Error loading scene {scene_id!r}: {e!r}. Skipping...", category=RuntimeWarning, stacklevel=2
                )
                return False

            scene_dir = split_dir / scene_id
            with atomic_path(scene_dir) as tmp_dir:
                tmp_dir.mkdir()
                np.save(tmp_dir / "pos.npy", data["pos"].numpy())
                np.save(tmp_dir / "color.npy", data["color"].numpy())
                np.save(tmp_dir / "normal.npy", data["normal"].numpy())
                if "segment" in data:
                    np.save(tmp_dir / "segment.npy", data["segment"].numpy())
                if "instance" in data:
                    np.save(tmp_dir / "instance.npy", data["instance"].numpy())
            return True

        results = parallel_map(
            process_scene,
            scene_ids,
            num_workers=num_workers,
            total=len(scene_ids),
            desc="Processing",
            show_progress=show_progress,
        )

        # A scene that failed keeps no directory from an earlier build, whose labels may follow other columns.
        for scene_id, written in zip(scene_ids, results):
            if not written:
                shutil.rmtree(split_dir / scene_id, ignore_errors=True)

        return all(results)

    def load(
        self,
        block_size: Optional[float] = None,
        block_stride: float = 0.75,
        num_nodes: int = 8192,
        min_num_nodes: int = 100,
        show_progress: bool = True,
    ) -> None:
        self.data: List[Union[Path, Dict[str, Any]]] = []
        self.scene_boundaries: List[int] = []
        scene_paths = self.processed_files
        if not scene_paths:
            raise RuntimeError(
                f"No processed scenes found under {Path(self.processed_dir, self.split).as_posix()!r}. "
                f"Check that the scans of the {self.split!r} split are under {self.raw_scans_dir.as_posix()!r} "
                "(pass `download=True` to fetch them), then pass `force_process=True` to reprocess the raw data."
            )
        if block_size is None or block_size <= 0:
            # Whole scenes are read in `__getitem__`, so the split costs no memory and no upfront pass.
            self.data = list(scene_paths)
            self.scene_boundaries = list(range(1, len(scene_paths) + 1))
            return

        for scene_idx, path in tqdm(
            enumerate(scene_paths),
            desc="Loading",
            total=len(scene_paths),
            disable=not show_progress,
        ):
            scene = self.read_scene(path)
            if block_size is not None and block_size > 0:
                blocks = tile_scannet_scene(
                    scene,
                    block_size=block_size,
                    block_stride=block_stride,
                    num_nodes=num_nodes,
                    min_num_nodes=min_num_nodes,
                    scene_index=scene_idx,
                )
                self.data.extend(blocks)
            else:
                self.data.append(scene)
            self.scene_boundaries.append(len(self.data))

    def _load_superpoint(self, scene_id: str, num_points: int) -> Tensor:
        version_dir = self.version if self.split in ["train", "val"] else "v2"
        segs_path = Path(self.raw_dir, version_dir, "scans", scene_id, f"{scene_id}_vh_clean_2.0.010000.segs.json")
        if not segs_path.exists():
            raise RuntimeError(
                f"Superpoint file not found at {segs_path.as_posix()!r}. "
                f"You can download the raw dataset from {self.data_url!r}, "
                f"and extract it under {self.raw_dir!r}."
            )

        superpoint = torch.tensor(load_json(segs_path)["segIndices"], dtype=torch.long)
        if superpoint.shape[0] != num_points:
            raise RuntimeError(
                f"{scene_id}: superpoint/point count mismatch ({superpoint.shape[0]} vs {num_points}). "
                "Pass `force_process=True` to reprocess the raw data."
            )
        return superpoint

    def read_scene(self, path: Path) -> Dict[str, Any]:
        r"""Read one processed scene directory into a sample dict, relabeled if `relabel` is set.

        Args:
            path: Processed scene directory holding `pos.npy`, `color.npy`, `normal.npy` and,
                when annotated, `segment.npy` / `instance.npy`.

        Returns:
            The scene as a `DataKeys`-keyed dict of tensors plus its `DataKeys.SCENE` id.

        Example:
            ```python
            from torch_pointcloud.datasets import ScanNet20

            dataset = ScanNet20(root="data", split="val")
            scene = dataset.read_scene(dataset.processed_files[0])
            scene["pos"].shape  # (N, 3)
            ```
        """
        scene: Dict[str, Any] = {
            DataKeys.POS: torch.from_numpy(np.load(path / "pos.npy")),
            DataKeys.COLOR: torch.from_numpy(np.load(path / "color.npy")),
            DataKeys.NORMAL: torch.from_numpy(np.load(path / "normal.npy")),
            DataKeys.SCENE: path.name,
        }
        if (path / "segment.npy").exists():
            scene[DataKeys.SEGMENT] = torch.from_numpy(np.load(path / "segment.npy")).long()
        if (path / "instance.npy").exists():
            scene[DataKeys.INSTANCE] = torch.from_numpy(np.load(path / "instance.npy")).long()
        if self.return_superpoint:
            scene[DataKeys.SUPERPOINT] = self._load_superpoint(path.name, scene[DataKeys.POS].shape[0])
        if self.relabel is not None and DataKeys.SEGMENT in scene:
            scene = self.relabel(scene)
        return scene

    @override
    def __getitem__(self, index: int) -> Dict[str, Any]:
        entry = self.data[index]
        data = self.read_scene(entry) if isinstance(entry, Path) else dict(entry)
        if self.transform is not None:
            data = self.transform(data)
        return data

    @override
    def __len__(self) -> int:
        return len(self.data)


class ScanNet20(ScanNet):
    r"""ScanNet restricted to the standard 20-class semantic-segmentation benchmark.

    A thin wrapper over `ScanNet` that fixes the label columns to `nyu40class` / `nyu40id` and exposes
    the official 20-class benchmark label set (wall, floor, cabinet, ..., otherfurniture) plus the
    `<unk>` ignore class at index $0$. The `relabel` transform, applied while loading, maps the raw
    NYU40 segment ids onto these contiguous benchmark indices; points outside the 20 classes map to
    `<unk>`. The processed cache lives in `processed_20/` so it never collides with the base `ScanNet`
    or `ScanNet200` caches.

    The raw data is read from `<root>/ScanNet/raw`, in the layout of the ScanNet server: the test scans sit under
    `v2/scans` next to the train and val scans, and the labels under `v2/tasks`.

    ```text
    metadata/
        scannetv2_train.txt
        scannetv2_val.txt
        scannetv2_test.txt
    v2/
        scans/
            scene0000_00/
                scene0000_00.txt
                scene0000_00.aggregation.json
                scene0000_00_vh_clean_2.0.010000.segs.json
                scene0000_00_vh_clean_2.ply
            ...
        tasks/
            scannetv2-labels.combined.tsv
    ```

    The split lists under `metadata/` are not part of the ScanNet release: `download=True` fetches them from
    `meta_url`. The official download script writes `scans/`, `scans_test/` and the labels file at the top of its
    output directory, to be moved into this layout.

    Args:
        root: The root directory of the dataset.
        version: The version of the dataset to use.
        split: The split to load, one of `train`, `val`, or `test`.
        use_axis_alignment: If True, apply ScanNet's axis-alignment transform to the mesh.
        return_superpoint: Also emit the per-point `superpoint` ids, read from the raw
            `scans/<scene>/<scene>_vh_clean_2.0.010000.segs.json` mesh segmentation (requires the raw scans).
        block_size: If set, split each scene into ground-plane blocks of this size (meters) for training.
        block_stride: Stride between adjacent blocks when `block_size` is set.
        num_nodes: Number of points sampled per block (when `block_size` is set) or per scene.
        min_num_nodes: Skip blocks with fewer than this many points.
        transform: A callable that transforms the data when retrieved from the dataset.
        download: Whether to download the raw data. Only the files missing from the raw tree are fetched, so an
            interrupted download resumes and another split adds its scans.
        force_download: Whether to force the download of the raw data.
        force_process: Whether to force the processing of the raw data.
        show_progress: Whether to show a progress bar during processing.
        num_workers: Worker processes for preprocessing, or `None` for sequential processing.
        accept_terms: Confirm that you have signed the ScanNet terms of use (`terms_url`). When left `False`,
            `download` asks for the confirmation on the terminal, once in every process that triggers the download.

    Example:
        Assuming you have downloaded the raw dataset from https://kaldir.vc.in.tum.de/scannet/
        and laid it out as above under `data/ScanNet/raw`, you can load the benchmark labels as follows:

        ```python
        from torch_pointcloud.datasets import ScanNet20

        dataset = ScanNet20(root="data", split="val")
        sample = dataset[0]
        sample["segment"].unique()  # benchmark indices in [0, 20]
        ```
    """

    def __init__(
        self,
        root: PathLike,
        *,
        version: Literal["v1", "v2"] = "v2",
        split: Literal["train", "test", "val"] = "train",
        use_axis_alignment: bool = True,
        return_superpoint: bool = False,
        block_size: Optional[float] = None,
        block_stride: float = 0.75,
        num_nodes: int = 8192,
        min_num_nodes: int = 100,
        transform: Optional[Callable] = None,
        download: bool = False,
        force_download: bool = False,
        force_process: bool = False,
        show_progress: bool = True,
        num_workers: Optional[int] = None,
        accept_terms: bool = False,
    ) -> None:
        super().__init__(
            root=root,
            version=version,
            split=split,
            label_name="nyu40class",
            label_id="nyu40id",
            use_axis_alignment=use_axis_alignment,
            return_superpoint=return_superpoint,
            block_size=block_size,
            block_stride=block_stride,
            num_nodes=num_nodes,
            min_num_nodes=min_num_nodes,
            transform=transform,
            download=download,
            force_download=force_download,
            force_process=force_process,
            show_progress=show_progress,
            num_workers=num_workers,
            accept_terms=accept_terms,
        )

    @override
    @property
    def name(self) -> str:
        """Name of the dataset directory (shared with `ScanNet`)."""
        return "ScanNet"

    @override
    @property
    def processed_dir(self) -> str:
        """Path to the processed cache directory, suffixed `_20` for the 20-class benchmark."""
        return super().processed_dir + "_20"

    @override
    @cached_property
    def classes(self) -> List[str]:
        """Class names in label order."""
        return [self.unk_cls, *SCANNET20_CLASSES]

    @override
    @cached_property
    def relabel(self) -> T.Relabel:
        """Transform remapping the raw segment ids to the 20 benchmark ids."""
        return T.Relabel(keys=DataKeys.SEGMENT, labels=SCANNET20_LABELS)


class ScanNet200(ScanNet):
    r"""ScanNet restricted to the 200-class benchmark, as described in the paper
    :arxiv: [Language-Grounded Indoor 3D Semantic Segmentation in the Wild](https://arxiv.org/abs/2204.07761).

    A thin wrapper over `ScanNet` that reads the fine-grained `raw_category` / `id` label columns and
    exposes the 200-class benchmark label set plus the `<unk>` ignore class at index $0$. The `relabel`
    transform, applied while loading, maps the raw category ids onto contiguous benchmark indices;
    categories outside the 200 classes map to `<unk>`. The processed cache lives in `processed_200/` so
    it never collides with the base `ScanNet` or `ScanNet20` caches.

    The raw data is read from `<root>/ScanNet/raw`, in the layout of the ScanNet server: the test scans sit under
    `v2/scans` next to the train and val scans, and the labels under `v2/tasks`.

    ```text
    metadata/
        scannetv2_train.txt
        scannetv2_val.txt
        scannetv2_test.txt
    v2/
        scans/
            scene0000_00/
                scene0000_00.txt
                scene0000_00.aggregation.json
                scene0000_00_vh_clean_2.0.010000.segs.json
                scene0000_00_vh_clean_2.ply
            ...
        tasks/
            scannetv2-labels.combined.tsv
    ```

    The split lists under `metadata/` are not part of the ScanNet release: `download=True` fetches them from
    `meta_url`. The official download script writes `scans/`, `scans_test/` and the labels file at the top of its
    output directory, to be moved into this layout.

    Args:
        root: The root directory of the dataset.
        version: The version of the dataset to use.
        split: The split to load, one of `train`, `val`, or `test`.
        use_axis_alignment: If True, apply ScanNet's axis-alignment transform to the mesh.
        return_superpoint: Also emit the per-point `superpoint` ids, read from the raw
            `scans/<scene>/<scene>_vh_clean_2.0.010000.segs.json` mesh segmentation (requires the raw scans).
        block_size: If set, split each scene into ground-plane blocks of this size (meters) for training.
        block_stride: Stride between adjacent blocks when `block_size` is set.
        num_nodes: Number of points sampled per block (when `block_size` is set) or per scene.
        min_num_nodes: Skip blocks with fewer than this many points.
        transform: A callable that transforms the data when retrieved from the dataset.
        download: Whether to download the raw data. Only the files missing from the raw tree are fetched, so an
            interrupted download resumes and another split adds its scans.
        force_download: Whether to force the download of the raw data.
        force_process: Whether to force the processing of the raw data.
        show_progress: Whether to show a progress bar during processing.
        num_workers: Worker processes for preprocessing, or `None` for sequential processing.
        accept_terms: Confirm that you have signed the ScanNet terms of use (`terms_url`). When left `False`,
            `download` asks for the confirmation on the terminal, once in every process that triggers the download.

    Example:
        Assuming you have downloaded the raw dataset from https://kaldir.vc.in.tum.de/scannet/
        and laid it out as above under `data/ScanNet/raw`, you can load the benchmark labels as follows:

        ```python
        from torch_pointcloud.datasets import ScanNet200

        dataset = ScanNet200(root="data", split="val")
        sample = dataset[0]
        sample["segment"].unique()  # benchmark indices in [0, 200]
        ```
    """

    def __init__(
        self,
        root: PathLike,
        *,
        version: Literal["v1", "v2"] = "v2",
        split: Literal["train", "test", "val"] = "train",
        use_axis_alignment: bool = True,
        return_superpoint: bool = False,
        block_size: Optional[float] = None,
        block_stride: float = 0.75,
        num_nodes: int = 8192,
        min_num_nodes: int = 100,
        transform: Optional[Callable] = None,
        download: bool = False,
        force_download: bool = False,
        force_process: bool = False,
        show_progress: bool = True,
        num_workers: Optional[int] = None,
        accept_terms: bool = False,
    ) -> None:
        super().__init__(
            root=root,
            version=version,
            split=split,
            label_name="raw_category",
            label_id="id",
            use_axis_alignment=use_axis_alignment,
            return_superpoint=return_superpoint,
            block_size=block_size,
            block_stride=block_stride,
            num_nodes=num_nodes,
            min_num_nodes=min_num_nodes,
            transform=transform,
            download=download,
            force_download=force_download,
            force_process=force_process,
            show_progress=show_progress,
            num_workers=num_workers,
            accept_terms=accept_terms,
        )

    @override
    @property
    def name(self) -> str:
        """Name of the dataset directory (shared with `ScanNet`)."""
        return "ScanNet"

    @override
    @property
    def processed_dir(self) -> str:
        """Path to the processed cache directory, suffixed `_200` for the 200-class benchmark."""
        return super().processed_dir + "_200"

    @override
    @cached_property
    def classes(self) -> List[str]:
        """Class names in label order."""
        # The TSV `category` column is not constant per `id` (id 1163 has rows `object` then `stick`);
        # the official ScanNet200 class list names each benchmark id after its first row, so keep that one.
        id_to_name: Dict[int, str] = {}
        for label, name in zip(self.labels[self.label_id], self.labels["category"]):
            id_to_name.setdefault(int(label), str(name))
        return [self.unk_cls, *(id_to_name[label] for label in SCANNET200_LABELS[1:])]

    @override
    @cached_property
    def relabel(self) -> T.Relabel:
        """Transform remapping the raw segment ids to the 200 benchmark ids."""
        # Caches without `meta.json` predate the positional segment ids and store raw TSV ids.
        if not all(Path(meta_path).exists() for meta_path in self.cache_meta_paths):
            return T.Relabel(keys=DataKeys.SEGMENT, labels=SCANNET200_LABELS)

        name_to_idx = {name: idx for idx, name in enumerate(self._column_classes)}
        targets = {label: idx for idx, label in enumerate(SCANNET200_LABELS)}
        labels: Dict[int, int] = {}
        for name, label in zip(self.labels[self.label_name], self.labels[self.label_id]):
            if int(label) in targets:
                labels[name_to_idx[str(name)]] = targets[int(label)]
        return T.Relabel(keys=DataKeys.SEGMENT, labels=labels)
