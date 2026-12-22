"""The Objaverse-General open-vocabulary part segmentation benchmark.

{{ paper("2411.13550") }}

:arxiv: [Find Any Part in 3D](https://arxiv.org/abs/2411.13550) by Ziqi Ma, Yisong Yue, Georgia Gkioxari.

Human-annotated parts of Objaverse objects, 5000 points each with color and normal, every object with its own list of
part names: Objaverse-General holds 100 objects of 100 categories (350 parts), ShapeNetPart-V2 32 objects of the 16
ShapeNetPart categories sourced from Objaverse.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, get_args
from urllib.request import Request, urlopen

import numpy as np
import torch
from typing_extensions import override

from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.hub import HF_ENDPOINT
from torch_pointcloud.utils.io import load_pcd
from torch_pointcloud.utils.types import PathLike

from .pointcloud import PointCloudDataset
from .utils import USER_AGENT, download_url

ObjaverseGeneralSubset = Literal["general", "shapenetpart"]


def load_objaverse_general_data(path: PathLike, /) -> Dict[str, Any]:
    r"""Read one object of the Objaverse-General release: `points5000.pcd`, `labels.npy` and `label_map.json`.

    | Key             | Shape    | Dtype     |
    | --------------- | -------- | --------- |
    | `pos`           | $(N, 3)$ | float32   |
    | `normal`        | $(N, 3)$ | float32   |
    | `color`         | $(N, 3)$ | uint8     |
    | `segment`       | $(N,)$   | int64     |
    | `category_name` | str      |           |
    | `part_name`     | list     | str       |

    Args:
        path: Path to an object directory, named `<category>_<objaverse uid>`.

    Returns:
        The object, keyed by `DataKeys`. `segment` is 0 for an unlabelled point and $k$ for the part
        `part_name[k - 1]`; `category_name` is the category of the directory name, underscores read as spaces.
    """
    path = Path(path)
    points = load_pcd(path / "points5000.pcd")
    rgb = points["rgb"].view(np.uint32)
    color = np.stack([(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255], axis=1).astype(np.uint8)
    with open(path / "label_map.json") as f:
        label_map: Dict[str, str] = json.load(f)
    return {
        DataKeys.POS: torch.from_numpy(np.stack([points["x"], points["y"], points["z"]], axis=1)),
        DataKeys.NORMAL: torch.from_numpy(
            np.stack([points["normal_x"], points["normal_y"], points["normal_z"]], axis=1)
        ),
        DataKeys.COLOR: torch.from_numpy(color),
        DataKeys.SEGMENT: torch.from_numpy(np.load(path / "labels.npy").astype(np.int64)),
        DataKeys.CATEGORY_NAME: " ".join(path.name.split("_")[:-1]),
        DataKeys.PART_NAME: [label_map[str(k)] for k in range(1, len(label_map) + 1)],
    }


class ObjaverseGeneral(PointCloudDataset):
    r"""The Objaverse-General and ShapeNetPart-V2 benchmarks of open-vocabulary part segmentation.

    Each sample is one object in the Y-up frame of Objaverse, returned as a dictionary:

    | Key             | Shape    | Dtype   | Meaning                                                  |
    | --------------- | -------- | ------- | -------------------------------------------------------- |
    | `pos`           | $(N, 3)$ | float32 | Positions, $N = 5000$                                    |
    | `normal`        | $(N, 3)$ | float32 | Surface normals                                          |
    | `color`         | $(N, 3)$ | uint8   | RGB                                                      |
    | `segment`       | $(N,)$   | int64   | 0 for an unlabelled point, $k$ for `part_name[k - 1]`   |
    | `category_name` | str      |         | Object category, e.g. `"basketball backboard"`          |
    | `part_name`     | list     | str     | The names of the $K$ parts of this object               |
    | `name`          | str      |         | Object directory, `<category>_<objaverse uid>`           |

    There is no fixed class list: every object brings its own part names, so a model is scored per object against
    the parts of that object.

    Args:
        root: Dataset root. Objects are read from `<root>/ObjaverseGeneral/raw/objaverse-general/<object>/` (or
            `objaverse-shapenetpart/`), the layout of the Hub repository.
        subset: `"general"` for Objaverse-General (100 objects, the default) or `"shapenetpart"` for ShapeNetPart-V2
            (32 objects).
        transform: Callable applied to each loaded sample dict at `__getitem__` time.
        download: Whether to download the objects of `subset` from the Hub (MIT).
        force_download: Whether to download the files again when they exist.
        show_progress: Whether to display download progress bars.

    Example:
        ```{.python notest}
        from torch_pointcloud.datasets import ObjaverseGeneral

        dataset = ObjaverseGeneral(root="data", download=True)
        sample = dataset[0]
        sample["category_name"], sample["part_name"]  # ('apple', ['stem', 'apple fruit'])
        ```
    """

    repo_id: str = "ziqima/Objaverse-General-Find3D"
    data_url: str = f"{HF_ENDPOINT}/datasets/{repo_id}"
    revision: str = "6a6e9c4641e038ef67013bcc5c50d5108472c201"
    object_files: Tuple[str, ...] = ("points5000.pcd", "labels.npy", "label_map.json")

    def __init__(
        self,
        root: PathLike,
        *,
        subset: ObjaverseGeneralSubset = "general",
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        download: bool = False,
        force_download: bool = False,
        show_progress: bool = True,
    ) -> None:
        if subset not in get_args(ObjaverseGeneralSubset):
            raise ValueError(f"Invalid subset {subset!r}; expected one of {get_args(ObjaverseGeneralSubset)}.")

        super().__init__(root)
        self.subset = subset
        self.transform = transform
        self.show_progress = show_progress

        if download or force_download:
            self.download(force=force_download)

        if not self.raw_files_exist():
            raise FileNotFoundError(
                f"Dataset not found: expected the objects under {self.subset_dir!r}. Pass `download=True` or "
                f"download them from {self.data_url!r}."
            )

        self.objects: Tuple[str, ...] = tuple(sorted(p.name for p in Path(self.subset_dir).iterdir() if p.is_dir()))

    @property
    def subset_dir(self) -> str:
        """Directory holding one sub-directory per object of the subset."""
        return Path(self.raw_dir, f"objaverse-{self.subset}").as_posix()

    @override
    def raw_files_exist(self) -> bool:
        objects = [p for p in Path(self.subset_dir).glob("*") if p.is_dir()]
        return bool(objects) and all((p / file).is_file() for p in objects for file in self.object_files)

    def download(self, force: bool = False) -> None:
        """Download the three files of every object of the subset from the Hub.

        Args:
            force: Whether to download the files again when they exist.
        """
        directory = Path(self.subset_dir).name
        request = Request(
            f"{HF_ENDPOINT}/api/datasets/{self.repo_id}/tree/{self.revision}/{directory}",
            headers={"User-Agent": USER_AGENT},
        )
        with urlopen(request, timeout=30.0) as response:
            entries: List[Dict[str, Any]] = json.load(response)
        objects = sorted(Path(entry["path"]).name for entry in entries if entry["type"] == "directory")
        # Every object directory exists before the first file is fetched, so an interrupted download leaves empty
        # directories that `raw_files_exist` rejects instead of a smaller benchmark.
        for name in objects:
            Path(self.subset_dir, name).mkdir(parents=True, exist_ok=True)
        for name in objects:
            for file in self.object_files:
                download_url(
                    f"{self.data_url}/resolve/{self.revision}/{directory}/{name}/{file}",
                    Path(self.subset_dir, name, file),
                    description=f"Downloading {name}/{file}",
                    show_progress=self.show_progress,
                    overwrite=True if force else "incomplete",
                )

    def __len__(self) -> int:
        return len(self.objects)

    @override
    def __getitem__(self, index: int) -> Dict[str, Any]:
        data = load_objaverse_general_data(Path(self.subset_dir, self.objects[index]))
        data[DataKeys.NAME] = self.objects[index]
        if self.transform is not None:
            data = self.transform(data)
        return data

    def extra_repr(self) -> str:
        return f"subset={self.subset!r}"
