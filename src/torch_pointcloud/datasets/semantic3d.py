"""The Semantic3D dataset.

{{ paper("1704.03847") }}

:arxiv: [Semantic3D.net: A new Large-scale Point Cloud Classification Benchmark](https://arxiv.org/abs/1704.03847)
by Hackel, Savinov, Ladicky, Wegner, Schindler and Pollefeys (2017).

Each scene is distributed as a pair of plain-text files:

- `<scene>.txt` - one row per point with `x y z intensity r g b` (white-space
  separated, ASCII, no header). XYZ are float64 meters; intensity is float; RGB
  are `uint8` 0-255.
- `<scene>.labels` - one row per point with the integer class id ($0$ = unlabelled,
  $1$-$8$ = the eight benchmark classes). `.labels` is only present for the
  `reduced-8` and `training` splits.
"""

import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Sequence, Tuple, get_args
from urllib.parse import urljoin

import numpy as np
import torch
from torch import Tensor
from typing_extensions import override

from torch_pointcloud.utils.conversion import ensure_tuple
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import optional_import
from torch_pointcloud.utils.types import PathLike

from .pointcloud import PointCloudDataset
from .utils import atomic_path, check_terms_accepted, download_url

py7zr, _PY7ZR_AVAILABLE = optional_import("py7zr", url="https://github.com/miurahr/py7zr")

# 9 raw classes; class 0 ("unlabelled") is the standard ignored label.
Semantic3DClass = Literal[
    "unlabelled",
    "man-made_terrain",
    "natural_terrain",
    "high_vegetation",
    "low_vegetation",
    "buildings",
    "hard_scape",
    "scanning_artefacts",
    "cars",
]
SEMANTIC3D_CLASSES: Tuple[Semantic3DClass, ...] = get_args(Semantic3DClass)
SEMANTIC3D_IGNORE_IDX = 0  # 'unlabelled'

Semantic3DSplit = Literal["train", "test", "all"]


def load_semantic3d_data(path_txt: PathLike, /, path_labels: Optional[PathLike] = None) -> Dict[str, Tensor]:
    """Parse a Semantic3D `<scene>.txt` (and optional `<scene>.labels`) file pair.

    The `.txt` files are large ASCII (often 100M+ rows) - we use `np.loadtxt`
    which is slow but free of compiled dependencies. The `segment` key is only
    populated when `path_labels` is provided and exists (held-out test scenes
    receive no `segment` key).

    | Key         | Shape    | Dtype   |
    | ----------- | -------- | ------- |
    | `pos`       | $(N, 3)$ | float32 |
    | `intensity` | $(N, 1)$ | float32 |
    | `color`     | $(N, 3)$ | uint8   |
    | `segment`   | $(N,)$   | int64   |
    """
    arr = np.loadtxt(Path(path_txt).as_posix(), dtype=np.float64)
    pos = arr[:, 0:3].astype(np.float32, copy=True)
    intensity = arr[:, 3:4].astype(np.float32, copy=True)
    color = arr[:, 4:7].astype(np.uint8, copy=True)
    data: Dict[str, Tensor] = {
        DataKeys.POS: torch.from_numpy(pos),
        DataKeys.INTENSITY: torch.from_numpy(intensity),
        DataKeys.COLOR: torch.from_numpy(color),
    }

    if path_labels is not None and Path(path_labels).exists():
        segment = np.loadtxt(Path(path_labels).as_posix(), dtype=np.int64)
        data[DataKeys.SEGMENT] = torch.from_numpy(segment)

    return data


class Semantic3D(PointCloudDataset):
    """The Semantic3D dataset.

    Each sample is a single ASCII-text scene, returned as a dictionary:

    | Key         | Shape    | Dtype   | Meaning                                                                   |
    | ----------- | -------- | ------- | ------------------------------------------------------------------------- |
    | `pos`       | $(N, 3)$ | float32 | XYZ                                                                       |
    | `intensity` | $(N, 1)$ | float32 | LiDAR intensity                                                           |
    | `color`     | $(N, 3)$ | uint8   | RGB (0-255)                                                               |
    | `segment`   | $(N,)$   | int64   | Raw class id 0-8 (0 = `unlabelled`, ignored). Absent for held-out scenes. |
    | `name`      | str      |         | Source scene name                                                         |

    Args:
        root: Dataset root. Files are read from `<root>/Semantic3D/raw/<scene>.txt`.
        split: One of `"train"` / `"test"` / `"all"`. Defaults to `"train"`.
            `"test"` returns the four `reduced-8` benchmark scenes (without labels).
        scenes: Optional explicit list of scene names (without the `.txt` / `.labels`
            suffix). Overrides `split`.
        transform: Callable applied to each loaded sample dict at `__getitem__` time.
        download: Whether to download the requested scenes when they are missing.
        force_download: Whether to download and extract them again even when present.
        accept_terms: Confirm that you have accepted the Semantic3D licence (`terms_url`). When left `False`,
            `download` asks for the confirmation on the terminal, once in every process that triggers the download.
        show_progress: Whether to show the download progress bars.

    !!! note
        The data come from the benchmark site, [semantic3d.net](https://semantic3d.ethz.ch) (archived; the
        original links now ask for a login), which serves its scenes as 7z archives from an ETH mirror,
        https://share.phys.ethz.ch/~pf/semantic3d/data/ (`data_url`), under the CC BY-NC-SA 3.0 licence
        (`terms_url`). Accept it, then pass `download=True, accept_terms=True` (or answer the prompt;
        `download=True` alone asks on the terminal) to fetch the requested scenes and the labels of the training
        ones; reading the archives needs the optional `py7zr` package. Or place one `<scene>.txt` (and the matching
        `<scene>.labels` for training scenes) per scene under `<root>/Semantic3D/raw/` by hand.

    !!! warning
        Loading is done with `np.loadtxt`, which reads the (often 100M+-row) ASCII
        files into RAM in a single shot. Each scene needs ~5 GB of RAM to parse;
        consider extracting only the scenes you need for evaluation.
    """

    data_url: str = "https://share.phys.ethz.ch/~pf/semantic3d/data/"
    terms_url: str = "https://creativecommons.org/licenses/by-nc-sa/3.0/"
    labels_archive: str = "sem8_labels_training.7z"
    train_scenes: Tuple[str, ...] = (
        "bildstein_station1_xyz_intensity_rgb",
        "bildstein_station3_xyz_intensity_rgb",
        "bildstein_station5_xyz_intensity_rgb",
        "domfountain_station1_xyz_intensity_rgb",
        "domfountain_station2_xyz_intensity_rgb",
        "domfountain_station3_xyz_intensity_rgb",
        "neugasse_station1_xyz_intensity_rgb",
        "sg27_station1_intensity_rgb",
        "sg27_station2_intensity_rgb",
        "sg27_station4_intensity_rgb",
        "sg27_station5_intensity_rgb",
        "sg27_station9_intensity_rgb",
        "sg28_station4_intensity_rgb",
        "untermaederbrunnen_station1_xyz_intensity_rgb",
        "untermaederbrunnen_station3_xyz_intensity_rgb",
    )
    test_scenes: Tuple[str, ...] = (
        "MarketplaceFeldkirch_Station4_rgb_intensity-reduced",
        "sg27_station10_rgb_intensity-reduced",
        "sg28_Station2_rgb_intensity-reduced",
        "StGallenCathedral_station6_rgb_intensity-reduced",
    )

    def __init__(
        self,
        root: PathLike,
        *,
        split: Semantic3DSplit = "train",
        scenes: Optional[Sequence[str]] = None,
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        download: bool = False,
        force_download: bool = False,
        accept_terms: bool = False,
        show_progress: bool = True,
    ) -> None:
        super().__init__(root)
        self.split = split
        self.transform = transform
        self.accept_terms = accept_terms
        self.show_progress = show_progress

        if scenes is not None:
            self.scenes: Tuple[str, ...] = ensure_tuple(scenes)
        elif split == "train":
            self.scenes = self.train_scenes
        elif split == "test":
            self.scenes = self.test_scenes
        elif split == "all":
            self.scenes = self.train_scenes + self.test_scenes
        else:
            raise ValueError(f"Unknown split {split!r}. Expected one of: train, test, all.")

        self.txt_paths: Tuple[Path, ...] = tuple(Path(self.raw_dir, f"{s}.txt") for s in self.scenes)
        if download or force_download:
            self.download(force=force_download)
        self.label_paths: Tuple[Optional[Path], ...] = tuple(
            (Path(self.raw_dir, f"{s}.labels") if Path(self.raw_dir, f"{s}.labels").exists() else None)
            for s in self.scenes
        )
        for txt in self.txt_paths:
            if not txt.exists():
                raise FileNotFoundError(
                    f"Dataset not found: expected Semantic3D scene at {txt.as_posix()}; pass `download=True` "
                    f"(the data are released under {self.terms_url}) or place the `.txt` / `.labels` files under "
                    f"{self.raw_dir!r}."
                )

    @override
    def raw_files_exist(self) -> bool:
        return all(p.exists() for p in self.txt_paths)

    @classmethod
    def archive_url(cls, scene: str) -> str:
        """URL of the 7z archive holding `<scene>.txt` on the benchmark's mirror.

        Args:
            scene: A training or reduced-8 test scene name.

        Raises:
            ValueError: If the scene is not one the mirror serves.
        """
        if scene in cls.train_scenes:
            return urljoin(cls.data_url, f"point-clouds/training1/{scene}.7z")
        if scene in cls.test_scenes:
            return urljoin(cls.data_url, f"point-clouds/testing2/{scene}.txt.7z")
        raise ValueError(
            f"Unknown Semantic3D scene {scene!r}: the mirror at {cls.data_url} serves the training and reduced-8 scenes."
        )

    def download(self, force: bool = False) -> None:
        """Fetch the requested scenes, and the labels of the training ones, from the benchmark's mirror.

        Every scene is a 7z archive holding its `.txt`, read with the optional `py7zr` package; the training labels
        come in one archive, of which only the requested scenes are extracted. Reduced-8 test scenes have no labels.

        Args:
            force: Download and extract the scenes again even when their files are present.

        Raises:
            RuntimeError: If the licence is not accepted.
            ImportError: If `py7zr` is not installed.
        """
        raw_dir = Path(self.raw_dir)
        missing_labels = [
            scene
            for scene in self.scenes
            if scene in self.train_scenes and (force or not Path(raw_dir, f"{scene}.labels").exists())
        ]
        if self.raw_files_exist() and not missing_labels and not force:
            return

        check_terms_accepted(self.accept_terms, type(self).__name__, self.terms_url)
        raw_dir.mkdir(parents=True, exist_ok=True)
        overwrite: Literal[True, "incomplete"] = True if force else "incomplete"

        for scene, txt in zip(self.scenes, self.txt_paths):
            if txt.exists() and not force:
                continue
            archive = raw_dir / f"{scene}.7z"
            download_url(
                self.archive_url(scene),
                archive,
                description=f"Downloading {scene}",
                show_progress=self.show_progress,
                overwrite=overwrite,
            )
            with atomic_path(txt) as tmp_path, py7zr.SevenZipFile(archive, mode="r") as reader:
                # The archive of `neugasse_station1` names its file `station1_xyz_intensity_rgb.txt`.
                reader.extractall(path=tmp_path.parent)
                Path(tmp_path.parent, reader.getnames()[0]).rename(tmp_path)

        if missing_labels:
            archive = raw_dir / self.labels_archive
            download_url(
                urljoin(self.data_url, self.labels_archive),
                archive,
                description=f"Downloading {self.labels_archive}",
                show_progress=self.show_progress,
                overwrite=overwrite,
            )
            with tempfile.TemporaryDirectory(dir=raw_dir) as tmp_dir, py7zr.SevenZipFile(archive, mode="r") as reader:
                reader.extract(path=tmp_dir, targets=[f"{scene}.labels" for scene in missing_labels])
                for scene in missing_labels:
                    Path(tmp_dir, f"{scene}.labels").replace(raw_dir / f"{scene}.labels")

    def __len__(self) -> int:
        return len(self.scenes)

    @override
    def __getitem__(self, index: int) -> Dict[str, Any]:
        txt = self.txt_paths[index]
        lbl = self.label_paths[index]
        data: Dict[str, Any] = load_semantic3d_data(txt, lbl)
        data[DataKeys.NAME] = self.scenes[index]
        if self.transform is not None:
            data = self.transform(data)
        return data

    def extra_repr(self) -> str:
        return f"split={self.split!r}, scenes={list(self.scenes)}"
