"""ModelNet10/40 shape classification datasets, including normal-resampled and HDF5 variants.

{{ paper("1406.5670") }}
"""

import shutil
import zipfile
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm
from typing_extensions import override

from torch_pointcloud.utils.conversion import ensure_options
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.io import load_off
from torch_pointcloud.utils.misc import parallel_map
from torch_pointcloud.utils.types import PathLike

from .pointcloud import PointCloudDataset
from .utils import (
    atomic_path,
    compute_hash,
    download_url,
    extract_tar,
    extract_zip,
    is_hash_valid,
)

MODELNET10_CLASSES = (
    "bathtub",
    "bed",
    "chair",
    "desk",
    "dresser",
    "monitor",
    "night_stand",
    "sofa",
    "table",
    "toilet",
)

MODELNET40_CLASSES = (
    "airplane",
    "bathtub",
    "bed",
    "bench",
    "bookshelf",
    "bottle",
    "bowl",
    "car",
    "chair",
    "cone",
    "cup",
    "curtain",
    "desk",
    "door",
    "dresser",
    "flower_pot",
    "glass_box",
    "guitar",
    "keyboard",
    "lamp",
    "laptop",
    "mantel",
    "monitor",
    "night_stand",
    "person",
    "piano",
    "plant",
    "radio",
    "range_hood",
    "sink",
    "sofa",
    "stairs",
    "stool",
    "table",
    "tent",
    "toilet",
    "tv_stand",
    "vase",
    "wardrobe",
    "xbox",
)


def load_modelnet_data(file_path: PathLike, target: int) -> Dict[str, Tensor]:
    r"""Load one ModelNet mesh from a raw OFF file.

    Args:
        file_path: Path to a raw `<class>/<split>/<model_id>.off` mesh.
        target: Label index of the shape.

    Returns:
        The mesh's `pos` $(N, 3)$ vertices, `face` $(F, 3)$ triangles and scalar `label`.
    """
    pos, face = load_off(file_path)
    return {
        DataKeys.POS: torch.from_numpy(pos).float(),
        DataKeys.FACE: torch.from_numpy(face).long(),
        DataKeys.LABEL: torch.tensor(target, dtype=torch.long),
    }


def load_modelnet_normal_resampled_data(file_path: PathLike, target: int) -> Dict[str, Tensor]:
    r"""Load one ModelNet shape from a raw normal-resampled `.txt` file.

    Args:
        file_path: Path to a raw `<class>/<model_id>.txt` shape.
        target: Label index of the shape.

    Returns:
        The shape's `pos` $(N, 3)$, `normal` $(N, 3)$ and scalar `label`.
    """
    data = np.loadtxt(file_path, delimiter=",").astype(np.float32)

    # NOTE: we could directly return the data in numpy-format but for consistency
    # we convert it to tensors so that it is ready to be used in transforms.
    return {
        DataKeys.POS: torch.from_numpy(data[:, :3]).float(),
        DataKeys.NORMAL: torch.from_numpy(data[:, 3:]).float(),
        DataKeys.LABEL: torch.tensor(target, dtype=torch.long),
    }


def is_archive_metadata(file_path: PathLike, raw_dir: PathLike) -> bool:
    """Whether a raw file is a macOS resource fork stored by the archive rather than a mesh.

    Args:
        file_path: Path to a file under `raw_dir`.
        raw_dir: The raw dataset directory.

    Returns:
        `True` for a file under a `__MACOSX` directory or named `._*`.
    """
    relative_path = Path(file_path).relative_to(raw_dir)
    return "__MACOSX" in relative_path.parts or relative_path.name.startswith("._")


def select_modelnet_classes(
    data: List[Dict[str, Tensor]], original_classes: Sequence[str], classes: Sequence[str]
) -> List[Dict[str, Tensor]]:
    """Keep the samples of some classes and relabel them.

    Args:
        data: Samples whose `label` indexes `original_classes`.
        original_classes: Class names the samples are labeled with.
        classes: Class names to keep.

    Returns:
        The samples of `classes`, in the same order, whose `label` indexes `classes`.
    """
    targets = {original_classes.index(name): target for target, name in enumerate(classes)}
    return [
        {**sample, DataKeys.LABEL: torch.tensor(targets[int(sample[DataKeys.LABEL])], dtype=torch.long)}
        for sample in data
        if int(sample[DataKeys.LABEL]) in targets
    ]


class _ModelNet(PointCloudDataset):
    data_url: str
    resource: str
    md5: str
    original_classes: Tuple[str, ...]

    def __init__(
        self,
        root: PathLike,
        *,
        train: bool = True,
        classes: Union[str, Sequence[str]] = "all",
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        download: bool = False,
        force_download: bool = False,
        force_process: bool = False,
        show_progress: bool = True,
        num_workers: Optional[int] = None,
    ) -> None:
        super().__init__(root)
        classes = (
            self.original_classes if classes == "all" else ensure_options(classes, self.original_classes, name="class")
        )
        self.train = train
        self._split = "train" if train else "test"
        self.classes = tuple(sorted(classes))
        self.transform = transform
        self.show_progress = show_progress

        if download or force_download:
            self.download(force=force_download)

        self.process(force=force_process, num_workers=num_workers, show_progress=show_progress)

        self.data = select_modelnet_classes(self._load_processed_data(), self.original_classes, self.classes)

    @property
    def class_to_idx(self) -> dict[str, int]:
        return {label: target for target, label in enumerate(self.classes)}

    @override
    def raw_files_exist(self) -> bool:
        # The archive is removed only after a completed extraction, so its presence marks a partial raw tree.
        if Path(self.raw_dir, self.resource).exists():
            return False

        raw_files = list(Path(self.raw_dir).rglob("*.off"))
        return len(raw_files) > 0

    @property
    @override
    def cache_meta(self) -> Dict[str, Any]:
        return {**super().cache_meta, "classes": list(self.original_classes)}

    @property
    @override
    def cache_meta_paths(self) -> List[str]:
        return [Path(self.processed_dir, f"{self._split}.meta.json").as_posix()]

    @override
    def processed_files_exist(self) -> bool:
        return Path(self.processed_dir, f"{self._split}.pt").exists()

    def download(self, force: bool = False) -> None:
        if self.raw_files_exist() and not force:
            return

        url = f"{self.data_url}/{self.resource}"
        resource_path = Path(self.raw_dir, self.resource)

        if (
            force
            or not resource_path.exists()
            or not is_hash_valid(resource_path, expected_hash=self.md5, hash_type="md5")
        ):
            download_url(url, resource_path, show_progress=self.show_progress, overwrite=True)

        if not is_hash_valid(resource_path, expected_hash=self.md5, hash_type="md5"):
            raise RuntimeError(
                f"File corrupted: MD5 hash mismatch for {resource_path.as_posix()!r} "
                f"(expected {self.md5}, got {compute_hash(resource_path)})."
            )

        extract_zip(resource_path, self.raw_dir, relative_to=resource_path.stem, show_progress=self.show_progress)

        # clean up files stored in the archive
        macosx_dir = Path(self.raw_dir, "__MACOSX")
        if macosx_dir.exists():
            shutil.rmtree(macosx_dir)

        # remove .DS_Store files
        for ds_store in Path(self.raw_dir).rglob(".DS_Store"):
            ds_store.unlink()

        # Remove the downloaded resource
        resource_path.unlink(missing_ok=True)

    def write_processed_files(self, num_workers: Optional[int] = None, show_progress: bool = True) -> bool:
        if not self.raw_files_exist():
            raise RuntimeError(
                f"Dataset not found at {self.raw_dir!r}. "
                f"You can download the raw dataset from {self.data_url!r}, "
                f"and extract it under {self.raw_dir!r}."
            )

        split_paths = Path(self.raw_dir).rglob(f"**/{self._split}/*.off")
        file_paths = sorted(path for path in split_paths if not is_archive_metadata(path, self.raw_dir))

        pbar = tqdm(file_paths, desc="Processing", disable=not show_progress)
        class_to_idx = {label: target for target, label in enumerate(self.original_classes)}
        func = partial(self._process_data, class_to_idx=class_to_idx)
        data_list = parallel_map(func, pbar, num_workers=num_workers)
        data_list = [data for data in data_list if data is not None]

        dst_path = Path(self.processed_dir, f"{self._split}.pt")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_path(dst_path) as tmp_path:
            torch.save(data_list, tmp_path)
        return True

    def _process_data(self, file_path: PathLike, class_to_idx: Dict[str, int]) -> Optional[Dict[str, Any]]:
        label = Path(file_path).parent.parent.name
        target = class_to_idx.get(label)
        if target is None:
            return None
        return load_modelnet_data(file_path, target)

    def _load_processed_data(self) -> List[Dict[str, Tensor]]:
        file_path = Path(self.processed_dir, f"{self._split}.pt")
        # Sample dicts are keyed by the DataKeys enum, which `weights_only=True` only unpickles when allowlisted.
        with torch.serialization.safe_globals([DataKeys]):
            return torch.load(file_path, weights_only=True)

    def __getitem__(self, index: int) -> Any:
        data = dict(self.data[index])
        if self.transform is not None:
            data = self.transform(data)
        return data

    def __len__(self) -> int:
        return len(self.data)


class ModelNet10(_ModelNet):
    """
    The ModelNet10 dataset as described in the paper
    [3D ShapeNets: A Deep Representation for Volumetric Shapes](https://people.csail.mit.edu/khosla/papers/cvpr2015_wu.pdf).

    You can download the official dataset from the [Princeton dedicated website](https://modelnet.cs.princeton.edu/).

    The ModelNet10 dataset consists of 10 classes, containing 3,991 training and 908 test examples.

    Args:
        root: Root directory where the dataset should be stored.
        train: If `True`, loads the training set, otherwise the test set.
        classes: The class names to include in the dataset. If `"all"`, all classes are included. The labels
            index the names in alphabetical order.
        transform: A function/transform that takes in a dictionary containing the data and returns a transformed version.
        download: If `True`, downloads the dataset from the internet and puts it in `root`.
        force_download: If `True`, forces to download the dataset from the internet, even if it is already downloaded.
        force_process: If `True`, forces to process the dataset, even if it is already processed.
        show_progress: If `True`, displays a progress bar of the download and processing.
        num_workers: The number of workers to use for parallel processing.

    Example:
        ```python
        from torch_pointcloud.datasets import ModelNet10

        train_dataset = ModelNet10(root="data", train=True, download=True)
        test_dataset = ModelNet10(root="data", train=False, download=True)
        ```
    """

    data_url = "https://3dvision.princeton.edu/projects/2014/3DShapeNets"
    resource = "ModelNet10.zip"
    md5 = "18f4c73879802c35aa6178f8e773a99e"

    original_classes = MODELNET10_CLASSES


class ModelNet40(_ModelNet):
    """
    The ModelNet40 dataset as described in the paper
    [3D ShapeNets: A Deep Representation for Volumetric Shapes](https://people.csail.mit.edu/khosla/papers/cvpr2015_wu.pdf).

    You can download the official dataset from the [Princeton dedicated website](https://modelnet.cs.princeton.edu/).

    The ModelNet40 dataset consists of 40 classes, containing 9,843 training and 2,468 test examples.

    Args:
        root: Root directory where the dataset should be stored.
        train: If `True`, loads the training set, otherwise the test set.
        classes: The class names to include in the dataset. If `"all"`, all classes are included. The labels
            index the names in alphabetical order.
        transform: A function/transform that takes in a dictionary containing the data and returns a transformed version.
        download: If `True`, downloads the dataset from the internet and puts it in `root`.
        force_download: If `True`, forces to download the dataset from the internet, even if it is already downloaded.
        force_process: If `True`, forces to process the dataset, even if it is already processed.
        show_progress: If `True`, displays a progress bar of the download and processing.
        num_workers: The number of workers to use for parallel processing.

    Example:
        ```python
        from torch_pointcloud.datasets import ModelNet40

        train_dataset = ModelNet40(root="data", train=True, download=True)
        test_dataset = ModelNet40(root="data", train=False, download=True)
        ```
    """

    data_url = "https://modelnet.cs.princeton.edu"
    resource = "ModelNet40.zip"
    md5 = "79bcee68fdf02f581938ba15f4cdca51"

    original_classes = MODELNET40_CLASSES


class ModelNetNormalResampled(PointCloudDataset):
    r"""The ModelNet shapes resampled to 10,000 surface points with normals, as described in the paper
    :arxiv: [PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space](https://arxiv.org/abs/1706.02413).

    Each shape from ModelNet10 / ModelNet40 (see `ModelNet10` and `ModelNet40` for the mesh datasets) is
    stored as a `.txt` file of 10,000 rows with six comma-separated columns: the $xyz$ coordinates
    (normalized to the unit sphere) followed by the surface normal. This is the standard input for the
    point-based classification benchmarks (PointNet++, PointMLP, Point-MAE, ...), which typically sample
    the first $1024$ points. The `variant` selects the 10-class or 40-class label set from the same
    resampled release.

    Args:
        root: Root directory where the dataset should be stored.
        variant: The label set to load, `"10"` (ModelNet10 classes) or `"40"` (ModelNet40 classes).
        train: If `True`, loads the training set, otherwise the test set.
        classes: The class names to include in the dataset. If `"all"`, all classes are included. The labels
            index the names in alphabetical order.
        transform: A function/transform that takes in a dictionary containing the data and returns a transformed version.
        download: If `True`, downloads the dataset from the internet and puts it in `root`.
        force_download: If `True`, forces to download the dataset from the internet, even if it is already downloaded.
        force_process: If `True`, forces to process the dataset, even if it is already processed.
        show_progress: If `True`, displays a progress bar of the download and processing.
        num_workers: The number of workers to use for parallel processing.

    Shape:
        - `pos`: $(10000, 3)$ unit-sphere coordinates.
        - `normal`: $(10000, 3)$ surface normals.
        - `label`: scalar class index.

    Example:
        ```python
        from torch_pointcloud.datasets import ModelNetNormalResampled

        train_dataset = ModelNetNormalResampled(root="data", variant="40", train=True, download=True)
        test_dataset = ModelNetNormalResampled(root="data", variant="40", train=False, download=True)
        ```
    """

    data_url: str = "https://huggingface.co/datasets/Pointcept/modelnet40_normal_resampled-compressed/resolve/main"
    resource: str = "modelnet40_normal_resampled.tar.gz"
    md5: str = "46ed374f8ef5f7504ec4870298772ac2"

    def __init__(
        self,
        root: PathLike,
        *,
        variant: Literal["10", "40"],
        train: bool = True,
        classes: Union[str, Sequence[str]] = "all",
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        download: bool = False,
        force_download: bool = False,
        force_process: bool = False,
        show_progress: bool = True,
        num_workers: Optional[int] = None,
    ) -> None:
        if variant not in ("10", "40"):
            raise ValueError(f"Invalid variant {variant!r} for {self.__class__.__name__}. Must be '10' or '40'.")

        super().__init__(root)
        self.variant = variant
        self.train = train
        self._split = "train" if train else "test"
        classes = (
            self.original_classes if classes == "all" else ensure_options(classes, self.original_classes, name="class")
        )
        self.classes = tuple(sorted(classes))
        self.transform = transform
        self.show_progress = show_progress

        if download or force_download:
            self.download(force=force_download)

        self.process(force=force_process, num_workers=num_workers, show_progress=show_progress)

        self.data = select_modelnet_classes(self._load_processed_data(), self.original_classes, self.classes)

    @property
    def original_classes(self) -> Tuple[str, ...]:
        """Class names of the variant, in the original release order."""
        return MODELNET10_CLASSES if self.variant == "10" else MODELNET40_CLASSES

    @property
    def class_to_idx(self) -> dict[str, int]:
        """Mapping from class name to label index."""
        return {label: target for target, label in enumerate(self.classes)}

    @override
    def raw_files_exist(self) -> bool:
        # The archive is removed only after a completed extraction, so its presence marks a partial raw tree.
        if Path(self.raw_dir, self.resource).exists():
            return False

        raw_files = list(Path(self.raw_dir).rglob("*.txt"))
        return len(raw_files) > 0

    @property
    @override
    def cache_meta(self) -> Dict[str, Any]:
        return {**super().cache_meta, "classes": list(self.original_classes)}

    @property
    @override
    def cache_meta_paths(self) -> List[str]:
        return [Path(self.processed_dir, f"modelnet{self.variant}_{self._split}.meta.json").as_posix()]

    @override
    def processed_files_exist(self) -> bool:
        return Path(self.processed_dir, f"modelnet{self.variant}_{self._split}.dat").exists()

    def download(self, force: bool = False) -> None:
        if self.raw_files_exist() and not force:
            return

        url = f"{self.data_url}/{self.resource}"
        resource_path = Path(self.raw_dir, self.resource)

        if (
            force
            or not resource_path.exists()
            or not is_hash_valid(resource_path, expected_hash=self.md5, hash_type="md5")
        ):
            download_url(url, resource_path, show_progress=self.show_progress, overwrite=True)

        if not is_hash_valid(resource_path, expected_hash=self.md5, hash_type="md5"):
            raise RuntimeError(
                f"File corrupted: MD5 hash mismatch for {resource_path.as_posix()!r} "
                f"(expected {self.md5}, got {compute_hash(resource_path)})."
            )

        archive_stem = resource_path.name.removesuffix(".tar.gz").removesuffix(".tgz").removesuffix(".tar")
        extract_tar(resource_path, self.raw_dir, relative_to=archive_stem, show_progress=self.show_progress)

        # Remove the downloaded resource
        resource_path.unlink(missing_ok=True)

    def write_processed_files(self, num_workers: Optional[int] = None, show_progress: bool = True) -> bool:
        if not self.raw_files_exist():
            raise RuntimeError(
                f"Dataset not found at {self.raw_dir!r}. "
                f"You can download the raw dataset from {self.data_url!r}, "
                f"and extract it under {self.raw_dir!r}."
            )

        split_path = Path(self.raw_dir, f"modelnet{self.variant}_{self._split}.txt")
        file_ids = split_path.read_text().splitlines()
        file_paths = [
            Path(self.raw_dir, "_".join(file_id.split("_")[:-1]), f"{file_id}.txt")  # fmt: skip
            for file_id in file_ids
        ]

        pbar = tqdm(file_paths, desc="Processing", disable=not show_progress)
        class_to_idx = {label: target for target, label in enumerate(self.original_classes)}
        func = partial(self._process_data, class_to_idx=class_to_idx)
        data_list = parallel_map(func, pbar, num_workers=num_workers)
        data_list = [data for data in data_list if data is not None]

        dst_path = Path(self.processed_dir, f"modelnet{self.variant}_{self._split}.dat")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_path(dst_path) as tmp_path:
            torch.save(data_list, tmp_path)
        return True

    def _process_data(self, file_path: PathLike, class_to_idx: Dict[str, int]) -> Optional[Dict[str, Any]]:
        label = Path(file_path).parent.name
        target = class_to_idx.get(label)
        if target is None:
            return None
        return load_modelnet_normal_resampled_data(file_path, target)

    def _load_processed_data(self) -> List[Dict[str, Any]]:
        file_path = Path(self.processed_dir, f"modelnet{self.variant}_{self._split}.dat")
        if not zipfile.is_zipfile(file_path):
            raise RuntimeError(
                f"Unreadable processed cache at {file_path.as_posix()!r}: it is not a `torch.save` zip archive. "
                "Pass force_process=True to regenerate it."
            )

        # Sample dicts are keyed by the DataKeys enum, which `weights_only=True` only unpickles when allowlisted.
        with torch.serialization.safe_globals([DataKeys]):
            return torch.load(file_path, weights_only=True)

    def __getitem__(self, index: int) -> Any:
        data = dict(self.data[index])

        if self.transform is not None:
            data = self.transform(data)

        return data

    def __len__(self) -> int:
        return len(self.data)


class ModelNet40Hdf5(PointCloudDataset):
    r"""The pre-sampled HDF5 version of ModelNet40 (`modelnet40_ply_hdf5_2048`), introduced with
    :arxiv: [PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation](https://arxiv.org/abs/1612.00593).

    Each ModelNet40 mesh is sampled to 2,048 surface points with normals, normalized to the unit
    sphere, and the pre-shuffled clouds are sharded into HDF5 files listed by `train_files.txt` /
    `test_files.txt` (9,840 train and 2,468 test clouds). This is the standard evaluation input for
    point-based classification benchmarks (DGCNN, PointMLP, PointNeXt, ...), which take the first
    $N$ points of each cloud rather than resampling.

    Each sample is a dict with the following keys:

    | Key      | Shape       | Dtype   | Description                       |
    | -------- | ----------- | ------- | --------------------------------- |
    | `pos`    | $(2048, 3)$ | float32 | Unit-sphere XYZ coordinates       |
    | `normal` | $(2048, 3)$ | float32 | Surface normals                   |
    | `label`  | scalar      | int64   | Index of the class in `classes`   |

    The HDF5 shards are used directly (no separate processed cache): `force_process` is accepted for
    contract parity and is a no-op.

    Args:
        root: Root directory where the dataset should be stored.
        train: If `True`, loads the training set, otherwise the test set.
        classes: The class names to include in the dataset. If `"all"`, all classes are included. The labels
            index the names in alphabetical order.
        transform: A function/transform that takes in a dictionary containing the data and returns a transformed version.
        download: If `True`, downloads the dataset from the internet and puts it in `root`.
        force_download: If `True`, forces to download the dataset from the internet, even if it is already downloaded.
        force_process: Accepted for contract parity; the HDF5 shards are used directly, so this is a no-op.
        show_progress: If `True`, displays a progress bar of the download and loading.

    Example:
        ```python
        from torch_pointcloud.datasets import ModelNet40Hdf5

        train_dataset = ModelNet40Hdf5(root="data", train=True, download=True)
        test_dataset = ModelNet40Hdf5(root="data", train=False, download=True)
        ```
    """

    data_url = "https://huggingface.co/datasets/Msun/modelnet40/resolve/main"
    resource = "modelnet40_ply_hdf5_2048.zip"
    md5 = "5ae9e37d1527ff1500e41a7e9e2d50e4"

    def __init__(
        self,
        root: PathLike,
        *,
        train: bool = True,
        classes: Union[str, Sequence[str]] = "all",
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        download: bool = False,
        force_download: bool = False,
        force_process: bool = False,
        show_progress: bool = True,
    ) -> None:
        classes = MODELNET40_CLASSES if classes == "all" else ensure_options(classes, MODELNET40_CLASSES, name="class")

        super().__init__(root)
        self.train = train
        self.classes = tuple(sorted(classes))
        self._split = "train" if train else "test"
        self.transform = transform
        self.show_progress = show_progress

        if download or force_download:
            self.download(force=force_download)

        self.load()

    @property
    def split_file(self) -> str:
        """Path to the raw file list of the split."""
        return Path(self.raw_dir, f"{self._split}_files.txt").as_posix()

    def _shard_paths(self) -> List[Path]:
        # The file lists carry the release's own directory prefix (`data/modelnet40_ply_hdf5_2048/...`);
        # only the shard basenames are meaningful once extracted under `raw/`.
        lines = Path(self.split_file).read_text().splitlines()
        return [Path(self.raw_dir, Path(line.strip()).name) for line in lines if line.strip()]

    @override
    def raw_files_exist(self) -> bool:
        # The archive is removed only after a completed extraction, so its presence marks a partial raw tree.
        if Path(self.raw_dir, self.resource).exists():
            return False

        if not Path(self.split_file).exists():
            return False
        return all(path.exists() for path in self._shard_paths())

    @override
    def processed_files_exist(self) -> bool:
        return self.raw_files_exist()

    def download(self, force: bool = False) -> None:
        if self.raw_files_exist() and not force:
            return

        url = f"{self.data_url}/{self.resource}"
        resource_path = Path(self.raw_dir, self.resource)

        if (
            force
            or not resource_path.exists()
            or not is_hash_valid(resource_path, expected_hash=self.md5, hash_type="md5")
        ):
            download_url(url, resource_path, show_progress=self.show_progress, overwrite=True)

        if not is_hash_valid(resource_path, expected_hash=self.md5, hash_type="md5"):
            raise RuntimeError(
                f"File corrupted: MD5 hash mismatch for {resource_path.as_posix()!r} "
                f"(expected {self.md5}, got {compute_hash(resource_path)})."
            )

        extract_zip(resource_path, self.raw_dir, relative_to=resource_path.stem, show_progress=self.show_progress)

        # Remove the downloaded resource
        resource_path.unlink(missing_ok=True)

    def load(self) -> None:
        if not self.raw_files_exist():
            raise RuntimeError(
                f"Dataset not found at {self.raw_dir!r}. "
                f"You can download the raw dataset from {self.data_url!r}, "
                f"and extract it under {self.raw_dir!r}."
            )

        pos_chunks: List[np.ndarray] = []
        normal_chunks: List[np.ndarray] = []
        label_chunks: List[np.ndarray] = []
        shard_paths = self._shard_paths()
        for shard_path in tqdm(shard_paths, total=len(shard_paths), desc="Loading", disable=not self.show_progress):
            with h5py.File(shard_path, "r") as f:
                pos_chunks.append(f["data"][:])
                normal_chunks.append(f["normal"][:])
                label_chunks.append(f["label"][:])

        self.pos = np.concatenate(pos_chunks, axis=0).astype(np.float32)
        self.normal = np.concatenate(normal_chunks, axis=0).astype(np.float32)
        labels = np.concatenate(label_chunks, axis=0).astype(np.int64)
        if labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels.squeeze(1)
        targets = np.array([self.classes.index(name) if name in self.classes else -1 for name in MODELNET40_CLASSES])
        labels = targets[labels]
        self.pos, self.normal, self.labels = self.pos[labels >= 0], self.normal[labels >= 0], labels[labels >= 0]

    @override
    def __getitem__(self, index: int) -> Dict[str, Any]:
        # Copies detach the returned tensors from the cached numpy arrays, so in-place user edits
        # cannot corrupt the dataset across epochs.
        data: Dict[str, Any] = {
            DataKeys.POS: torch.from_numpy(self.pos[index].copy()),
            DataKeys.NORMAL: torch.from_numpy(self.normal[index].copy()),
            DataKeys.LABEL: torch.tensor(int(self.labels[index]), dtype=torch.long),
        }
        if self.transform is not None:
            data = self.transform(data)
        return data

    @override
    def __len__(self) -> int:
        return len(self.labels)
