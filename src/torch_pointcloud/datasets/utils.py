"""Download, archive extraction, and hash verification helpers for disk-cached datasets."""

import hashlib
import json
import shutil
import tarfile
import tempfile
import time
import warnings
import zipfile
from contextlib import contextmanager
from pathlib import Path
from ssl import SSLContext, create_default_context
from typing import Any, Callable, Dict, Iterator, Literal, Optional, Union
from urllib.error import ContentTooShortError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

from tqdm import tqdm

from torch_pointcloud.utils.types import PathLike

HashType = Literal["md5", "sha1", "sha256", "sha512"]
SUPPORTED_HASH_TYPES: Dict[HashType, Callable] = {
    "md5": hashlib.md5,
    "sha1": hashlib.sha1,
    "sha256": hashlib.sha256,
    "sha512": hashlib.sha512,
}

USER_AGENT = "torch_pointcloud"


def urltailname(url: str) -> str:
    """Get the name of the last segment of a URL.

    Args:
        url: The URL to get the basename from.

    Returns:
        The (decoded) name of the last segment of the URL.

    Examples:
        ```pycon
        >>> urltailname("https://example.com/file.zip")
        'file.zip'
        >>> urltailname("https://example.com/path/to/my%20file.zip")
        'my file.zip'

        ```
    """
    return unquote(urlparse(url).path.split("/")[-1])


def urlsize(
    url: str,
    *,
    timeout: Optional[float] = None,
    cafile: Optional[str] = None,
    capath: Optional[str] = None,
    cadefault: bool = False,
    context: Optional[SSLContext] = None,
) -> Optional[int]:
    """Get the size of a URL.

    Args:
        url: The URL to get the size of.
        timeout: Optional timeout in seconds for the request.
        cafile: Optional path to a CA file.
        capath: Optional path to a directory with CA certificates.
        cadefault: Whether to use the default CA store.
        context: Optional `SSLContext` for the request. Built from `cafile` / `capath` / `cadefault`
            when not provided.

    Returns:
        The size of the URL in bytes, or `None` if the response has no `content-length` header.

    Examples:
        ```pycon
        >>> urlsize("https://example.com/file.zip")  # doctest: +SKIP
        1024

        ```
    """
    if context is None and (cafile or capath or cadefault):
        context = create_default_context(cafile=cafile, capath=capath)
    req = Request(url, method="HEAD")
    with urlopen(req, timeout=timeout, context=context) as f:
        size = f.headers.get("content-length")
        return int(size) if size is not None else None


@contextmanager
def atomic_path(path: PathLike, suffix: str = ".tmp") -> Iterator[Path]:
    """Write a file or a directory inside a unique temporary directory, then move it to its final path.

    The temporary directory is a sibling of `path`, so the final move is a rename on the same filesystem: readers
    never see a partially written `path`, and concurrent writers of the same `path` never share a temporary. An
    existing file is replaced atomically, an existing directory is moved aside first and removed once the new one is
    in place. If the block raises, the temporary is removed and `path` is left untouched.

    Args:
        path: The final path of the file or directory.
        suffix: The suffix of the temporary directory name.

    Yields:
        The temporary path to write to. It does not exist yet: open it as a file or create it as a directory.

    Raises:
        OSError: If the temporary cannot be moved to `path`, unless a concurrent writer moved its own complete
            directory there first.

    Examples:
        ```pycon
        >>> with atomic_path("data/processed/meta.json") as tmp_path:  # doctest: +SKIP
        ...     tmp_path.write_text("{}")

        ```
    """
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f"{path.name}.", suffix=suffix) as tmp_dir:
        tmp_path = Path(tmp_dir, path.name)
        old_path = Path(tmp_dir, f"{path.name}.old")
        yield tmp_path
        if tmp_path.is_dir() and path.is_dir():
            try:
                path.replace(old_path)
            except FileNotFoundError:
                # A concurrent writer moved the old directory aside first
                pass
        try:
            tmp_path.replace(path)
        except OSError:
            # A concurrent writer moved its own directory to `path` first: its result stands.
            if not (tmp_path.is_dir() and path.is_dir()):
                if old_path.is_dir() and not path.exists():
                    old_path.replace(path)
                raise


def remove_stale_temporaries(directory: PathLike) -> None:
    """Remove the `*.tmp` directories that interrupted `atomic_path` writers left in a directory.

    Only entries last modified more than a day ago are removed, so the temporary of a writer that is still running
    is never touched.

    Args:
        directory: The directory holding the temporaries, next to their final paths.

    Examples:
        ```pycon
        >>> remove_stale_temporaries("data/processed/train")  # doctest: +SKIP

        ```
    """
    oldest_kept = time.time() - 24 * 3600
    for tmp_path in Path(directory).glob("*.tmp"):
        try:
            modified = tmp_path.lstat().st_mtime
        except FileNotFoundError:
            # A concurrent process removed it first
            continue

        if modified < oldest_kept and tmp_path.is_dir():
            shutil.rmtree(tmp_path, ignore_errors=True)


def check_terms_accepted(accept_terms: bool, name: str, terms_url: str) -> None:
    """Confirm the terms of use that gate a dataset's automatic download, asking on the terminal when not passed.

    Args:
        accept_terms: The `accept_terms` flag the dataset was built with. When false, the confirmation is asked
            interactively with `input`; a non-interactive session (closed or captured stdin) counts as a refusal.
        name: Dataset class name, for the prompt and the error message.
        terms_url: Where the terms of use are read and accepted.

    Raises:
        RuntimeError: If the terms are not accepted.

    Example:
        ```python
        from torch_pointcloud.datasets.utils import check_terms_accepted

        check_terms_accepted(True, "ScanObjectNN", "https://forms.gle/ZZRnnmaUdwfRucoy7")
        ```
    """
    if accept_terms:
        return

    message = (
        f"{name} is released under a terms-of-use agreement: {terms_url}. Read and accept it, then pass "
        "`accept_terms=True` to download the raw data, or download it by hand."
    )
    try:
        answer = input(f"{name} is released under a terms-of-use agreement: {terms_url}\nAccept the terms? [y/N] ")
    except (EOFError, OSError):
        raise RuntimeError(message) from None

    if answer.strip().lower() not in {"y", "yes"}:
        raise RuntimeError(message)


def download_url(
    url: str,
    file_path: PathLike = "",
    chunk_size: int = 1024 * 32,
    description: str = "Downloading",
    show_progress: bool = True,
    overwrite: Union[bool, Literal["incomplete"]] = False,
    timeout: float = 30.0,
    headers: Optional[Dict[str, str]] = None,
) -> str:
    """Download a file from a URL to a local path.

    Args:
        url: The URL to download the file from.
        file_path: The local path to save the file to (including the file name).
            If not provided, the file will be saved in the current working directory with the name taken from
            the URL.
        chunk_size: The size of the chunks to download in bytes.
        description: The description to display in the progress bar.
        show_progress: Whether to display a progress bar.
        overwrite: Whether to overwrite the file if it already exists. If `True`, the local file will be overwritten
            even if it already exists. If `'incomplete'`, the local file will be overwritten if it already exists and its
            size does not match the expected size (when the remote size is unknown or unreachable, the local file is
            kept). If `False`, the local file will not be overwritten if it already exists.
        timeout: Timeout in seconds passed to `urlopen`, covering the connection and each blocking read, so a
            stalled server raises instead of hanging forever.
        headers: Extra request headers, such as `{"Authorization": "Bearer <token>"}` for a gated file. They are sent
            to `url` only, not forwarded when the download is redirected, as to a content delivery network.

    Returns:
        The local path to the downloaded file.

    Raises:
        ContentTooShortError: If the connection closes before the announced `Content-Length` is received. Nothing is
            written to `file_path`.

    Examples:
        ```pycon
        >>> download_url("https://example.com/file.zip")  # doctest: +SKIP
        "file.zip"
        >>> download_url("https://example.com/my%20file.zip", "my_file.zip", show_progress=False)  # doctest: +SKIP
        "my_file.zip"

        ```
    """
    file_path = Path(file_path if file_path else urltailname(url))
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if file_path.exists() and not overwrite:
        return file_path.as_posix()

    if file_path.exists() and overwrite == "incomplete":
        try:
            expected_size = urlsize(url, timeout=timeout)
        except OSError:
            expected_size = None
        if expected_size is None or file_path.stat().st_size == expected_size:
            return file_path.as_posix()

    request = Request(url, headers={"User-Agent": USER_AGENT})
    for key, value in (headers or {}).items():
        request.add_unredirected_header(key, value)
    with atomic_path(file_path, suffix=".part") as part_path:
        with urlopen(request, timeout=timeout) as response, open(part_path, "wb") as fh:
            total = response.length
            written = 0
            with tqdm(
                total=total,
                desc=description,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                disable=not show_progress,
            ) as pbar:
                while chunk := response.read(chunk_size):
                    fh.write(chunk)
                    written += len(chunk)
                    pbar.update(len(chunk))
            # A connection closed before the end of the body ends the reads without an error.
            if total is not None and written != total:
                raise ContentTooShortError(
                    f"Incomplete download of {url!r}: received {written} of {total} bytes.",
                    (file_path.as_posix(), response.headers),
                )

    return file_path.as_posix()


def extract_zip(
    zip_path: PathLike,
    out_dir: PathLike,
    relative_to: PathLike = "",
    show_progress: bool = True,
    prefix: Optional[PathLike] = None,
) -> str:
    """Extract a zip file to a directory.

    Args:
        zip_path: The path to the zip file to extract.
        out_dir: The directory to extract the zip file to.
        relative_to: If provided, extract the zip file relative to this directory.
            This is useful when the zip file contains nested directories but
            you want to extract the files on a specific level
            (e.g. for a nested zip `A.zip` containing files under directory `A`,
            then you will get `A/A/*.png` when extracting, but setting `relative_to="A"`
            will extract the files to `A/*.png` only).
        show_progress: Whether to display a progress bar.
        prefix: If provided, only the members under this directory of the archive are extracted.

    Returns:
        The path to the extracted directory.

    Examples:
        ```pycon
        >>> extract_zip("A.zip", "A")  # doctest: +SKIP
        "A"

        ```
    """
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        members = zip_ref.namelist()
        if prefix is not None:
            members = [member for member in members if Path(member).is_relative_to(prefix)]
        for member in tqdm(members, total=len(members), desc="Extracting", disable=not show_progress):
            if member.endswith("/"):
                continue

            member_path = Path(member)
            if relative_to and member_path.is_relative_to(relative_to):
                member_path = member_path.relative_to(relative_to)

            dst_path = Path(out_dir, member_path).resolve()
            if not dst_path.is_relative_to(out_dir):
                continue

            dst_path.parent.mkdir(parents=True, exist_ok=True)

            with zip_ref.open(member) as source, open(dst_path, "wb") as dest:
                shutil.copyfileobj(source, dest)

    return out_dir.as_posix()


def extract_tar(
    tar_path: PathLike,
    dst_dir: PathLike,
    /,
    relative_to: PathLike = "",
    show_progress: bool = True,
) -> str:
    """Extract a tar file to a directory.

    Args:
        tar_path: The path to the tar file to extract.
        dst_dir: The directory to extract the tar file to.
        relative_to: If provided, extract the tar file relative to this directory.
        show_progress: Whether to display a progress bar.
    """
    dst_dir = Path(dst_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "r:gz") as tar_ref:
        members = tar_ref.getmembers()

        for member in tqdm(members, total=len(members), desc="Extracting", disable=not show_progress):
            if not member.isfile():
                continue

            member_path = Path(member.name)
            if relative_to and member_path.is_relative_to(relative_to):
                member_path = member_path.relative_to(relative_to)

            dst_path = Path(dst_dir, member_path).resolve()
            if not dst_path.is_relative_to(dst_dir):
                continue

            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with tar_ref.extractfile(member) as src, open(dst_path, "wb") as dst:  # type: ignore[union-attr]
                shutil.copyfileobj(src, dst)

    return dst_dir.as_posix()


def compute_hash(file_path: PathLike, hash_type: HashType = "md5") -> str:
    """Compute the hash of a file.

    Args:
        file_path: The path to the file to hash.
        hash_type: The type of hash to compute.

    Returns:
        The hex digest of the file's hash.

    Examples:
        ```pycon
        >>> compute_hash("file.zip")  # doctest: +SKIP
        '9473fdd0d880a43c21b7778d34872157'

        ```
    """
    file_hash = SUPPORTED_HASH_TYPES[hash_type]()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            file_hash.update(chunk)

    return str(file_hash.hexdigest())


def check_cache_meta(meta_path: PathLike, meta: Dict[str, Any]) -> None:
    """Validate a processed cache against the parameters it was built with.

    Compares the JSON metadata stored next to a processed cache with the metadata the current
    constructor parameters would produce, and raises a `RuntimeError` on mismatch so a stale cache
    is never silently served. A missing metadata file (legacy cache) is accepted as-is. The `complete`
    marker of an incomplete cache is not a parameter and is left out of the comparison.

    Args:
        meta_path: Path to the cache `meta.json` file.
        meta: The metadata the requested parameters would produce.

    Examples:
        ```pycon
        >>> check_cache_meta("data/ModelNet10/processed/train.meta.json", {"classes": ["chair"]})  # doctest: +SKIP

        ```
    """
    meta_path = Path(meta_path)
    if not meta_path.exists():
        return

    cached_meta = {"format_version": 1, **json.loads(meta_path.read_text())}
    cached_meta.pop("complete", None)
    if cached_meta != meta:
        raise RuntimeError(
            f"Processed cache at {meta_path.parent.as_posix()!r} was created with different parameters "
            f"(cached: {cached_meta}, requested: {meta}). Pass force_process=True to regenerate it."
        )


def write_cache_meta(meta_path: PathLike, meta: Dict[str, Any], complete: bool = True) -> None:
    """Stamp a processed cache with the parameters it was built with.

    The file is written through a temporary path and renamed, so it marks the cache complete only once every
    other file is in place.

    Args:
        meta_path: Path to the cache `meta.json` file.
        meta: The metadata of the parameters the cache was built with.
        complete: Whether the cache holds everything `meta` describes. False adds `"complete": false` to the stamp,
            for a cache that is being built or that skipped some of its samples.

    Examples:
        ```pycon
        >>> write_cache_meta("data/ModelNet10/processed/train.meta.json", {"format_version": 1})  # doctest: +SKIP

        ```
    """
    if not complete:
        meta = {**meta, "complete": False}

    with atomic_path(meta_path) as tmp_path:
        tmp_path.write_text(json.dumps(meta))


def is_cache_incomplete(meta_path: PathLike) -> bool:
    """Whether a processed cache is stamped as incomplete.

    Args:
        meta_path: Path to the cache `meta.json` file.

    Returns:
        True if the stamp exists and holds `"complete": false`. A cache without a stamp (legacy cache) is not
        reported as incomplete.

    Examples:
        ```pycon
        >>> is_cache_incomplete("data/ModelNet10/processed/train.meta.json")  # doctest: +SKIP
        False

        ```
    """
    meta_path = Path(meta_path)
    if not meta_path.exists():
        return False

    cached_meta: Dict[str, Any] = json.loads(meta_path.read_text())
    return cached_meta.get("complete", True) is False


# Adapted from https://github.com/Project-MONAI/MONAI/blob/df1ba5d1e6aa9a0a1744b7ae3ff37ca114cec7bb/monai/apps/utils.py
def is_hash_valid(file_path: PathLike, expected_hash: Optional[str] = None, hash_type: HashType = "md5") -> bool:
    """Check if the hash of a file matches the expected hash.

    Args:
        file_path: The path to the file to check the hash of.
        expected_hash: The expected hash of the file. When `None`, a `UserWarning` is emitted and the
            check passes without verifying the file.
        hash_type: The type of hash to use for the comparison. Prefer `sha256` for new datasets.

    Returns:
        True if the hash of the file matches the expected hash, False otherwise.

    Examples:
        ```pycon
        >>> is_hash_valid("file.zip", "f7f6b4e3a3e0f8e4e3e3e3e3e3e3", "md5")  # doctest: +SKIP
        False
        >>> is_hash_valid("file.zip", "f7f6b4e3a3e0f8e4e3e3e3e3e3e3", "sha256")  # doctest: +SKIP
        True

        ```
    """

    if expected_hash is None:
        warnings.warn(
            f"No checksum provided for {Path(file_path).as_posix()!r}; the file is not verified.",
            stacklevel=2,
        )
        return True
    if hash_type not in SUPPORTED_HASH_TYPES:
        return False

    try:
        return compute_hash(file_path, hash_type) == expected_hash
    except Exception:
        return False
