"""Random geometric and color augmentations."""

import math
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from torch_pointcloud.utils.conversion import ensure_tuple, ensure_tuple_size
from torch_pointcloud.utils.random import Randomizable, generator_device
from torch_pointcloud.utils.types import KeyCollection

from .base import DictTransform
from .geometry import _cast_like, _compose_motion, rotate_vectors, rotation_matrix

__all__ = [
    "RandomColorAutoContrast",
    "RandomColorDrop",
    "RandomColorGrayScale",
    "RandomColorJitter",
    "RandomColorShift",
    "RandomElasticDistortion",
    "RandomFlip",
    "RandomJitter",
    "RandomLinearJitter",
    "RandomPairRotate",
    "RandomRotate",
    "RandomRotateChoice",
    "RandomScale",
    "RandomTranslate",
]


def rotate_boxes(boxes: Tensor, rotation: Tensor, angle: float) -> Tensor:
    r"""Rotate oriented 3D boxes about the up axis.

    Box centers are rotated by `rotation` (`centers @ rotation.transpose(-1, -2)`) and the heading is
    incremented by `angle`, so a counterclockwise rotation about $+z$ keeps the counterclockwise heading
    aligned with the jointly rotated points. Sizes are unchanged. Boxes with a planar velocity $(v_x, v_y)$ in
    columns $7{:}9$ have it rotated in the plane; further columns are kept as they are.

    Args:
        boxes: Box tensor of shape $(K, 7)$ as $[c_x, c_y, c_z, d_x, d_y, d_z, \theta]$, or $(K, 7 + C)$.
        rotation: A $3 \times 3$ rotation matrix rotating by `angle` counterclockwise about the $z$ axis.
        angle: Rotation angle in **radians**, added to the heading.

    Returns:
        The rotated box tensor, same shape as `boxes`.
    """
    boxes = boxes.clone()
    rotation = rotation.to(boxes)
    boxes[:, 0:3] = boxes[:, 0:3] @ rotation.transpose(-1, -2)
    boxes[:, 6] = boxes[:, 6] + angle
    if boxes.shape[1] >= 9:
        boxes[:, 7:9] = boxes[:, 7:9] @ rotation[:2, :2].transpose(-1, -2)
    return boxes


class RandomRotate(DictTransform, Randomizable):
    r"""Rotate one or more keys (and optionally oriented boxes) by a uniformly random angle around an axis.

    Sampling is done once per call: every listed key and the optional box get the same rotation. Each key is a
    $(\ldots, 3)$ field or a packed $(N, 3G)$ field of tiled 3D offsets (e.g. vote offsets). Pair
    `keys=("pos", "normal")` to keep positions and normals consistent, or pass `box_key` to also rotate a
    $(K, 7)$ oriented-box tensor (centers rotated, heading incremented). Box headings are counterclockwise
    yaw about the up axis, so `box_key` requires `axis=2`.

    === "Object"

        ![RandomRotate on an object](../../assets/transforms/random_rotate.png)

    === "Scene"

        ![RandomRotate on a room](../../assets/transforms/random_rotate_scene.png)

    === "Per axis"

        ![RandomRotate around each axis on an object](../../assets/transforms/rotate_axes.png)

    See Also:
        `torch_pointcloud.transforms.functional.rotate_vectors`,
        `torch_pointcloud.transforms.functional.rotate_boxes`,
        `torch_pointcloud.transforms.functional.rotation_matrix`

    Args:
        keys: Keys to rotate. Each must be a $(\ldots, 3)$ or $(N, 3G)$ vector field.
        angle_range: Min and max rotation angle, in **degrees**.
        axis: Axis index to rotate around (0=X, 1=Y, 2=Z).
        p: Probability of applying the transform.
        box_key: Optional key of a $(K, 7)$ oriented-box tensor to rotate jointly (requires `axis=2`); a
            $(K, 9)$ tensor carries a planar velocity in its last two columns, rotated with the boxes.
        center: Point the rotation is about: `"origin"`, `"bbox"` (the midrange of the first key),
            `"centroid"` (its mean) or an explicit $(x, y, z)$.
        vector_keys: Direction fields (normals) rotated without the recentering, whatever `center` is.
        dst_keys: Where to store the rotated tensors. Defaults to `keys` (in-place).
        dst_box_key: Where to store the rotated boxes. Defaults to `box_key` (in-place).
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
        dst_transform_key: Key of the $(4, 4)$ transform that records the motion, from the old positions to the new
            ones; a transform already under that key is composed with it. When the source of a registration pair
            moves, use another key than its source-to-reference `transform`. `None` (the default) records nothing.
    """

    def __init__(
        self,
        keys: KeyCollection,
        angle_range: Tuple[float, float] = (-180.0, 180.0),
        axis: int = 2,
        p: float = 1.0,
        box_key: Optional[str] = None,
        center: Union[str, Sequence[float]] = "origin",
        vector_keys: Optional[KeyCollection] = None,
        dst_keys: Optional[KeyCollection] = None,
        dst_box_key: Optional[str] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
        dst_transform_key: Optional[str] = None,
    ) -> None:
        if box_key is not None and axis != 2:
            raise ValueError(f"box_key rotation is only defined about the up axis (axis=2), got axis={axis}.")

        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")
        if isinstance(center, str) and center not in ("origin", "bbox", "centroid"):
            raise ValueError(f"center must be 'origin', 'bbox', 'centroid' or a 3-vector; got {center!r}.")

        super().__init__(keys, allow_missing_keys)
        self.angle_range = angle_range
        self.axis = axis
        self.p = p
        self.box_key = box_key
        self.center = center if isinstance(center, str) else torch.as_tensor(center, dtype=torch.float32)
        self.vector_keys = ensure_tuple(vector_keys) if vector_keys is not None else ()
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.dst_box_key = dst_box_key or box_key
        self.dst_transform_key = dst_transform_key
        self.set_random_state(seed)

    def _center(self, data: Dict[str, Any]) -> Optional[Tensor]:
        r"""The rotation center as a $(3,)$ tensor, or `None` for the origin."""
        if isinstance(self.center, Tensor):
            return self.center
        if self.center == "origin":
            return None

        first = next(iter(self.iter_keys(data)), None)
        if first is None:
            return None

        pos = data[first].reshape(-1, 3)
        if pos.shape[0] == 0:
            return None
        if self.center == "bbox":
            return (pos.min(dim=0).values + pos.max(dim=0).values) / 2
        return pos.mean(dim=0)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if self.dst_transform_key is not None:
            data.setdefault(self.dst_transform_key, torch.eye(4))
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        lo, hi = self.angle_range
        angle = math.radians(torch.empty(1).uniform_(lo, hi, generator=self.R).item())
        rotation = rotation_matrix(angle, self.axis)
        center = self._center(data)
        box_key = self.box_key
        if box_key not in data and self.allow_missing_keys:
            box_key = None

        if box_key is not None:
            assert self.dst_box_key is not None
            boxes = data[box_key]
            if center is not None:
                boxes = boxes.clone()
                boxes[:, 0:3] = boxes[:, 0:3] - center.to(boxes)
            boxes = rotate_boxes(boxes, rotation, angle)
            if center is not None:
                boxes[:, 0:3] = boxes[:, 0:3] + center.to(boxes)
            data[self.dst_box_key] = boxes

        for key, dst_key in self.iter_keys(data, self.dst_keys):
            value = data[key]
            if center is not None:
                shift = _cast_like(center, value).repeat(value.shape[-1] // 3)
                data[dst_key] = rotate_vectors(value - shift, rotation) + shift
            else:
                data[dst_key] = rotate_vectors(value, rotation)

        for key in self.vector_keys:
            if key not in data and self.allow_missing_keys:
                continue

            data[key] = rotate_vectors(data[key], rotation)
        if self.dst_transform_key is not None:
            offset = torch.zeros(3) if center is None else center.cpu() - rotation @ center.cpu().to(rotation)
            data[self.dst_transform_key] = _compose_motion(data[self.dst_transform_key], rotation, offset)
        return data


def scale_boxes(boxes: Tensor, scale: Union[float, Tensor]) -> Tensor:
    r"""Scale oriented 3D boxes by an isotropic factor.

    Both centers and extents (columns $0$ to $6$) are multiplied by `scale`, and so is a planar velocity
    $(v_x, v_y)$ in columns $7{:}9$. Heading and further columns are unchanged.

    Args:
        boxes: Box tensor of shape $(K, 7)$ or $(K, 7 + C)$.
        scale: Isotropic scalar factor applied to centers, sizes and velocity.

    Returns:
        The scaled box tensor, same shape as `boxes`.
    """
    boxes = boxes.clone()
    factor = scale.to(boxes) if isinstance(scale, Tensor) else scale
    boxes[:, 0:6] = boxes[:, 0:6] * factor
    if boxes.shape[1] >= 9:
        boxes[:, 7:9] = boxes[:, 7:9] * factor
    return boxes


class RandomScale(DictTransform, Randomizable):
    """Scale one or more keys (and optionally oriented boxes) by a uniformly random factor.

    Sampling is done once per call: every listed key and the optional box are scaled by the same factor (or
    per-axis factor vector when `anisotropic=True`). Pass `box_key` to also scale a $(K, 7)$ oriented-box
    tensor (centers and sizes). An oriented box has no per-axis scale, so `box_key` is incompatible with
    `anisotropic=True`.

    List only point-like keys. Do not list direction vectors such as `normal`: a scaled normal is no
    longer unit length, while a true surface normal is unchanged by an isotropic scale (and an
    anisotropic scale would require the inverse-transpose rule). Simply omit normal keys.

    === "Object"

        ![RandomScale on an object](../../assets/transforms/random_scale.png)

    === "Scene"

        ![RandomScale on a room](../../assets/transforms/random_scale_scene.png)

    See Also:
        `torch_pointcloud.transforms.functional.scale_boxes`

    Args:
        keys: Keys to scale. Point-like keys only; do not list direction vectors such as `normal`.
        scale_range: Min and max scaling factor.
        anisotropic: If `True`, sample a separate scale per axis of the last dim (incompatible with `box_key`).
        axes: Channels of the last dim that receive the factor, the others keep their values; `None` scales
            them all (incompatible with `anisotropic` and `box_key`).
        p: Probability of applying the transform.
        box_key: Optional key of a $(K, 7)$ oriented-box tensor to scale jointly; a $(K, 9)$ tensor carries a
            planar velocity in its last two columns, scaled with the boxes.
        dst_keys: Where to store the scaled tensors.
        dst_box_key: Where to store the scaled boxes. Defaults to `box_key` (in-place).
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
    """

    def __init__(
        self,
        keys: KeyCollection,
        scale_range: Tuple[float, float] = (0.8, 1.25),
        anisotropic: bool = False,
        axes: Optional[Sequence[int]] = None,
        p: float = 1.0,
        box_key: Optional[str] = None,
        dst_keys: Optional[KeyCollection] = None,
        dst_box_key: Optional[str] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if anisotropic and box_key is not None:
            raise ValueError("box_key cannot be scaled anisotropically (an oriented box has no per-axis scale).")

        if axes is not None and (anisotropic or box_key is not None):
            raise ValueError(
                "`axes` scales a subset of the channels with one factor: incompatible with `anisotropic` and `box_key`."
            )

        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        super().__init__(keys, allow_missing_keys)
        self.scale_range = scale_range
        self.anisotropic = anisotropic
        self.axes = None if axes is None else tuple(axes)
        self.p = p
        self.box_key = box_key
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.dst_box_key = dst_box_key or box_key
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        lo, hi = self.scale_range
        box_key = self.box_key
        if box_key not in data and self.allow_missing_keys:
            box_key = None
        first_key = next(iter(self.iter_keys(data)), None)
        if first_key is None and box_key is None:
            return data

        if self.anisotropic and first_key is not None:
            scale = torch.empty(data[first_key].shape[-1]).uniform_(lo, hi, generator=self.R)
        else:
            scale = torch.empty(1).uniform_(lo, hi, generator=self.R)
        if box_key is not None:
            assert self.dst_box_key is not None
            data[self.dst_box_key] = scale_boxes(data[box_key], scale.to(data[box_key]))
        for key, dst_key in self.iter_keys(data, self.dst_keys):
            x = data[key]
            if self.anisotropic and x.shape[-1] != scale.numel():
                raise ValueError(
                    f"RandomScale(anisotropic=True) draws one factor per channel of the first key "
                    f"({scale.numel()}); key '{key}' has {x.shape[-1]} channels."
                )

            factor = _cast_like(scale, x)
            if self.axes is not None:
                factor = torch.ones(x.shape[-1], dtype=factor.dtype, device=x.device).index_fill(
                    0, torch.tensor(self.axes, device=x.device), factor.squeeze()
                )

            data[dst_key] = x * factor
        return data


class RandomLinearJitter(DictTransform, Randomizable):
    r"""Multiply one or more keys by a random linear map close to the identity.

    Sampling is done once per call: every listed key is multiplied on the right by the same $3 \times 3$ matrix
    $M = I + E$, where every entry of $E$ is drawn from $\mathcal{N}(0, \sigma^2)$, i.e. a small random anisotropic
    scale and shear. The map is linear, so it acts about the origin: center the positions first.

    List only point-like keys. Do not list direction vectors such as `normal`, which a non-orthogonal map does not
    keep unit length.

    Args:
        keys: Keys to transform, shape $(N, 3)$.
        sigma: Standard deviation $\sigma$ of the perturbation of each matrix entry.
        p: Probability of applying the transform.
        dst_keys: Where to store the transformed tensors. Defaults to `keys` (in-place).
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.

    Example:
        ```pycon
        >>> import torch_pointcloud.transforms as T
        >>> out = T.RandomLinearJitter(keys="pos", sigma=0.1, seed=0)({"pos": torch.eye(3)})
        >>> out["pos"].shape
        torch.Size([3, 3])

        ```
    """

    def __init__(
        self,
        keys: KeyCollection,
        sigma: float,
        p: float = 1.0,
        dst_keys: Optional[KeyCollection] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        super().__init__(keys, allow_missing_keys)
        self.sigma = sigma
        self.p = p
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        matrix = torch.eye(3) + torch.randn(3, 3, generator=self.R) * self.sigma
        for key, dst_key in self.iter_keys(data, self.dst_keys):
            x = data[key]
            key_matrix = _cast_like(matrix, x)
            data[dst_key] = x.to(key_matrix.dtype) @ key_matrix
        return data


def flip_boxes(boxes: Tensor, axis: int) -> Tensor:
    r"""Flip oriented 3D boxes along a spatial axis.

    Boxes are stored as $(K, 7)$ rows $[c_x, c_y, c_z, d_x, d_y, d_z, \theta]$ with full extents and heading
    in radians counterclockwise about $+z$ from $+x$. A flip negates the center component along `axis`. A
    flip along `axis` $0$ (the $yz$ plane) maps the heading to $\pi - \theta$; a flip along `axis` $1$ (the
    $xz$ plane) maps the heading to $-\theta$. Sizes are unchanged. Boxes with a planar velocity $(v_x, v_y)$ in
    columns $7{:}9$ have its `axis` component negated too; further columns are kept as they are.

    Args:
        boxes: Box tensor of shape $(K, 7)$ or $(K, 7 + C)$.
        axis: Center axis index to negate (0=X, 1=Y).

    Returns:
        The flipped box tensor, same shape as `boxes`.
    """
    boxes = boxes.clone()
    boxes[:, axis] = -boxes[:, axis]
    if boxes.shape[1] >= 9 and axis < 2:
        boxes[:, 7 + axis] = -boxes[:, 7 + axis]
    if axis == 0:
        boxes[:, 6] = math.pi - boxes[:, 6]
    elif axis == 1:
        boxes[:, 6] = -boxes[:, 6]
    return boxes


def flip_vectors(x: Tensor, axis: int) -> Tensor:
    r"""Flip a packed field of 3D vectors along a spatial axis.

    Negates component `axis` of every contiguous triple of the last dimension, so it handles both a plain
    $(N, 3)$ field (e.g. coordinates or normals) and a $(N, 3 G)$ field of $G$ tiled offsets (e.g. vote
    offsets $(\text{center} - \text{point})$) alike.

    Args:
        x: Vector field of shape $(N, 3)$ or $(N, 3 G)$.
        axis: Axis index within each triple to negate.

    Returns:
        The flipped tensor with the same shape as `x`.
    """
    x = x.clone()
    x[..., axis::3] = -x[..., axis::3]
    return x


class RandomFlip(DictTransform, Randomizable):
    r"""Flip listed axes (and optionally oriented boxes) with probability `p` each.

    Sampling is done once per call: every listed key and the optional box are flipped on the same axes. Each
    key is a $(\ldots, 3)$ field or a packed $(N, 3G)$ field of tiled 3D offsets (e.g. vote offsets). Pass
    `box_key` to also flip a $(K, 7)$ oriented-box tensor (centers negated, heading remapped).

    === "Object"

        ![RandomFlip on an object](../../assets/transforms/random_flip.png)

    === "Scene"

        ![RandomFlip on a room](../../assets/transforms/random_flip_scene.png)

    === "Per axis"

        ![RandomFlip across each axis on an object](../../assets/transforms/flip_axes.png)

    See Also:
        `torch_pointcloud.transforms.functional.flip_vectors`,
        `torch_pointcloud.transforms.functional.flip_boxes`

    Args:
        keys: Keys to flip. Each must be a $(\ldots, 3)$ or $(N, 3G)$ vector field.
        axes: Axis indices (into each 3D triple) to consider for flipping.
        p: Per-axis flip probability.
        box_key: Optional key of a $(K, 7)$ oriented-box tensor to flip jointly; a $(K, 9)$ tensor carries a
            planar velocity in its last two columns, flipped with the boxes.
        dst_keys: Where to store the flipped tensors.
        dst_box_key: Where to store the flipped boxes. Defaults to `box_key` (in-place).
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
    """

    def __init__(
        self,
        keys: KeyCollection,
        axes: Sequence[int] = (0, 1),
        p: float = 0.5,
        box_key: Optional[str] = None,
        dst_keys: Optional[KeyCollection] = None,
        dst_box_key: Optional[str] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        super().__init__(keys, allow_missing_keys)
        self.axes = tuple(axes)
        self.p = p
        self.box_key = box_key
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.dst_box_key = dst_box_key or box_key
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        box_key = self.box_key
        if box_key not in data and self.allow_missing_keys:
            box_key = None
        if next(iter(self.iter_keys(data)), None) is None and box_key is None:
            return data

        flipped = [axis for axis in self.axes if torch.rand(1, generator=self.R).item() < self.p]
        if not flipped:
            return data

        if box_key is not None:
            assert self.dst_box_key is not None
            box = data[box_key]
            for axis in flipped:
                box = flip_boxes(box, axis)
            data[self.dst_box_key] = box
        for key, dst_key in self.iter_keys(data, self.dst_keys):
            x = data[key]
            for axis in flipped:
                x = flip_vectors(x, axis)
            data[dst_key] = x
        return data


def random_jitter(
    x: Tensor,
    sigma: float = 0.01,
    clip: Optional[float] = 0.05,
    generator: Optional[torch.Generator] = None,
    distribution: Literal["normal", "uniform"] = "normal",
) -> Tensor:
    """Add random noise to `x`, optionally clipped.

    Args:
        x: Input tensor.
        sigma: Standard deviation of the normal noise, or half-width of the uniform noise.
        clip: If not `None`, clip the noise to `[-clip, clip]`.
        generator: Random generator for reproducibility.
        distribution: `normal` draws Gaussian noise, `uniform` draws noise uniformly in `[-sigma, sigma]`.

    Returns:
        Jittered tensor with the same shape as `x`.
    """
    if distribution not in ("normal", "uniform"):
        raise ValueError(f"Invalid distribution: {distribution!r}. Expected 'normal' or 'uniform'.")

    draw_device = generator_device(generator, x.device)
    noise = torch.empty(x.shape, dtype=x.dtype, device=draw_device)
    if distribution == "normal":
        noise = noise.normal_(mean=0.0, std=sigma, generator=generator)
    else:
        noise = noise.uniform_(-sigma, sigma, generator=generator)
    noise = noise.to(x.device)
    if clip is not None:
        noise = noise.clamp(min=-clip, max=clip)
    return x + noise


class RandomJitter(DictTransform, Randomizable):
    """Add random noise to listed keys, optionally clipped.

    Each key gets its own independent noise tensor (because the noise shape
    matches the key shape). Pair-rotation-style consistency does not apply here.

    === "Object"

        ![RandomJitter on an object](../../assets/transforms/random_jitter.png)

    === "Scene"

        ![RandomJitter on a room](../../assets/transforms/random_jitter_scene.png)

    See Also:
        `torch_pointcloud.transforms.functional.random_jitter`

    Args:
        keys: Keys to jitter.
        sigma: Standard deviation of the normal noise, or half-width of the uniform noise.
        clip: If not `None`, clip the noise to `[-clip, clip]`.
        p: Probability of applying the transform.
        dst_keys: Where to store the jittered tensors.
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
        distribution: `normal` draws Gaussian noise, `uniform` draws noise uniformly in `[-sigma, sigma]`.
    """

    def __init__(
        self,
        keys: KeyCollection,
        sigma: float = 0.01,
        clip: Optional[float] = 0.05,
        p: float = 1.0,
        dst_keys: Optional[KeyCollection] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
        distribution: Literal["normal", "uniform"] = "normal",
    ) -> None:
        if distribution not in ("normal", "uniform"):
            raise ValueError(f"Invalid distribution: {distribution!r}. Expected 'normal' or 'uniform'.")
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        super().__init__(keys, allow_missing_keys)
        self.sigma = sigma
        self.clip = clip
        self.distribution = distribution
        self.p = p
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        for key, dst_key in self.iter_keys(data, self.dst_keys):
            data[dst_key] = random_jitter(
                data[key], self.sigma, self.clip, generator=self.R, distribution=self.distribution
            )
        return data


def translate_boxes(boxes: Tensor, translation: Tensor) -> Tensor:
    r"""Translate oriented 3D boxes by a fixed offset.

    Centers (columns $0$ to $3$) are offset by `translation`. Sizes, heading and any further column (such as a
    velocity) are unchanged.

    Args:
        boxes: Box tensor of shape $(K, 7)$ as $[c_x, c_y, c_z, d_x, d_y, d_z, \theta]$, or $(K, 7 + C)$.
        translation: Translation vector of shape $(3,)$.

    Returns:
        The shifted box tensor, same shape as `boxes`.
    """
    boxes = boxes.clone()
    boxes[:, 0:3] = boxes[:, 0:3] + translation.to(boxes)
    return boxes


class RandomTranslate(DictTransform, Randomizable):
    """Translate listed keys (and optionally oriented boxes) by a random vector.

    Every axis of the vector is drawn uniformly from `translation_range`, or with `distribution="normal"` from a normal
    distribution centered on the middle of `translation_range` with half its width as standard deviation.

    Sampling is done once per call: all listed keys and the optional box are shifted by the same
    translation vector. Pass `box_key` to also translate a $(K, 7)$ oriented-box tensor (centers only;
    sizes and heading unchanged).

    List only point-like keys. Do not list direction vectors such as `normal`: directions are
    translation-invariant, so a shifted normal is wrong. Simply omit normal keys.

    === "Object"

        ![RandomTranslate on an object](../../assets/transforms/random_translate.png)

    === "Scene"

        ![RandomTranslate on a room](../../assets/transforms/random_translate_scene.png)

    See Also:
        `torch_pointcloud.transforms.functional.translate_boxes`

    Args:
        keys: Keys to translate. Point-like keys only; do not list direction vectors such as `normal`.
        translation_range: Min and max per-axis translation; with `distribution="normal"`, the mean minus and plus
            one standard deviation.
        p: Probability of applying the transform.
        box_key: Optional key of a $(K, 7)$ oriented-box tensor to translate jointly.
        dst_keys: Where to store the shifted tensors.
        dst_box_key: Where to store the shifted boxes. Defaults to `box_key` (in-place).
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        distribution: `uniform` or `normal` draws of every axis of the translation.
        allow_missing_keys: If `True`, silently skip absent keys.
        dst_transform_key: Key of the $(4, 4)$ transform that records the motion, from the old positions to the new
            ones; a transform already under that key is composed with it. When the source of a registration pair
            moves, use another key than its source-to-reference `transform`. `None` (the default) records nothing.
    """

    def __init__(
        self,
        keys: KeyCollection,
        translation_range: Tuple[float, float] = (-0.2, 0.2),
        p: float = 1.0,
        box_key: Optional[str] = None,
        dst_keys: Optional[KeyCollection] = None,
        dst_box_key: Optional[str] = None,
        seed: Optional[int] = None,
        distribution: Literal["uniform", "normal"] = "uniform",
        allow_missing_keys: bool = False,
        dst_transform_key: Optional[str] = None,
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")
        if distribution not in ("uniform", "normal"):
            raise ValueError(f"Invalid distribution: {distribution!r}. Expected 'uniform' or 'normal'.")

        super().__init__(keys, allow_missing_keys)
        self.translation_range = translation_range
        self.distribution = distribution
        self.p = p
        self.box_key = box_key
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.dst_box_key = dst_box_key or box_key
        self.dst_transform_key = dst_transform_key
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if self.dst_transform_key is not None:
            data.setdefault(self.dst_transform_key, torch.eye(4))
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        lo, hi = self.translation_range
        box_key = self.box_key
        if box_key not in data and self.allow_missing_keys:
            box_key = None
        first_key = next(iter(self.iter_keys(data)), None)
        if first_key is None and box_key is None:
            return data

        d = data[first_key].shape[-1] if first_key is not None else 3
        if self.distribution == "normal":
            translation = (lo + hi) / 2 + torch.randn(d, generator=self.R) * (hi - lo) / 2
        else:
            translation = torch.empty(d).uniform_(lo, hi, generator=self.R)
        if box_key is not None:
            assert self.dst_box_key is not None
            data[self.dst_box_key] = translate_boxes(data[box_key], translation[:3])
        for key, dst_key in self.iter_keys(data, self.dst_keys):
            x = data[key]
            if x.shape[-1] != translation.numel():
                raise ValueError(
                    f"RandomTranslate draws one offset per channel of the first key ({translation.numel()}); "
                    f"key '{key}' has {x.shape[-1]} channels."
                )

            data[dst_key] = x + _cast_like(translation, x)
        if self.dst_transform_key is not None:
            data[self.dst_transform_key] = _compose_motion(data[self.dst_transform_key], torch.eye(3), translation)
        return data


def _color_max(color: Tensor, int_color: bool) -> float:
    """Resolve the color range maximum from the tensor dtype, validating the `int_color` flag."""
    if color.dtype == torch.uint8 or int_color:
        return 255.0

    if color.numel() > 0 and float(color.max()) > 1.0:
        raise ValueError(
            f"Float colors with `int_color=False` must lie in [0, 1], but got a maximum of {float(color.max()):.4g}. "
            "Pass `int_color=True` for [0, 255] float colors, or divide by 255 first."
        )

    return 1.0


def color_jitter(
    color: Tensor,
    brightness: Optional[float] = None,
    contrast: Optional[float] = None,
    saturation: Optional[float] = None,
    int_color: bool = False,
) -> Tensor:
    """Apply brightness, contrast, and saturation factors to colors, in that order.

    Each factor multiplies its component directly (`1.0` is identity); `None`
    skips the component entirely.

    Args:
        color: Color tensor of shape $(N, 3)$.
        brightness: Multiplicative brightness factor (e.g. `1.2` brightens by 20%).
        contrast: Contrast factor, scaling the deviation from the per-channel mean.
        saturation: Saturation factor, scaling the deviation from the per-point
            grayscale luminance.
        int_color: If `True`, treat float colors as `[0, 255]` values; otherwise `[0, 1]`.
            `uint8` colors are always treated as `[0, 255]` regardless of the flag.

    Returns:
        Jittered colors with the same shape and dtype as `color`.

    Raises:
        ValueError: If `color` is a float tensor with values above 1 while `int_color=False`.
    """
    max_val = _color_max(color, int_color)
    out = color.float() / max_val

    if brightness is not None:
        out = out * brightness
    if contrast is not None:
        mean = out.mean(dim=0, keepdim=True)
        out = (out - mean) * contrast + mean
    if saturation is not None:
        # Luminance per point, broadcast across channels.
        gray = (out * torch.tensor([0.299, 0.587, 0.114], device=out.device)).sum(dim=-1, keepdim=True)
        out = (out - gray) * saturation + gray

    out = out.clamp(0.0, 1.0) * max_val
    return out.to(color.dtype)


def random_color_jitter(
    color: Tensor,
    brightness: float = 0.0,
    contrast: float = 0.0,
    saturation: float = 0.0,
    int_color: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Jitter colors by brightness, contrast, and saturation, in that order.

    Each strength is a relative delta sampled uniformly from `[-x, x]` and
    applied multiplicatively (`out = x * factor`) via `color_jitter`.

    Args:
        color: Color tensor of shape $(N, 3)$.
        brightness: Max relative brightness change. `0.2` means ±20%.
        contrast: Max relative contrast change.
        saturation: Max relative saturation change. Saturation moves toward
            (or away from) the per-channel grayscale luminance.
        int_color: If `True`, treat float colors as `[0, 255]` values; otherwise `[0, 1]`.
            `uint8` colors are always treated as `[0, 255]` regardless of the flag.
        generator: Random generator for reproducibility.

    Returns:
        Jittered colors with the same shape and dtype as `color`.

    Raises:
        ValueError: If `color` is a float tensor with values above 1 while `int_color=False`.
    """
    b = torch.empty(1).uniform_(1 - brightness, 1 + brightness, generator=generator).item() if brightness > 0 else None
    c = torch.empty(1).uniform_(1 - contrast, 1 + contrast, generator=generator).item() if contrast > 0 else None
    s = torch.empty(1).uniform_(1 - saturation, 1 + saturation, generator=generator).item() if saturation > 0 else None
    return color_jitter(color, brightness=b, contrast=c, saturation=s, int_color=int_color)


class RandomColorJitter(DictTransform, Randomizable):
    """Jitter colors by brightness, contrast, and saturation strengths.

    Each strength is a relative delta uniformly sampled from `[-x, x]`. Sampling
    is once per call, so the same factors are applied to every listed key.

    ![RandomColorJitter before / after](../../assets/transforms/color_jitter.png)

    See Also:
        `torch_pointcloud.transforms.functional.color_jitter`

    Args:
        keys: Color keys to jitter, shape $(N, 3)$.
        brightness: Max relative brightness change in $[0, 1]$.
        contrast: Max relative contrast change in $[0, 1]$.
        saturation: Max relative saturation change in $[0, 1]$.
        int_color: If `True`, treat float colors as `[0, 255]` values; otherwise `[0, 1]`.
            `uint8` colors are always treated as `[0, 255]` regardless of the flag; float colors
            above 1 with `int_color=False` raise a ValueError.
        p: Probability of applying the transform.
        dst_keys: Where to store the jittered tensors.
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
    """

    def __init__(
        self,
        keys: KeyCollection,
        brightness: float = 0.4,
        contrast: float = 0.4,
        saturation: float = 0.2,
        int_color: bool = False,
        p: float = 1.0,
        dst_keys: Optional[KeyCollection] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.int_color = int_color
        self.p = p
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        b, c, s = self.brightness, self.contrast, self.saturation
        brightness = torch.empty(1).uniform_(1 - b, 1 + b, generator=self.R).item() if b > 0 else None
        contrast = torch.empty(1).uniform_(1 - c, 1 + c, generator=self.R).item() if c > 0 else None
        saturation = torch.empty(1).uniform_(1 - s, 1 + s, generator=self.R).item() if s > 0 else None
        for key, dst_key in self.iter_keys(data, self.dst_keys):
            data[dst_key] = color_jitter(
                data[key],
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                int_color=self.int_color,
            )
        return data


def color_drop(
    color: Tensor,
    fill: float = 0.5,
    int_color: bool = False,
) -> Tensor:
    """Replace colors with a constant gray value (drops chromatic information).

    Args:
        color: Color tensor of shape $(N, 3)$.
        fill: Replacement value, expressed in the range implied by `int_color` (`[0, 1]` when
            `False`, `[0, 255]` when `True`). It is rescaled to the input's actual range when
            that differs, so the default `0.5` fills `127` on `uint8` colors.
        int_color: If `True`, treat float colors as `[0, 255]` values; otherwise `[0, 1]`.
            `uint8` colors are always treated as `[0, 255]` regardless of the flag.

    Returns:
        Tensor of the same shape and dtype as `color`, filled with the rescaled `fill`.

    Raises:
        ValueError: If `color` is a float tensor with values above 1 while `int_color=False`.
    """
    flag_max = 255.0 if int_color else 1.0
    return torch.full_like(color, fill * _color_max(color, int_color) / flag_max)


class RandomColorDrop(DictTransform, Randomizable):
    """Replace colors with a constant gray value with probability `p`.

    ![RandomColorDrop before / after](../../assets/transforms/color_drop.png)

    See Also:
        `torch_pointcloud.transforms.functional.color_drop`

    Args:
        keys: Color keys to drop.
        fill: Replacement value in the range implied by `int_color` (`[0, 1]` when `False`,
            `[0, 255]` when `True`); rescaled to the input's actual range when that differs, so
            the default `0.5` fills `127` on `uint8` colors.
        int_color: If `True`, treat float colors as `[0, 255]` values; otherwise `[0, 1]`.
            `uint8` colors are always treated as `[0, 255]` regardless of the flag; float colors
            above 1 with `int_color=False` raise a ValueError.
        p: Probability of dropping colors.
        dst_keys: Where to store the result.
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
    """

    def __init__(
        self,
        keys: KeyCollection,
        fill: float = 0.5,
        int_color: bool = False,
        p: float = 0.2,
        dst_keys: Optional[KeyCollection] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        super().__init__(keys, allow_missing_keys)
        self.fill = fill
        self.int_color = int_color

        self.p = p
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        for key, dst_key in self.iter_keys(data, self.dst_keys):
            data[dst_key] = color_drop(data[key], fill=self.fill, int_color=self.int_color)
        return data


def color_grayscale(color: Tensor, int_color: bool = False) -> Tensor:
    """Convert RGB colors to grayscale using the BT.601 luminance weights.

    Args:
        color: Color tensor of shape $(N, 3)$.
        int_color: Has no effect: the luminance weights apply to `[0, 255]` and `[0, 1]` colors alike.

    Returns:
        Tensor with the same shape and dtype as `color`, with R=G=B = luminance.
    """
    weights = torch.tensor([0.299, 0.587, 0.114], device=color.device)
    lum = (color * weights).sum(dim=-1, keepdim=True)
    return lum.expand_as(color).to(color.dtype)


class RandomColorGrayScale(DictTransform, Randomizable):
    """Convert listed color keys to grayscale (BT.601 luminance) with probability `p`.

    ![RandomColorGrayScale before / after](../../assets/transforms/color_grayscale.png)

    See Also:
        `torch_pointcloud.transforms.functional.color_grayscale`

    Args:
        keys: Color keys, shape $(N, 3)$.
        int_color: If `True`, treat colors as `[0, 255]` ints; otherwise `[0, 1]` floats.
        p: Probability of converting to grayscale.
        dst_keys: Where to store the result.
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
    """

    def __init__(
        self,
        keys: KeyCollection,
        int_color: bool = False,
        p: float = 0.2,
        dst_keys: Optional[KeyCollection] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        super().__init__(keys, allow_missing_keys)
        self.int_color = int_color
        self.p = p
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        for key, dst_key in self.iter_keys(data, self.dst_keys):
            data[dst_key] = color_grayscale(data[key], int_color=self.int_color)
        return data


def color_auto_contrast(color: Tensor, blend: float = 0.5, int_color: bool = False) -> Tensor:
    """Stretch per-cloud color range to the full `[0, max]` interval, then blend.

    For each channel, the min becomes 0 and the max becomes `max_val`; a constant channel is left unchanged. The
    output is then linearly blended with the original by `blend`
    (`blend=1.0` is the fully stretched version, `blend=0.0` is the input).

    Args:
        color: Color tensor of shape $(N, 3)$.
        blend: Blend weight in `[0, 1]`.
        int_color: If `True`, treat float colors as `[0, 255]` values; otherwise `[0, 1]`.
            `uint8` colors are always treated as `[0, 255]` regardless of the flag.

    Returns:
        Auto-contrast tensor with the same shape and dtype as `color`.

    Raises:
        ValueError: If `color` is a float tensor with values above 1 while `int_color=False`.
    """
    if color.shape[0] == 0:
        return color

    max_val = _color_max(color, int_color)
    out = color.float()
    lo = out.min(dim=0).values
    hi = out.max(dim=0).values
    scale = max_val / (hi - lo).clamp(min=1e-6)
    stretched = (out - lo) * scale
    blended = torch.where(hi > lo, blend * stretched + (1.0 - blend) * out, out)
    return blended.clamp(0.0, max_val).to(color.dtype)


class RandomColorAutoContrast(DictTransform, Randomizable):
    """Stretch per-cloud color range to the full extent, then blend back, with probability `p`.

    ![RandomColorAutoContrast before / after](../../assets/transforms/color_auto_contrast.png)

    See Also:
        `torch_pointcloud.transforms.functional.color_auto_contrast`

    Args:
        keys: Color keys, shape $(N, 3)$.
        blend: Blend weight in `[0, 1]`. `1.0` is fully auto-contrasted; `0.0` is the input; `None` draws
            a uniform weight on every application.
        int_color: If `True`, treat float colors as `[0, 255]` values; otherwise `[0, 1]`.
            `uint8` colors are always treated as `[0, 255]` regardless of the flag; float colors
            above 1 with `int_color=False` raise a ValueError.
        p: Probability of applying the transform.
        dst_keys: Where to store the result.
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
    """

    def __init__(
        self,
        keys: KeyCollection,
        blend: Optional[float] = 0.5,
        int_color: bool = False,
        p: float = 0.2,
        dst_keys: Optional[KeyCollection] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        super().__init__(keys, allow_missing_keys)
        self.blend = blend
        self.int_color = int_color
        self.p = p
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        blend = self.blend if self.blend is not None else torch.rand(1, generator=self.R).item()
        for key, dst_key in self.iter_keys(data, self.dst_keys):
            data[dst_key] = color_auto_contrast(data[key], blend=blend, int_color=self.int_color)
        return data


class RandomRotateChoice(DictTransform, Randomizable):
    """Rotate one or more keys by an angle chosen uniformly from a discrete list.

    Common use: ModelNet / ScanObjectNN augmentation with `angles=[0, 90, 180, 270]`
    around the z-axis. Sampling is done once per call: every listed key gets
    the same rotation matrix.

    See Also:
        `torch_pointcloud.transforms.functional.rotation_matrix`,
        `torch_pointcloud.transforms.functional.rotate_vectors`

    === "Object"

        ![RandomRotateChoice on an object](../../assets/transforms/random_rotate_choice.png)

    === "Scene"

        ![RandomRotateChoice on a room](../../assets/transforms/random_rotate_choice_scene.png)

    Args:
        keys: Keys to rotate. Each must have shape `(..., 3)`.
        angles: Candidate rotation angles, in **degrees**. Must be non-empty.
        axis: Axis index to rotate around (0=X, 1=Y, 2=Z).
        p: Probability of applying the transform.
        dst_keys: Where to store the rotated tensors. Defaults to `keys` (in-place).
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
    """

    def __init__(
        self,
        keys: KeyCollection,
        angles: Sequence[float],
        axis: int = 2,
        p: float = 1.0,
        dst_keys: Optional[KeyCollection] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if len(angles) == 0:
            raise ValueError("RandomRotateChoice requires at least one angle.")

        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        super().__init__(keys, allow_missing_keys)
        self.angles = tuple(float(a) for a in angles)
        self.axis = axis
        self.p = p
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        idx = int(torch.randint(0, len(self.angles), (1,), generator=self.R).item())
        angle_deg = self.angles[idx]
        for key, dst_key in self.iter_keys(data, self.dst_keys):
            x = data[key]
            R = rotation_matrix(math.radians(angle_deg), self.axis, device=x.device)
            data[dst_key] = rotate_vectors(x, R)
        return data


def color_shift(color: Tensor, shift: Tensor, int_color: bool = False) -> Tensor:
    """Add a per-channel offset to colors, clamped to the valid color range.

    Args:
        color: Color tensor of shape $(N, 3)$.
        shift: Per-channel offset of shape $(3,)$, in the same range as the colors.
        int_color: If `True`, treat float colors as `[0, 255]` values; otherwise `[0, 1]`.
            `uint8` colors are always treated as `[0, 255]` regardless of the flag.

    Returns:
        Shifted colors with the same shape and dtype as `color`.

    Raises:
        ValueError: If `color` is a float tensor with values above 1 while `int_color=False`.
    """
    max_val = _color_max(color, int_color)
    out = color.float() + shift.to(color.device)
    return out.clamp(0.0, max_val).to(color.dtype)


class RandomColorShift(DictTransform, Randomizable):
    """Additive per-channel color shift, drawn uniformly or from a normal distribution per channel.

    For each of the 3 channels, sample one offset uniformly from `shift_range`, or from a centered normal
    distribution of standard deviation `sigma` when it is given, and add it to every point's value. Sampling is once
    per call (same shift across all listed keys). Result is clamped to the valid color range.

    ![RandomColorShift before / after](../../assets/transforms/color_shift.png)

    See Also:
        `torch_pointcloud.transforms.functional.color_shift`

    Args:
        keys: Color keys to shift, shape $(N, 3)$.
        shift_range: Min and max per-channel offset (in the same range as the colors).
        int_color: If `True`, treat float colors as `[0, 255]` values; otherwise `[0, 1]`.
            `uint8` colors are always treated as `[0, 255]` regardless of the flag; float colors
            above 1 with `int_color=False` raise a ValueError.
        p: Probability of applying the transform.
        dst_keys: Where to store the shifted tensors.
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
        sigma: Standard deviation of a normal per-channel offset, used instead of `shift_range` when given.
    """

    def __init__(
        self,
        keys: KeyCollection,
        shift_range: Tuple[float, float] = (-0.05, 0.05),
        int_color: bool = False,
        p: float = 1.0,
        dst_keys: Optional[KeyCollection] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
        sigma: Optional[float] = None,
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        super().__init__(keys, allow_missing_keys)
        self.shift_range = shift_range
        self.sigma = sigma
        self.int_color = int_color
        self.p = p
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        if self.sigma is not None:
            shift = torch.randn(3, generator=self.R) * self.sigma
        else:
            lo, hi = self.shift_range
            shift = torch.empty(3).uniform_(lo, hi, generator=self.R)
        for key, dst_key in self.iter_keys(data, self.dst_keys):
            data[dst_key] = color_shift(data[key], shift, int_color=self.int_color)
        return data


def random_elastic_distortion(
    pos: Tensor,
    granularity: float = 0.2,
    magnitude: float = 0.4,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    r"""Apply a smooth random displacement field to `pos`.

    Implements the elastic distortion recipe common in sparse-voxel indoor
    segmentation pipelines: sample Gaussian noise on a coarse 3D grid (cells of
    side `granularity`), smooth it with two passes of a $3 \times 3 \times 3$ mean filter,
    trilinear-interpolate the smoothed displacement at each point, and add it
    to the position. Net effect is a locally-coherent, low-frequency
    deformation that preserves nearby-point relationships.

    Args:
        pos: Input positions of shape $(N, 3)$.
        granularity: Size of the noise grid cells (in the same units as `pos`).
            Smaller values give higher-frequency distortion.
        magnitude: Standard deviation of the per-cell Gaussian noise (in the
            same units as `pos`). Larger values give stronger deformation.
        generator: Random generator for reproducibility.

    Returns:
        Distorted positions of shape $(N, 3)$.
    """
    if pos.shape[0] == 0:
        return pos

    if pos.shape[-1] != 3:
        raise ValueError(f"random_elastic_distortion expects shape (N, 3); got {tuple(pos.shape)}.")

    pos_min = pos.min(dim=0).values
    pos_max = pos.max(dim=0).values
    extent = (pos_max - pos_min).clamp(min=granularity)

    # Noise grid with node spacing `granularity` and one pad node on each side for safe interpolation
    grid_int = (extent / granularity).ceil().to(torch.long) + 3
    grid_x, grid_y, grid_z = (int(grid_int[i].item()) for i in range(3))

    # Sample noise on the coarse grid: (N, C, D, H, W) for grid_sample input
    draw_device = generator_device(generator, pos.device)
    noise = torch.randn(1, 3, grid_z, grid_y, grid_x, generator=generator, device=draw_device, dtype=torch.float32)
    noise = noise.to(pos.device) * magnitude

    # Smooth via two passes of 3x3x3 mean filter
    for _ in range(2):
        noise = torch.nn.functional.avg_pool3d(noise, kernel_size=3, stride=1, padding=1)

    # Node j sits at pos_min + granularity * (j - 1), so one grid cell spans exactly `granularity`.
    # grid_sample's grid last dim is (x, y, z) which indexes (W, H, D) of the input.
    index = (pos - pos_min) / granularity + 1.0
    normalized = 2.0 * index / (grid_int.to(pos.dtype) - 1.0) - 1.0
    sample_grid = normalized.to(noise.dtype).view(1, 1, 1, -1, 3)

    displacement = torch.nn.functional.grid_sample(
        noise,
        sample_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    # displacement: (1, 3, 1, 1, N) -> (N, 3)
    displacement = displacement.squeeze(2).squeeze(2).squeeze(0).T
    return pos + displacement.to(pos.dtype)


class RandomElasticDistortion(DictTransform, Randomizable):
    """Apply a smooth random displacement field (elastic distortion).

    Used in sparse-voxel indoor segmentation recipes. Sampling is done once
    per call so multi-key consistency is preserved (the same displacement
    field is applied to every listed key).

    For multi-scale distortion (the common default), compose two
    `RandomElasticDistortion` calls with different `granularity` / `magnitude`.

    === "Object"

        ![RandomElasticDistortion on an object](../../assets/transforms/random_elastic_distortion.png)

    === "Scene"

        ![RandomElasticDistortion on a room](../../assets/transforms/random_elastic_distortion_scene.png)

    See Also:
        `torch_pointcloud.transforms.functional.random_elastic_distortion`

    Args:
        keys: Position keys to distort, shape $(N, 3)$. All listed keys must
            share the same leading dimension $N$: the per-point displacement is
            computed once from the first present key and added to every key.
        granularity: Size of the displacement-field grid cells. Smaller values
            give higher-frequency distortion.
            Several values (paired with `magnitude`) run one pass each, under the same probability gate.
        magnitude: Standard deviation of the per-cell Gaussian noise. Larger
            values give stronger deformation.
        p: Probability of applying the transform.
        dst_keys: Where to store the distorted tensors.
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, silently skip absent keys.
    """

    def __init__(
        self,
        keys: KeyCollection,
        granularity: Union[float, Sequence[float]] = 0.2,
        magnitude: Union[float, Sequence[float]] = 0.4,
        p: float = 1.0,
        dst_keys: Optional[KeyCollection] = None,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        granularities, magnitudes = ensure_tuple(granularity), ensure_tuple(magnitude)
        if len(granularities) != len(magnitudes):
            raise ValueError("`granularity` and `magnitude` must have the same number of entries.")

        super().__init__(keys, allow_missing_keys)
        self.granularity = granularity
        self.magnitude = magnitude
        self.passes = tuple(zip(granularities, magnitudes))
        self.p = p
        self.dst_keys = ensure_tuple_size(dst_keys or self.keys, len(self.keys))
        self.set_random_state(seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if torch.rand(1, generator=self.R).item() >= self.p:
            return data

        first_key = next(iter(self.iter_keys(data)), None)
        if first_key is None:
            return data

        reference = data[first_key]
        distorted = reference
        for granularity, magnitude in self.passes:
            distorted = random_elastic_distortion(distorted, granularity, magnitude, generator=self.R)

        displacement = distorted - reference
        for key, dst_key in self.iter_keys(data, self.dst_keys):
            x = data[key]
            data[dst_key] = x + _cast_like(displacement, x)
        return data


def rotate_pair_transform(transform: Tensor, rotation: Tensor, rotate_ref: bool = False) -> Tensor:
    r"""Transform of the source onto the reference after one cloud of a registration pair is rotated.

    Rotating the source by $R$ gives $p' = R p$, so the transform becomes $T R^\top$; rotating the reference gives
    $q' = R q$ and the transform becomes $R T$. The points themselves rotate with `rotate_vectors`.

    Args:
        transform: Transform of the source onto the reference, shape $(4, 4)$.
        rotation: Rotation matrix applied to one cloud, shape $(3, 3)$.
        rotate_ref: Whether the reference is rotated instead of the source.

    Returns:
        The updated transform, shape $(4, 4)$.

    Example:
        ```pycon
        >>> import math
        >>> import torch
        >>> from torch_pointcloud.transforms.functional import rotate_pair_transform, rotate_vectors, rotation_matrix
        >>> pos, transform = torch.rand(10, 3), torch.eye(4)
        >>> rotation = rotation_matrix(math.pi / 2, axis=2)
        >>> pos, transform = rotate_vectors(pos, rotation), rotate_pair_transform(transform, rotation)
        >>> transform.shape
        torch.Size([4, 4])

        ```
    """
    rotation4 = torch.eye(4, dtype=transform.dtype, device=transform.device)
    rotation4[:3, :3] = rotation.to(transform.dtype)
    return rotation4 @ transform if rotate_ref else transform @ rotation4.T


class RandomPairRotate(DictTransform, Randomizable):
    r"""Rotate the source or the reference cloud of a registration pair by a random rotation, keeping the transform
    of the source onto the reference consistent.

    The rotation composes a uniformly random angle in `angle_range` about each axis (extrinsic $z$, $y$, $x$); the
    source or the reference is picked with equal probability, and every field of the picked cloud rotates with it:
    its positions and its vector fields such as normals.

    See Also:
        `torch_pointcloud.transforms.functional.rotate_pair_transform`

    Args:
        src_keys: Keys of the source fields: positions and vector fields of shape $(N, 3)$.
        ref_keys: Keys of the reference fields, likewise.
        transform_key: Key of the $(4, 4)$ transform of the source onto the reference; it must be present.
        angle_range: Min and max rotation angle about each axis, in **degrees**.
        p: Probability of applying the transform.
        seed: Seed of the transform's own random stream; `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, skip the absent source and reference fields.

    Example:
        ```pycon
        >>> import torch
        >>> import torch_pointcloud.transforms as T
        >>> rotate = T.RandomPairRotate(src_keys=["pos", "normal"], ref_keys=["ref_pos"], transform_key="transform")
        >>> data = {"pos": torch.rand(8, 3), "normal": torch.rand(8, 3), "ref_pos": torch.rand(6, 3)}
        >>> rotate({**data, "transform": torch.eye(4)})["transform"].shape
        torch.Size([4, 4])

        ```
    """

    def __init__(
        self,
        src_keys: KeyCollection,
        ref_keys: KeyCollection,
        transform_key: str,
        angle_range: Tuple[float, float] = (0.0, 360.0),
        p: float = 1.0,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}.")

        self.src_keys = ensure_tuple(src_keys)
        self.ref_keys = ensure_tuple(ref_keys)
        super().__init__(self.src_keys + self.ref_keys, allow_missing_keys)
        self.transform_key = transform_key
        self.angle_range = angle_range
        self.p = p
        self.set_random_state(seed=seed)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        if self.transform_key not in d:
            raise KeyError(f"Key {self.transform_key!r} not found in data.")
        present = set(self.iter_keys(d))
        if torch.rand(1, generator=self.R).item() >= self.p:
            return d

        low, high = self.angle_range
        angles = (torch.rand(3, generator=self.R) * (high - low) + low).tolist()
        rx, ry, rz = (math.radians(angle) for angle in angles)
        rotation = rotation_matrix(rx, axis=0) @ rotation_matrix(ry, axis=1) @ rotation_matrix(rz, axis=2)
        rotate_ref = bool(torch.rand(1, generator=self.R).item() < 0.5)
        for key in self.ref_keys if rotate_ref else self.src_keys:
            if key in present:
                d[key] = rotate_vectors(d[key], rotation)
        d[self.transform_key] = rotate_pair_transform(d[self.transform_key], rotation, rotate_ref=rotate_ref)
        return d
