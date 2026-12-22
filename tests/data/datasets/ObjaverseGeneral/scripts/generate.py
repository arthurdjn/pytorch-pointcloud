"""Generate a tiny synthetic Objaverse-General fixture in the layout of the Hub release.

The release stores one directory per object, `<category>_<objaverse uid>`, under `objaverse-general/` and
`objaverse-shapenetpart/`, each holding a binary PCD file `points5000.pcd` (`x y z normal_x normal_y normal_z rgb`,
all float32, the color packed as `0x00RRGGBB`), the per-point labels `labels.npy` (int64, 0 for an unlabelled point)
and `label_map.json` (label id to part name). No object of the release is read: each object is a seeded cloud split
into parts by height, the top slab left unlabelled.

Usage:
    uv run --no-sync python scripts/generate.py raw ./raw
"""

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import List

import numpy as np

OBJECTS = {
    "objaverse-general": {
        "basketball_backboard_00000000000000000000000000000001": ["pole", "backboard", "hoop"],
        "lamp_00000000000000000000000000000002": ["base", "lampshade"],
    },
    "objaverse-shapenetpart": {
        "mug_00000000000000000000000000000003": ["handle", "cup"],
    },
}
HEADER = """# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z normal_x normal_y normal_z rgb
SIZE 4 4 4 4 4 4 4
TYPE F F F F F F F
COUNT 1 1 1 1 1 1 1
WIDTH {num_points}
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS {num_points}
DATA binary
"""


def main() -> None:
    args = parse_args()
    if args.command == "raw":
        generate_raw(args)


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Generate synthetic Objaverse-General test data.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    raw_parser = subparsers.add_parser("raw", help="Generate raw test data")
    raw_parser.add_argument("dst_dir", type=str, help="Path to output raw directory.")
    raw_parser.add_argument("--num-points", type=int, default=512, help="Points per object.")
    raw_parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def generate_object(rng: np.random.Generator, num_points: int, parts: List[str], dst: Path) -> None:
    pos = rng.uniform(-0.5, 0.5, size=(num_points, 3)).astype(np.float32)
    normal = rng.standard_normal((num_points, 3)).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    color = rng.integers(0, 256, size=(num_points, 3)).astype(np.uint32)
    rgb = ((color[:, 0] << 16) | (color[:, 1] << 8) | color[:, 2]).view(np.float32)
    # Parts stack along y (the release is Y-up); the top slab stays unlabelled.
    edges = np.linspace(-0.5, 0.5, len(parts) + 2)
    labels = np.digitize(pos[:, 1], edges[1:-1]).astype(np.int64) + 1
    labels[labels > len(parts)] = 0

    dst.mkdir(parents=True, exist_ok=True)
    body = np.concatenate([pos, normal, rgb[:, None]], axis=1).astype("<f4").tobytes()
    (dst / "points5000.pcd").write_bytes(HEADER.format(num_points=num_points).encode("ascii") + body)
    np.save(dst / "labels.npy", labels)
    with open(dst / "label_map.json", "w") as f:
        json.dump({str(i + 1): part for i, part in enumerate(parts)}, f)


def generate_raw(args: Namespace) -> None:
    dst_root = Path(args.dst_dir)
    rng = np.random.default_rng(args.seed)
    for subset, objects in OBJECTS.items():
        for name, parts in objects.items():
            generate_object(rng, args.num_points, parts, dst_root / subset / name)
            print(f"  {dst_root / subset / name}  (points={args.num_points}, parts={len(parts)})")


if __name__ == "__main__":
    main()
