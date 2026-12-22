"""Execute the Python snippets of rendered model cards, so no published card shows code that does not run.

The `python` fences of a card share one namespace (the feature-extraction block reuses the usage block's imports),
so they are concatenated and run in one fresh interpreter per card, from the repository root. GPU-only families
need a CUDA device; every card needs its weights in the cache (`pretrained=True` downloads them otherwise).

Usage:
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/run_card_blocks.py --dir /tmp/cards
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/run_card_blocks.py --dir /tmp/cards --only "pointnext-*" --workers 3
"""

import argparse
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

from hub_common import REPO_ROOT, card_path, check_repo_root, registered_checkpoints

FENCE_RE = re.compile(r"```python\n(.*?)```", re.S)


def card_code(card: Path) -> str:
    """The Python fences of a card, concatenated in order into one script."""
    return "\n\n".join(FENCE_RE.findall(card.read_text()))


def run(name: str, card: Path, timeout: int) -> Tuple[str, Optional[str]]:
    """Run a card's snippets; return `(name, None)` on success or `(name, stderr tail)` on failure."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", card_code(card)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return name, f"timed out after {timeout}s"
    if result.returncode != 0:
        return name, "\n".join(result.stderr.strip().splitlines()[-8:])
    return name, None


def main() -> None:
    check_repo_root()
    parser = argparse.ArgumentParser(description="Execute the Python blocks of the rendered model cards.")
    parser.add_argument("--dir", type=Path, default=None, help="Directory of rendered cards (default: models cache).")
    parser.add_argument("--only", default="*", help="Glob over checkpoint names (default: all).")
    parser.add_argument("--workers", type=int, default=3, help="Cards run in parallel (share one GPU).")
    parser.add_argument("--timeout", type=int, default=900, help="Seconds allowed per card.")
    args = parser.parse_args()

    cards: Dict[str, Path] = {
        name: card_path(entry["weights"], args.dir) for name, (_, entry) in registered_checkpoints(args.only).items()
    }
    missing = [name for name, card in cards.items() if not card.is_file()]
    if missing:
        print(f"not rendered ({len(missing)}): {', '.join(missing)}")
    cards = {name: card for name, card in cards.items() if card.is_file()}

    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, error in pool.map(lambda item: run(item[0], item[1], args.timeout), cards.items()):
            if error is None:
                print(f"ok    {name}")
            else:
                failures += 1
                print(f"FAIL  {name}\n" + "\n".join(f"      {line}" for line in error.splitlines()))
    print(f"{len(cards) - failures}/{len(cards)} cards ran clean")
    raise SystemExit(1 if failures or missing else 0)


if __name__ == "__main__":
    main()
