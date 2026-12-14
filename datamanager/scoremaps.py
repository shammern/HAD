"""Where a detector's score maps are cached, so evaluation never reruns a detector."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

OUT_DIR = Path(__file__).parents[2] / "Output" / "scores"


def score_path(tile: int, detector: str, variant: str) -> Path:
    """OUT_DIR / "tile_014_kifd_refined.npy" and so on."""
    return OUT_DIR / f"tile_{tile:03d}_{detector}_{variant}.npy"


def save_score_map(scores: NDArray, tile: int, detector: str, variant: str) -> Path:
    """Cache one (rows, cols) map where higher means more anomalous."""
    assert scores.ndim == 2, f"expected a (rows, cols) map, got {scores.shape}"

    path = score_path(tile, detector, variant)
    path.parent.mkdir(parents = True, exist_ok = True)
    np.save(path, scores)
    return path


def load_score_map(tile: int, detector: str, variant: str) -> NDArray:
    """Read one cached score map."""
    path = score_path(tile, detector, variant)

    if not path.exists():
        raise SystemExit(f"no score map at {path}; "
                         f"run {detector} on tile {tile} to produce it")

    return np.load(path)
