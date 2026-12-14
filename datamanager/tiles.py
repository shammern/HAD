r'''Tiles of the Leknes flight strip: their geometry and their RGB quicklooks.'''

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import spectral as spy
from numpy.typing import NDArray

from datamanager.preprocess import remove_dark

ROOT = Path(__file__).parents[2]
SAMPLE_FILE = (ROOT / "Data" / "demo_flight" / "calibrated_data" /
               "1750321466.448_e022.1148_g010_0370x1152_C.hdr")

RGB = (81, 52, 22)   # band indices drawn as red, green, blue
FLIP = True          # mirror across-track to match the reference imagery
CACHE_TILES = 2      # brightness maps held in memory; a caller revisits a tile per variant


def open_cube() -> Any:
    """The flight strip as a lazy (rows, cols, bands) array."""
    return spy.envi.open(SAMPLE_FILE)


def tile_rows(n_rows: int, size: int) -> dict[int, tuple[int, int]]:
    """Row range of every full square tile, keyed by tile number from 1."""
    return {tile_number: (row_start, row_start + size) for tile_number, row_start
            in enumerate(range(0, n_rows - size + 1, size), start = 1)}


def read_tile(img: Any, row_start: int, row_end: int, bands: Iterable[int],
              flip: bool = FLIP) -> NDArray:
    """Read one tile, dark-corrected and mirrored across-track by default.

    A pushbroom records its line in detector order, which reverses relative to the ground
    depending on flight heading and sensor mounting. Reversing the column axis puts tiles
    the same way round as the RGB reference photo.
    """
    tile_pixels = remove_dark(img[row_start:row_end, :, :])[..., list(bands)]
    return tile_pixels[:, ::-1] if flip else tile_pixels


def stretch_rgb(tile_pixels: NDArray) -> NDArray:
    """2-98% linear stretch, per channel so one bright outlier cannot crush the rest."""
    low = np.percentile(tile_pixels, 2, axis = (0, 1))
    high = np.percentile(tile_pixels, 98, axis = (0, 1))
    return np.clip((tile_pixels - low) / (high - low + 1e-12), 0, 1)


def quicklook(tile: int) -> NDArray:
    """One tile's RGB image as (rows, cols, 3) in [0, 1], oriented like the score maps."""
    img = open_cube()
    n_rows, n_cols, _ = img.shape
    row_start, row_end = tile_rows(n_rows, n_cols)[tile]
    return stretch_rgb(read_tile(img, row_start, row_end, RGB))


@lru_cache(maxsize = CACHE_TILES)
def brightness_tile(tile: int) -> NDArray:
    """One tile's per-pixel signal magnitude, (rows, cols) float32.

    The L2 norm `normalise` divides away. A pixel with a small norm had little signal, and
    dividing by that norm amplifies its noise into a confident-looking spectral shape --
    which is why `evaluate.DARK_PERCENTILE` drops candidates that peak there.
    """
    img = open_cube()
    n_rows, n_cols, n_bands = img.shape
    row_start, row_end = tile_rows(n_rows, n_cols)[tile]

    cube = read_tile(img, row_start, row_end, range(n_bands))
    norms = np.linalg.norm(cube.reshape(-1, n_bands), axis = 1)
    return norms.astype(np.float32).reshape(cube.shape[:2])
