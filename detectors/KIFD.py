r'''KIFD: kernel isolation forest detection.'''

import numpy as np
from numpy.typing import NDArray

from datamanager.scoremaps import save_score_map
from datamanager.tiles import open_cube, read_tile, tile_rows
from detectors.display import keep_open, show_scores
from detectors.features import energy_fraction, kpca_features, prepare
from detectors.forest import forest_scores, refine

TILES = [1, 14]                 # tile numbers to process
SEED = 0                        # seed for reproducibility

STANDARDISE = True              # Primary detector: Z-score each band before KPCA
KPCA_FIT_PIXELS = 4000          # Primary detector: Nystrom fit subset. Small value is faster but more noisy
KPCA_COMPONENTS = 150           # Primary detector: Zeta. Small value is faster but more noisy
KPCA_GAMMA_FACTOR = 0.75        # Primary detector: Multiplier for median pairwise distance heuristic. High -> sharper definitions
TRANSFORM_CHUNK = 4096          # Primary detector: Chunk size, smaller chunks allow for more parralleization
FOREST_TREES = 300              # Primary detector: Global trees. Small value is faster but less robust
SUBSAMPLE_FRACTION = 0.05       # Primary detector: Sensititivy, low value = high sens

LOCAL_TREES = 100               # Refine step: Local trees. Small value is faster but less robust
LOCAL_FRACTION = 0.7            # Refine step: Higer number scrubs more noise
MIN_AREA_FRACTION = 0.03        # Refine step: Skip area smaller than this
MAX_AREA_FRACTION = 0.25        # Refine step: Skip area larger than this
MAX_PASSES = 10                 # Refine step: No guaranteed termination


def kifd(cube: NDArray) -> tuple[NDArray, NDArray, dict[str, float]]:
    """The global and refined score maps of one cube, plus the kernel diagnostics and the
    refinement pass count."""
    print("Stage 1: Preparing datacube")
    cube_flat = prepare(cube, standardise = STANDARDISE)

    print("Stage 2: Mapping pixels to kernel PCA feature space")
    rng = np.random.default_rng(SEED)
    features, kpca, info = kpca_features(
        cube_flat, rng,
        fit_pixels = KPCA_FIT_PIXELS,
        n_components = KPCA_COMPONENTS,
        gamma_factor = KPCA_GAMMA_FACTOR,
        transform_chunk = TRANSFORM_CHUNK)

    print("Stage 3: Score each pixel in an Isolation forest")
    raw_scores = forest_scores(features, FOREST_TREES,
                               round(SUBSAMPLE_FRACTION * features.shape[0]),
                               int(rng.integers(0, 2**32 - 1)))
    shape = cube.shape[:2]

    print("Stage 4: Refine anomaly scores to supress false positives")
    refined_scores, passes = refine(
        raw_scores, shape, features, rng,
        local_trees = LOCAL_TREES,
        local_fraction = LOCAL_FRACTION,
        min_area_fraction = MIN_AREA_FRACTION,
        max_area_fraction = MAX_AREA_FRACTION,
        max_passes = MAX_PASSES)

    info = {**info, "energy_fraction": energy_fraction(kpca), "passes": passes}

    return raw_scores.reshape(shape), refined_scores.reshape(shape), info


def main() -> None:
    img = open_cube()
    n_rows, n_cols, n_bands = img.shape
    row_range_by_tile = tile_rows(n_rows, n_cols)

    print(f"running on {len(TILES)} tile(s): {TILES}\n")

    for tile in TILES:
        row_start, row_end = row_range_by_tile[tile]
        print(f"tile {tile}: rows {row_start}-{row_end}")

        cube = read_tile(img, row_start, row_end, range(n_bands))
        raw_scores, refined_scores, info = kifd(cube)
        print(f"  zeta={info['effective_zeta']}  energy={info['energy_fraction']:.4f}  "
              f"refine passes={info['passes']}")

        # Both variants: whether refine improves the target's rank needs the two to compare.
        print(f"  {save_score_map(raw_scores, tile, 'kifd', 'raw')}")
        print(f"  {save_score_map(refined_scores, tile, 'kifd', 'refined')}")

        show_scores(raw_scores, f"Tile {tile} KIFD global")
        show_scores(refined_scores, f"Tile {tile} KIFD refined: {info['passes']} passes")

    keep_open()


if __name__ == "__main__":
    main()
