r'''KRX: Reed-Xiaoli HAD in the kernel PCA feature space.'''

import numpy as np
from numpy.typing import NDArray

from datamanager.scoremaps import save_score_map
from datamanager.tiles import RGB, open_cube, read_tile, stretch_rgb, tile_rows
from detectors.display import keep_open, show, show_scores
from detectors.features import energy_fraction, kpca_features, prepare
from detectors.regions import otsu_rarity_threshold, refine_regions
from detectors.RX import mahalanobis

TILES = [1, 14]                 # tile numbers to process
SEED = 0                        # seed for reproducibility

STANDARDISE = True              # Z-score each band before KPCA
KPCA_FIT_PIXELS = 2000          # Nystrom fit subset. Small value is faster but more noisy
KPCA_COMPONENTS = 100           # Zeta. Also the conditioning knob: see the module docstring
KPCA_GAMMA_FACTOR = 0.75        # Multiplier for median pairwise distance heuristic. High -> sharper definitions
TRANSFORM_CHUNK = 4096          # Chunk size, smaller chunks allow for more parralleization

MIN_AREA_FRACTION = 0.02        # Refine step: Skip area smaller than this
MAX_AREA_FRACTION = 0.25        # Refine step: Skip area larger than this
MAX_PASSES = 10                 # Refine step: No guaranteed termination


def krx_scores(cube: NDArray) -> tuple[NDArray, NDArray, dict[str, float]]:
    """Global and refined score maps against a Gaussian in the kernel feature space, plus
    the kernel diagnostics and the refinement pass count.

    The background is every pixel of the tile, the anomaly included, as in GRX, so the only
    thing separating this detector from that baseline is the space it works in.
    """
    spectra = prepare(cube, standardise = STANDARDISE)
    rng = np.random.default_rng(SEED)

    features, kpca, info = kpca_features(
        spectra, rng,
        fit_pixels = KPCA_FIT_PIXELS,
        n_components = KPCA_COMPONENTS,
        gamma_factor = KPCA_GAMMA_FACTOR,
        transform_chunk = TRANSFORM_CHUNK)

    scores = mahalanobis(features, features)
    rows, cols = cube.shape[:2]

    def local_gaussian(region_idx: NDArray) -> NDArray:
        return mahalanobis(features[region_idx], features[region_idx])

    refined_scores, passes = refine_regions(
        scores, (rows, cols), local_gaussian,
        min_area_fraction = MIN_AREA_FRACTION,
        max_area_fraction = MAX_AREA_FRACTION,
        max_passes = MAX_PASSES,
        threshold_of = otsu_rarity_threshold)

    info = {**info, "energy_fraction": energy_fraction(kpca), "passes": passes}

    return scores.reshape(rows, cols), refined_scores.reshape(rows, cols), info


def main() -> None:
    img = open_cube()
    n_rows, n_cols, n_bands = img.shape
    row_range_by_tile = tile_rows(n_rows, n_cols)

    print(f"running on {len(TILES)} tile(s): {TILES}\n")

    for tile in TILES:
        row_start, row_end = row_range_by_tile[tile]
        print(f"tile {tile}: rows {row_start}-{row_end}")

        show(stretch_rgb(read_tile(img, row_start, row_end, RGB)), f"Tile {tile} RGB")

        cube = read_tile(img, row_start, row_end, range(n_bands))
        scores, refined_scores, info = krx_scores(cube)
        print(f"  zeta={info['effective_zeta']}  energy={info['energy_fraction']:.4f}  "
              f"eigenvalue ratio={info['eigenvalue_ratio']:.3g}  "
              f"refine passes={info['passes']}")

        # Both variants: whether refine improves the target's rank needs the two to compare.
        print(f"  {save_score_map(scores, tile, 'krx', 'kpca')}")
        print(f"  {save_score_map(refined_scores, tile, 'krx', 'kpca_refined')}")

        show_scores(scores, f"Tile {tile} KRX (zeta {info['effective_zeta']})")
        show_scores(refined_scores, f"Tile {tile} KRX refined: {info['passes']} passes")

    keep_open()


if __name__ == "__main__":
    main()
