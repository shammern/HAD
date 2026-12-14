r'''TRX: truncated Reed-Xiaoli HAD, on the leading principal components of a tile.'''

import numpy as np
from numpy.typing import NDArray

from datamanager.preprocess import normalise
from datamanager.scoremaps import save_score_map
from datamanager.tiles import RGB, open_cube, read_tile, stretch_rgb, tile_rows
from detectors.display import keep_open, show, show_scores
from detectors.regions import otsu_rarity_threshold, refine_regions
from detectors.RX import mahalanobis

TILES = [1, 14]                 # tile numbers to process
COMPONENTS = 10                 # leading principal components the background model keeps
MIN_AREA_FRACTION = 0.03        # smallest share of the tile a region must hold to be refined
MAX_AREA_FRACTION = 0.25        # largest; above this the region is background, not a candidate
MAX_PASSES = 10                 # refinement pass limit; 0 turns refinement off


def truncated_mahalanobis(spectra: NDArray, background: NDArray,
                          components: int) -> tuple[NDArray, float]:
    """Score against `background` on its leading components only.

    Returns the scores and the share of the covariance's total energy those components carry.
    This is a rank-`components` pseudo-inverse written out directly, sum_i z_i^2 / lambda_i
    over the kept components, so keeping every one recovers `RX.mahalanobis` exactly.
    """
    n_bands = background.shape[1]
    assert 0 < components <= n_bands, f"{components} components asked of {n_bands} bands"

    mean_spectrum = background.mean(axis = 0)
    centred_background = background - mean_spectrum
    covariance = centred_background.T @ centred_background / len(centred_background)

    # eigh returns them ascending, so the leading components are the last ones.
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    kept_values = eigenvalues[-components:]
    kept_vectors = eigenvectors[:, -components:]

    assert kept_values.min() > 0, \
        f"smallest kept eigenvalue is {kept_values.min():.3g}; the background is rank deficient"

    projections = (spectra - mean_spectrum) @ kept_vectors
    scores = (projections ** 2 / kept_values).sum(axis = 1)

    return scores, float(kept_values.sum() / eigenvalues.sum())


def trx_scores(cube: NDArray) -> tuple[NDArray, NDArray, float, int]:
    """Truncated RX score maps, global and refined, plus the kept energy and pass count.

    The global background includes the anomaly, as in GRX. A qualifying region holds at least
    MIN_AREA_FRACTION of the tile, hundreds of times COMPONENTS, so its covariance keeps the
    rank `truncated_mahalanobis` asserts it needs.
    """
    rows, cols, bands = cube.shape
    spectra = normalise(cube.reshape(-1, bands))

    scores, energy = truncated_mahalanobis(spectra, spectra, COMPONENTS)

    def local_truncated_gaussian(region_idx: NDArray) -> NDArray:
        region = spectra[region_idx]
        region_scores, _ = truncated_mahalanobis(region, region, COMPONENTS)
        return region_scores

    refined_scores, passes = refine_regions(
        scores, (rows, cols), local_truncated_gaussian,
        min_area_fraction = MIN_AREA_FRACTION,
        max_area_fraction = MAX_AREA_FRACTION,
        max_passes = MAX_PASSES,
        threshold_of = otsu_rarity_threshold)

    return scores.reshape(rows, cols), refined_scores.reshape(rows, cols), energy, passes


def self_check() -> None:
    """Keeping every component must reproduce `RX.mahalanobis`, which inverts directly."""
    generator = np.random.default_rng(0)
    spectra = generator.normal(size = (200, 12))

    full, full_energy = truncated_mahalanobis(spectra, spectra, spectra.shape[1])
    assert np.allclose(full, mahalanobis(spectra, spectra)), \
        "truncation at full rank disagrees with RX.mahalanobis"
    assert np.isclose(full_energy, 1.0), f"full rank kept {full_energy:.6f} of the energy"

    truncated, part_energy = truncated_mahalanobis(spectra, spectra, 4)
    assert np.all(truncated <= full + 1e-9), "a truncated distance cannot exceed the full one"
    assert 0.0 < part_energy < 1.0, f"kept energy {part_energy:.6f} is not a proper share"


def main() -> None:
    self_check()

    img = open_cube()
    n_rows, n_cols, n_bands = img.shape
    row_range_by_tile = tile_rows(n_rows, n_cols)

    print(f"strip {n_rows} x {n_cols} x {n_bands}, {len(row_range_by_tile)} tiles")
    print(f"running on {len(TILES)} tile(s): {TILES}, {COMPONENTS} components\n")

    for tile in TILES:
        row_start, row_end = row_range_by_tile[tile]
        print(f"tile {tile}: rows {row_start}-{row_end}")

        show(stretch_rgb(read_tile(img, row_start, row_end, RGB)), f"Tile {tile} RGB")

        cube = read_tile(img, row_start, row_end, range(n_bands))
        scores, refined_scores, energy, passes = trx_scores(cube)
        print(f"  energy={energy:.4f}  refine passes={passes}")

        print(f"  {save_score_map(scores, tile, 'trx', 'norm')}")
        print(f"  {save_score_map(refined_scores, tile, 'trx', 'norm_refined')}")

        show_scores(scores, f"Tile {tile} TRX")
        show_scores(refined_scores, f"Tile {tile} TRX refined: {passes} passes")

    keep_open()


if __name__ == "__main__":
    main()
