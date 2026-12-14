r'''Global Reed-Xiaoli HAD: one Gaussian background estimated from every pixel of the tile.'''

import numpy as np
from numpy.typing import NDArray

from datamanager.preprocess import normalise
from datamanager.scoremaps import save_score_map
from datamanager.tiles import RGB, open_cube, read_tile, stretch_rgb, tile_rows
from detectors.display import keep_open, show, show_scores

TILES = [1, 14]                # tile numbers to process


def mahalanobis(spectra: NDArray, background: NDArray) -> NDArray:
    """Score every spectrum against the mean and covariance of `background`.

    Inverted directly: L2 normalisation places the spectra on a sphere, so the covariance
    keeps full rank -- all 158 eigenvalues at a condition number near 1e6, where a truncated
    pseudo-inverse agrees with a direct inverse to one part in 1e10.
    """
    mean_spectrum = background.mean(axis = 0)
    centred_background = background - mean_spectrum

    covariance = centred_background.T @ centred_background / len(centred_background)
    precision = np.linalg.inv(covariance)

    centred_spectra = spectra - mean_spectrum
    return ((centred_spectra @ precision) * centred_spectra).sum(axis = 1)


def rx_scores(cube: NDArray) -> NDArray:
    """Global RX score map on normalised spectra, shaped (rows, cols).

    The background includes the anomaly, so a bright anomaly inflates the covariance along
    its own direction and partly hides itself. Left standing: it is the characteristic
    weakness of the global model, which the other detectors each address in their own way.
    """
    rows, cols, bands = cube.shape
    spectra = normalise(cube.reshape(-1, bands))
    return mahalanobis(spectra, spectra).reshape(rows, cols)


def main() -> None:
    img = open_cube()
    n_rows, n_cols, n_bands = img.shape
    row_range_by_tile = tile_rows(n_rows, n_cols)

    print(f"strip {n_rows} x {n_cols} x {n_bands}, {len(row_range_by_tile)} tiles")
    print(f"running on {len(TILES)} tile(s): {TILES}\n")

    for tile in TILES:
        row_start, row_end = row_range_by_tile[tile]
        print(f"tile {tile}: rows {row_start}-{row_end}")

        show(stretch_rgb(read_tile(img, row_start, row_end, RGB)), f"Tile {tile} RGB")

        cube = read_tile(img, row_start, row_end, range(n_bands))
        scores = rx_scores(cube)

        print(f"  {save_score_map(scores, tile, 'rx', 'norm')}")
        show_scores(scores, f"Tile {tile} GRX")

    keep_open()


if __name__ == "__main__":
    main()
