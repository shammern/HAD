"""Corrections applied to a raw cube before a detector sees it."""

import numpy as np
from numpy.typing import NDArray

DARK_OFFSET = 88.0   # additive sensor offset in the flight data, in DN, measured once


def remove_dark(cube: NDArray, offset: float = DARK_OFFSET) -> NDArray:
    """Subtract the dark-current offset, returning float64."""
    # Negatives are kept: the residual noise is symmetric about zero, and clipping would
    # bias exactly the low-signal pixels that are the main false-alarm source.
    return np.asarray(cube, dtype = np.float64) - offset


def normalise(spectra: NDArray) -> NDArray:
    """Divide each spectrum in (pixels, bands) by its Euclidean length, leaving only shape.

    Discarding brightness makes a detector respond to material rather than illumination.
    The spectra then lie on a sphere, so the covariance stays full rank.
    """
    return spectra / (np.linalg.norm(spectra, axis = 1, keepdims = True) + 1e-12)
