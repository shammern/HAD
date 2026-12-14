r'''The isolation forest half of KIFD'''

import numpy as np
from joblib import parallel_backend
from numpy.typing import NDArray

from sklearn.ensemble import IsolationForest

from detectors.regions import refine_regions


def forest_scores(features: NDArray, trees: int, max_samples: int, seed: int) -> NDArray:
    """One anomaly score per pixel (n,), higher meaning isolated after fewer splits.

    Serves both the global forest and the local ones in `refine`.
    """
    model = IsolationForest(
        n_estimators = trees,
        max_samples = max_samples,
        random_state = seed,
        n_jobs = -1
    )
    model.fit(features)

    with parallel_backend("threading", n_jobs = -1):
        return -model.score_samples(features)


def refine(scores: NDArray, shape: tuple[int, int], features: NDArray,
           rng: np.random.Generator, *, local_trees: int, local_fraction: float,
           min_area_fraction: float, max_area_fraction: float,
           max_passes: int) -> tuple[NDArray, int]:
    """Re-score large anomaly candidates with their own local forests.

    A forest grown on `local_fraction` of a region's own pixels gives typical pixels there
    long paths and low scores, while anything unusual within the region keeps a high one.
    Returns the refined scores (N,) and how many passes the loop ran.
    """
    def local_forest(region_idx: NDArray) -> NDArray:
        max_samples = max(1, round(local_fraction * len(region_idx)))
        return forest_scores(features[region_idx], local_trees, max_samples,
                             int(rng.integers(0, 2**32 - 1)))

    return refine_regions(scores, shape, local_forest,
                          min_area_fraction = min_area_fraction,
                          max_area_fraction = max_area_fraction,
                          max_passes = max_passes)
