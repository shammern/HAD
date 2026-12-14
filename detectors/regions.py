r'''Refinement: re-score each large candidate region against a model of that region alone.'''

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.stats import rankdata


def otsu_threshold(scores: NDArray, bins: int = 256) -> float:
    """Otsu's cut: the histogram split whose two groups differ most in mean."""
    histogram, edges = np.histogram(scores, bins)
    histogram = histogram.astype(np.float64)
    bin_centers = (edges[:-1] + edges[1:]) / 2

    weight_bg = np.cumsum(histogram)
    weight_fg = weight_bg[-1] - weight_bg

    sum_total = np.cumsum(histogram * bin_centers)
    mean_bg = sum_total / np.where(weight_bg == 0, 1, weight_bg)
    mean_fg = (sum_total[-1] - sum_total) / np.where(weight_fg == 0, 1, weight_fg)

    between_class_variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

    return bin_centers[np.argmax(between_class_variance)]


def tail_rarity(scores: NDArray) -> NDArray:
    """-ln(fraction of pixels scoring at least this), as `evaluate.tail_log`."""
    # Duplicated there so detectors do not depend on evaluation.
    return -np.log(rankdata(-scores, method = "average").reshape(scores.shape) / scores.size)


def otsu_rarity_threshold(scores: NDArray) -> float:
    """Otsu's cut taken on tail rarity, returned in the original score units.

    Otsu assumes the two groups separate in the units it is handed, and the detectors do not
    agree on units: Mahalanobis scores are heavy tailed, so the cut lands far out in the tail
    and leaves only fragments above it -- on tile 1 the largest was 4533 px against a 9063 px
    floor, so no region qualified and KRX never refined. Ranking the pixels first makes
    `min_area_fraction` mean the same thing for both detector families.
    """
    # The transform is monotone, so the highest score below the cut selects the same pixels.
    rarity = tail_rarity(scores)
    below = scores[rarity <= otsu_threshold(rarity)]
    return float(below.max()) if below.size else float(scores.min())


def refine_regions(scores: NDArray, shape: tuple[int, int],
                   rescore: Callable[[NDArray], NDArray], *,
                   min_area_fraction: float, max_area_fraction: float, max_passes: int,
                   threshold_of: Callable[[NDArray], float] = otsu_threshold
                   ) -> tuple[NDArray, int]:
    """Re-score candidate regions in the size band against themselves, until none qualifies.

    `rescore` takes the flat indices of one region and returns that region's new scores;
    `threshold_of` chooses the cut, `otsu_rarity_threshold` for a detector whose scores Otsu
    handles badly. Returns the refined scores (N,) and how many passes the loop ran.

    The pass limit is a safeguard, not a convergence criterion: the threshold is recomputed
    every pass, so a region can qualify again and the loop may never settle on its own.
    """
    scores = scores.copy()
    n_pixels = scores.size
    min_area = min_area_fraction * n_pixels
    max_area = max_area_fraction * n_pixels

    passes = 0
    for passes in range(1, max_passes + 1):
        threshold = threshold_of(scores)

        # 8-connectivity, matching evaluate.CONNECTIVITY: refine and the metric must agree
        # on what one region is, or refine re-scores a different object than the rank names.
        labeled_map, n_components = ndimage.label(scores.reshape(shape) > threshold,
                                                  structure = np.ones((3, 3)))
        sizes = np.bincount(labeled_map.ravel())

        qualifying = [label for label in range(1, n_components + 1)
                      if min_area < sizes[label] <= max_area]

        if not qualifying:
            passes -= 1
            break

        for label in qualifying:
            region_idx = np.flatnonzero(labeled_map.ravel() == label)
            scores[region_idx] = rescore(region_idx)

    return scores, passes
