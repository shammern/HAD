r'''The feature map a detector sees instead of raw bands.'''

from typing import cast

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.spatial.distance import pdist
from sklearn.decomposition import KernelPCA
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import KernelCenterer, StandardScaler

from datamanager.preprocess import normalise


def prepare(cube: NDArray, *, standardise: bool) -> NDArray:
    """A cube as pixel spectra: normalised, and optionally Z-scored per band."""
    flat = normalise(cube.reshape(-1, cube.shape[-1]).astype(np.float32))
    return StandardScaler().fit_transform(flat) if standardise else flat


def rbf_gamma(sample: NDArray, *, gamma_factor: float) -> float:
    """Kernel width from the data itself: a factor times the inverse median squared
    pairwise distance."""
    median_squared_euclidean = np.median(pdist(sample, metric = "sqeuclidean"))
    return gamma_factor * 0.5 / median_squared_euclidean


def kpca_features(spectra: NDArray, rng: np.random.Generator, *, fit_pixels: int,
                  n_components: int, gamma_factor: float, transform_chunk: int
                  ) -> tuple[NDArray, KernelPCA, dict[str, float]]:
    """Map every pixel into the kernel PCA feature space.

    Fit on a random subset of `fit_pixels` pixels, since fitting on all of them is far too
    expensive, then project every pixel in chunks of `transform_chunk` so the kernel matrix
    never has to fit in memory at once. Draws exactly once from `rng`, for the fit subset.
    """
    n_pixels = spectra.shape[0]
    fit_sample = spectra[rng.choice(n_pixels, size = fit_pixels, replace = False)]

    gamma = rbf_gamma(fit_sample, gamma_factor = gamma_factor)
    kpca = KernelPCA(n_components = n_components, kernel = "rbf", gamma = gamma)
    kpca.fit(fit_sample)

    chunks = cast(list[NDArray], Parallel(n_jobs = -1, prefer = "threads")(
        delayed(kpca.transform)(spectra[start: start + transform_chunk])
        for start in range(0, n_pixels, transform_chunk)
    ))
    features = np.concatenate(chunks, axis = 0).astype(np.float32)

    # Each projection's variance is its eigenvalue, so the eigenvalue ratio is the
    # condition number a detector whitening these features divides by. KRX needs it.
    eigenvalues = kpca.eigenvalues_
    info = {
        "gamma": gamma,
        "effective_zeta": features.shape[1],
        "eigenvalue_ratio": float(eigenvalues.max() / eigenvalues.min())
    }
    return features, kpca, info


def energy_fraction(kpca: KernelPCA) -> float:
    """Share of the fit kernel's energy kept by the retained components."""
    # Only the top eigenvalues are kept, so the total comes from the centred kernel's trace.
    kernel = rbf_kernel(kpca.X_fit_, gamma = kpca.gamma)
    total_energy = np.trace(KernelCenterer().fit_transform(kernel))
    return float(kpca.eigenvalues_.sum() / total_energy)
