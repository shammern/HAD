r'''Figure display shared by every detector and the report figures.'''

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from numpy.typing import NDArray

from detectors.regions import tail_rarity

DISPLAY_FLOOR_TOP = 5.0        # pixels outside this top fraction of their map are drawn black
DISPLAY_CEIL_TOP = 1e-3        # pixels inside this top fraction saturate at the brightest colour
DISPLAY_GAMMA = 3.0            # > 1 darkens the middle of the range so the top pixels stand out
SCORE_CMAP = "inferno"
FIGURE_IN = (6, 6)             # figure size in inches


def draw_scores(ax: plt.Axes, scores: NDArray) -> None:
    norm = PowerNorm(DISPLAY_GAMMA, vmin=-np.log(DISPLAY_FLOOR_TOP), vmax=-np.log(DISPLAY_CEIL_TOP), clip=True)
    ax.imshow(tail_rarity(scores), cmap=SCORE_CMAP, norm=norm)


def window(title: str) -> plt.Axes:
    """One figure window; no in-image title, captions go in the report."""
    fig, ax = plt.subplots(figsize=FIGURE_IN)
    fig.canvas.manager.set_window_title(title)
    ax.axis("off")
    return ax


def show(image: NDArray, title: str, cmap: str | None = None) -> None:
    """Build one figure. Nothing appears until keep_open."""
    ax = window(title)
    ax.imshow(image, cmap=cmap)
    ax.figure.tight_layout()


def show_scores(scores: NDArray, title: str) -> None:
    """Build one score-map figure. Nothing appears until keep_open."""
    ax = window(title)
    draw_scores(ax, scores)
    ax.figure.tight_layout()


def keep_open() -> None:
    """Block until the windows are closed; a no-op headless, where show() warns."""
    if plt.get_fignums() and not matplotlib.get_backend().lower().startswith("agg"):
        plt.show()
