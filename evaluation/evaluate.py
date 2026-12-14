r'''Scoring the detectors: a score map in, a ranked cluster list and one metric out.'''

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from numpy.typing import NDArray
from scipy import ndimage
from scipy.stats import rankdata

from datamanager.scoremaps import load_score_map
from datamanager.tiles import brightness_tile, quicklook
from evaluation import labels

OUT_DIR = Path(__file__).parents[2] / "Output" / "evaluation"

DETECTOR = "kifd"            # which cached score maps main() scores
VARIANT = "refined"
TILES = [1, 14]              # tile numbers to score

SEED_PERCENTILE = 99.5       # a cluster must hold at least one pixel above this
GROW_PERCENTILE = 97.0       # a cluster's extent grows down to this
CLUSTER_RANK_GAMMA = 0.25    # 0 = rank on peak alone, 1 = roughly integrated excess rarity
CONNECTIVITY = 8             # 4 splits objects touching at a corner, 8 keeps them together
MIN_CLUSTER_PIXELS = 2       # a single pixel is noise, not an object
DARK_PERCENTILE = 20.0       # drop candidates peaking in this darkest fraction of the tile
PLOT_TOP_K = 50              # clusters drawn on the overlay figure
FIGURE_IN = (10, 10)         # overlay figure size in inches
FIGURE_DPI = 150             # 476 px over 10 in needs this to keep a 2 px cluster visible
CLUSTER_COLOR = "cyan"       # cluster outlines; must not collide with TARGET_COLOR
TARGET_COLOR = "lime"        # annotated target boxes
SCORE_CMAP = "gray"          # rarity background; keep it neutral so GROW_TINT reads as tint
GROW_TINT = (1.0, 0.0, 0.0)  # pixels above the grow threshold, on the score background
GROW_TINT_ALPHA = 0.35       # low enough to read the score map through the tint


# --------------------------------- clusters ------------------------------------------

class Cluster(NamedTuple):
    """One detected anomaly: a connected region of elevated score, with its statistics."""
    rank: int            # 1 = highest ranked cluster in this map
    row: int             # the peak pixel, tile-local
    col: int
    peak: float          # tail rarity, not detector output
    size: int            # pixel count
    score: float         # the combined ranking score
    row_start: int       # bounding box, half-open, matching labels.Region
    row_end: int
    col_start: int
    col_end: int
    mask: NDArray        # bool, shaped (row_end - row_start, col_end - col_start)


def tail_log(scores: NDArray) -> NDArray:
    """A score map as tail rarity in nats: -ln(fraction of pixels scoring at least this).

    This is what makes the ranking scale-free. Mahalanobis scores (GRX/TRX/KRX) are unbounded
    and heavy tailed while forest scores (IFD/KIFD) are compressed into (0, 1], so one gamma
    would trade peak against size differently for each family. Rarity depends only on the
    rank order of the pixels, so any monotone change to a detector's scores changes nothing.

    Ties take average ranks. Plain percentiles saturate at 1, which makes the peaks of seeded
    clusters indistinguishable and collapses the ranking to a ranking by size.
    """
    at_least = rankdata(-scores, method = "average").reshape(scores.shape)
    return -np.log(at_least / scores.size)


def thresholds(rarity: NDArray) -> tuple[float, float]:
    """The seed and grow levels, in the rarity units `tail_log` returns."""
    return (float(np.percentile(rarity, SEED_PERCENTILE)),
            float(np.percentile(rarity, GROW_PERCENTILE)))


def cluster_score(peak: float, size: int, grow_threshold: float) -> float:
    """The quantity clusters are ranked by: (peak - grow_threshold) * size ** gamma.

    At gamma = 1 this approximates the cluster's integrated excess rarity over the grow level.
    """
    return (peak - grow_threshold) * size ** CLUSTER_RANK_GAMMA


def clusters(scores: NDArray, tile: int) -> list[Cluster]:
    """Every cluster of a score map, sorted by descending `score`, ranks 1..n.

    `tile` is required rather than optional so the overlay figure and the metric cannot
    disagree about which candidates exist; it is used only for the tile's brightness.

    Hysteresis: label the grow mask, then keep only components holding a seed pixel. That one
    `np.unique` is the whole hysteresis step, and it is what stops mildly-elevated terrain
    from spawning clusters of its own while still letting a real object grow to full extent.
    """
    rarity = tail_log(scores)
    seed_threshold, grow_threshold = thresholds(rarity)

    structure = ndimage.generate_binary_structure(2, 1 if CONNECTIVITY == 4 else 2)
    labeled, n_labels = ndimage.label(rarity > grow_threshold, structure = structure)

    if n_labels == 0:
        return []

    seeded_labels = np.unique(labeled[rarity > seed_threshold])
    seeded_labels = seeded_labels[seeded_labels > 0]

    label_sizes = np.bincount(labeled.ravel(), minlength = n_labels + 1)
    kept_labels = [int(label_id) for label_id in seeded_labels
                   if label_sizes[label_id] >= MIN_CLUSTER_PIXELS]

    if not kept_labels:
        return []

    peaks = ndimage.maximum(rarity, labeled, kept_labels)
    peak_positions = ndimage.maximum_position(rarity, labeled, kept_labels)
    boxes = ndimage.find_objects(labeled)

    # DARK_PERCENTILE = 0 disables the filter: skip loading the brightness map entirely.
    brightness = brightness_tile(tile) if DARK_PERCENTILE > 0 else None
    dark_threshold = (float(np.percentile(brightness, DARK_PERCENTILE))
                      if brightness is not None else None)

    found = []

    for label_id, peak, peak_position in zip(kept_labels, peaks, peak_positions):
        peak_row, peak_col = peak_position

        # L2 normalisation amplifies a dark pixel's noise into a confident spectral shape,
        # which every detector scores highly. Over tiles 1 and 14 no KIFD or KRX target
        # cluster peaks below the 32nd brightness percentile. Judged at the same pixel
        # `labels.contains` matches a target box against.
        if brightness is not None and brightness[peak_row, peak_col] < dark_threshold:
            continue

        row_slice, col_slice = boxes[label_id - 1]
        size = int(label_sizes[label_id])

        found.append(Cluster(
            rank = 0,                      # assigned after the sort, which is what ranks
            row = int(peak_row),
            col = int(peak_col),
            peak = float(peak),
            size = size,
            score = cluster_score(float(peak), size, grow_threshold),
            row_start = row_slice.start,
            row_end = row_slice.stop,
            col_start = col_slice.start,
            col_end = col_slice.stop,
            mask = labeled[row_slice, col_slice] == label_id
        ))

    ordered = sorted(found, key = lambda one: one.score, reverse = True)
    return [cluster._replace(rank = rank)
            for rank, cluster in enumerate(ordered, start = 1)]


def plot_clusters(scores: NDArray, tile: int, tag: str = "",
                  background: str = "scores") -> Path:
    """Draw the top PLOT_TOP_K clusters over the tile's quicklook or over the score map.

    The only honest check that the two percentiles are sane: a summary number cannot tell you
    that one cluster has swallowed half a shoreline or a swath edge.

    The "scores" background is drawn in rarity. A linear greyscale over the raw range is
    unreadable for the RX family -- on KRX tile 1, 99% of the tile fell in the darkest tenth
    of the ramp, against 53% for KIFD -- so rarity is what makes the figures comparable.
    """
    if background not in ("quicklook", "scores"):
        raise ValueError(f"background must be 'quicklook' or 'scores', got {background!r}")

    ranked = clusters(scores, tile)
    found = ranked[:PLOT_TOP_K]
    rarity = tail_log(scores)
    seed_threshold, grow_threshold = thresholds(rarity)

    OUT_DIR.mkdir(parents = True, exist_ok = True)

    figure, axes = plt.subplots(figsize = FIGURE_IN)

    if background == "quicklook":
        axes.imshow(quicklook(tile))
    else:
        axes.imshow(rarity, cmap = SCORE_CMAP)
        tint = np.zeros(scores.shape + (4,))
        tint[..., 0:3] = GROW_TINT
        tint[..., 3] = np.where(rarity > grow_threshold, GROW_TINT_ALPHA, 0.0)
        axes.imshow(tint)

    for cluster in found:
        outline = np.pad(cluster.mask, 1, constant_values = False).astype(float)
        axes.contour(outline, levels = [0.5],
                     extent = (cluster.col_start - 1, cluster.col_end,
                               cluster.row_start - 1, cluster.row_end),
                     colors = CLUSTER_COLOR, linewidths = 1.0)

        axes.text(cluster.col, cluster.row, str(cluster.rank),
                  color = CLUSTER_COLOR, fontsize = 7, ha = "center", va = "center",
                  path_effects = [patheffects.withStroke(linewidth = 2,
                                                         foreground = "black")])

    annotated = labels.select(tile = tile)
    for region in annotated:
        axes.add_patch(Rectangle(
            (region.col_start - 0.5, region.row_start - 0.5),
            region.col_end - region.col_start,
            region.row_end - region.row_start,
            fill = False,
            edgecolor = TARGET_COLOR,
            linewidth = 1.5
        ))

    # No in-image title, so the figure can go in the report as is; the caption carries it.
    print(f"tile {tile} {tag}  top {len(found)} of {len(ranked)} ranked clusters, "
          f"seed p{SEED_PERCENTILE} = {seed_threshold:.4f}, "
          f"grow p{GROW_PERCENTILE} = {grow_threshold:.4f} nats of rarity, "
          f"gamma {CLUSTER_RANK_GAMMA}")
    above_grow = int((rarity > grow_threshold).sum())
    kept_pixels = sum(one.size for one in ranked)
    axes.set_xlabel(f"{len(annotated)} annotated region(s)"
                    + (f"   |   {above_grow} px above grow, {kept_pixels} px in ranked "
                       f"clusters, {above_grow - kept_pixels} dropped"
                       if background == "scores" else ""))

    suffix = "_scores" if background == "scores" else ""
    path = OUT_DIR / f"tile_{tile:03d}{'_' + tag if tag else ''}_clusters{suffix}.png"
    figure.savefig(path, dpi = FIGURE_DPI, bbox_inches = "tight")
    plt.close(figure)

    print(f"wrote {path}\n")
    return path


# --------------------------------- target cluster rank -------------------------------

class TargetRank(NamedTuple):
    """Where one target sits in the ranked cluster list of its tile."""
    tile: int
    region_class: str
    rank: int | None          # None = no cluster landed in the box at all
    n_clusters: int           # the denominator, so a rank reads as "3 of 47"
    false_before: int | None  # false candidates ranked above it; None when undetected


def target_ranks(found: Sequence[Cluster], tile: int) -> list[TargetRank]:
    """One TargetRank per scoreable target of a tile, worst rank last, misses at the end.

    `rank - 1` is not the false alarm count once a tile holds more than one target: the
    clusters above a target include the other targets' clusters, which are detections.
    Truncated boxes count as targets here although they are not scored, so a cluster peaking
    on a target cut by the tile edge is never charged as a false alarm.
    """
    target_boxes = labels.select(tile, category = "target")

    def is_target_cluster(cluster: Cluster) -> bool:
        return any(labels.contains(region, cluster.row, cluster.col)
                   for region in target_boxes)

    # False candidates strictly above each rank, so the lookup below is a single index.
    false_above = [0]
    for cluster in sorted(found, key = lambda one: one.rank):
        false_above.append(false_above[-1] + (0 if is_target_cluster(cluster) else 1))

    ranks = []

    for region in labels.targets(tile):
        inside = [cluster for cluster in found
                  if labels.contains(region, cluster.row, cluster.col)]
        best = min(inside, key = lambda one: one.rank) if inside else None

        ranks.append(TargetRank(
            tile = tile,
            region_class = region.region_class,
            rank = best.rank if best is not None else None,
            n_clusters = len(found),
            false_before = false_above[best.rank - 1] if best is not None else None
        ))

    return sorted(ranks, key = lambda one: (one.rank is None, one.rank or 0))


def summarise_ranks(ranks: Sequence[TargetRank]) -> dict[str, float]:
    """How many targets, how many detected, and the median and worst of rank and
    `false_before`."""
    detected = [one.rank for one in ranks if one.rank is not None]
    false_before = [one.false_before for one in ranks if one.false_before is not None]

    return {
        "n_targets": float(len(ranks)),
        "n_detected": float(len(detected)),
        "median_rank": float(np.median(detected)) if detected else float("nan"),
        "worst_rank": float(max(detected)) if detected else float("nan"),
        "median_false_before": (float(np.median(false_before)) if false_before
                                else float("nan")),
        "worst_false_before": float(max(false_before)) if false_before else float("nan")
    }


def format_ranks(ranks: Sequence[TargetRank]) -> str:
    """Target ranks for the terminal, one line per target plus a summary line."""
    if not ranks:
        return "no target regions"

    lines = []

    for one in ranks:
        name = one.region_class or "target"

        if one.rank is None:
            lines.append(f"tile {one.tile} {name}: NOT DETECTED "
                         f"({one.n_clusters} clusters)")
        else:
            lines.append(f"tile {one.tile} {name}: cluster rank {one.rank} "
                         f"of {one.n_clusters}, {one.false_before} false before")

    summary = summarise_ranks(ranks)
    lines.append(f"  {summary['n_detected']:.0f} of {summary['n_targets']:.0f} detected, "
                 f"median rank {summary['median_rank']:.1f}, "
                 f"worst {summary['worst_rank']:.1f}, "
                 f"median false before {summary['median_false_before']:.1f}, "
                 f"worst {summary['worst_false_before']:.1f}")

    return "\n".join(lines)


def main() -> None:
    """Report target cluster ranks and write an overlay figure for every tile in TILES."""
    print(f"=== {DETECTOR} {VARIANT}")

    pooled: list[TargetRank] = []

    for tile in TILES:
        scores = load_score_map(tile, DETECTOR, VARIANT)
        found = clusters(scores, tile)
        ranks = target_ranks(found, tile)
        pooled.extend(ranks)

        summary = summarise_ranks(ranks)
        print(f"tile {tile}: {len(found)} clusters, "
              f"{summary['n_detected']:.0f} of {summary['n_targets']:.0f} targets detected")
        if ranks:
            print(format_ranks(ranks))

        plot_clusters(scores, tile, tag = f"{DETECTOR}_{VARIANT}")

    print(f"pooled over {len(TILES)} tile(s):")
    print(format_ranks(pooled))


if __name__ == "__main__":
    main()
