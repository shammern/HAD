r'''Annotated regions of the Leknes tiles: the read side of regions.csv. '''

import csv
from pathlib import Path
from typing import NamedTuple

REGION_TABLE = Path(__file__).parents[2] / "Output" / "labels" / "regions.csv"


class Region(NamedTuple):
    """One annotated box."""
    tile: int
    row_start: int
    row_end: int
    col_start: int
    col_end: int
    category: str       # "target"
    region_class: str   # `class` in the CSV; a Python keyword, so renamed here
    confidence: str     # "high" or "low": how sure we are of the category itself
    truncated: bool     # the object is cut by a tile edge, so excluded from recall
    source: str         # "prior" = drawn from scene knowledge, not detector output
    notes: str
    date: str


def _parse(row: dict[str, str]) -> Region:
    """One CSV row as a Region; an empty `truncated` cell means not truncated."""
    return Region(
        tile = int(row["tile"]),
        row_start = int(row["row_start"]),
        row_end = int(row["row_end"]),
        col_start = int(row["col_start"]),
        col_end = int(row["col_end"]),
        category = row["category"],
        region_class = row["class"],
        confidence = row["confidence"],
        truncated = row["truncated"] not in ("", "0"),
        source = row["source"],
        notes = row["notes"],
        date = row["date"]
    )


def load() -> list[Region]:
    """Every annotated region, in file order."""
    if not REGION_TABLE.exists():
        raise SystemExit(f"no table at {REGION_TABLE}")

    with open(REGION_TABLE, newline = "", encoding = "utf-8") as file:
        return [_parse(row) for row in csv.DictReader(file)]


def select(tile: int | None = None, category: str | None = None,
           region_class: str | None = None, truncated: bool | None = None) -> list[Region]:
    """Regions matching every condition given; None means do not filter on that field."""
    regions = []

    for region in load():
        if tile is not None and region.tile != tile:
            continue
        if category is not None and region.category != category:
            continue
        if region_class is not None and region.region_class != region_class:
            continue
        if truncated is not None and region.truncated != truncated:
            continue

        regions.append(region)

    return regions


def targets(tile: int) -> list[Region]:
    """The scoreable targets of one tile: its `target` regions, truncated ones dropped.

    Excluded here, once, so every caller agrees on the denominator -- a box cut by a tile
    edge may have its real peak in the next tile.
    """
    return select(tile, category = "target", truncated = False)


def contains(region: Region, row: int, col: int) -> bool:
    """Whether a pixel falls inside the half-open box."""
    return (region.row_start <= row < region.row_end
            and region.col_start <= col < region.col_end)
