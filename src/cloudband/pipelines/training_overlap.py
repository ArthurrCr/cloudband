"""Do the published OmniCloudMask weights share ground or images with our test split?

DIVERGENCES D20, item 5. Version 4.0 trained on the scribble patches and on the 2k patches
of CloudSEN12, from their train, validation and test splits; the notebook published with the
3.0 weights lists them too. Versions 3.0 and 4.0 also trained on KappaSet. Every patch is
known by its ROI, its Sentinel-2 product and its centre, all in the dataset index, so no
image is read.

A test patch is marked by three signs, from the strongest to the weakest:

- "same ground": a training patch of the same ROI, or whose square overlaps this one;
- "same image": a training patch cut from the same Sentinel-2 product, anywhere in it;
- "same grid square": a training patch of the same 110 km square of the Sentinel-2 grid.

KappaSet names the product of a sub-tile but not its place in it, so for KappaSet the first
sign cannot be read.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

import numpy as np
import pandas as pd

from cloudband.datasets import cloudsen12 as dataset
from cloudband.datasets.kappaset import Tile, product_of
from cloudband.pipelines.boa_price import (
    PublishedSweeps,
    table_published_at_equal_recall,
)

CENTRE_COLUMN = "stac:centroid"
SIGNS = ("same ground", "same image", "same grid square")
SCRIBBLE, TWO_K, KAPPASET = "CloudSEN12+ scribble", "CloudSEN12+ 2k", "KappaSet"
# Images of the sources over the three splits at one level: half of the 20,000 and 1,694
# pairs, L1C and L2A, in the card of the 4.0 training data.
EXPECTED_PATCHES = {SCRIBBLE: 10_000, TWO_K: 847}
SIZES = {SCRIBBLE: dataset.PATCH_509, TWO_K: dataset.PATCH_2000}
METRES_PER_DEGREE = 111_320.0
PIXEL_METRES = 10.0


def sources(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The two CloudSEN12+ sources in the index, every split."""
    return {
        SCRIBBLE: dataset.select(table, label_type="scribble", patch_shape=dataset.PATCH_509),
        TWO_K: dataset.select(table, patch_shape=dataset.PATCH_2000),
    }


def _centres(table: pd.DataFrame) -> np.ndarray:
    """(longitude, latitude) of each patch, from "POINT (lon lat)"."""
    dataset.require_columns(table, [CENTRE_COLUMN])
    found = table[CENTRE_COLUMN].astype(str).str.extract(
        r"POINT\s*\(\s*(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s*\)"
    )
    if found.isna().any(axis=None):
        raise ValueError(f"unread centre: {table[CENTRE_COLUMN][found[0].isna()].iloc[0]!r}")
    return found.to_numpy(dtype=float)


def _overlapping(test: np.ndarray, other: np.ndarray, reach: float) -> np.ndarray:
    """Test centres with another centre within reach metres on both axes.

    Two squares that point north overlap when their centres are closer than half the sum
    of their sides on both axes. The patches follow the UTM grid, turned a few degrees at
    most from north, so a patch counted here may only touch the other.
    """
    found = np.zeros(len(test), dtype=bool)
    for index, (longitude, latitude) in enumerate(test):
        east = (other[:, 0] - longitude + 180) % 360 - 180
        east = east * METRES_PER_DEGREE * np.cos(np.radians(latitude))
        north = (other[:, 1] - latitude) * METRES_PER_DEGREE
        found[index] = ((np.abs(east) < reach) & (np.abs(north) < reach)).any()
    return found


def _products(scenes: pd.Series) -> pd.Series:
    read = scenes.astype(str).map(product_of)
    unread = scenes[[not identified for _, identified in read]]
    if len(unread):
        raise ValueError(f"no grid square and time in {len(unread)} s2_id, as {unread.iloc[0]!r}")
    return read.map(lambda pair: pair[0])


def marks(
    test: pd.DataFrame, others: Mapping[str, pd.DataFrame], tiles: Sequence[Tile] = ()
) -> pd.DataFrame:
    """True where a test patch shows a sign: one row per patch, columns (source, sign)."""
    products = _products(test[dataset.SCENE_COLUMN])
    squares = products.str.split("_").str[0]
    centres = _centres(test)
    columns = {}
    for source, table in others.items():
        theirs = _products(table[dataset.SCENE_COLUMN])
        reach = (dataset.PATCH_509 + SIZES[source]) / 2 * PIXEL_METRES
        ground = test[dataset.ROI_COLUMN].isin(set(table[dataset.ROI_COLUMN])).to_numpy()
        columns[source, SIGNS[0]] = ground | _overlapping(centres, _centres(table), reach)
        columns[source, SIGNS[1]] = products.isin(set(theirs)).to_numpy()
        columns[source, SIGNS[2]] = squares.isin(set(theirs.str.split("_").str[0])).to_numpy()
    if len(tiles):
        theirs = {tile.product for tile in tiles if tile.identified}
        columns[KAPPASET, SIGNS[1]] = products.isin(theirs).to_numpy()
        columns[KAPPASET, SIGNS[2]] = squares.isin({p.split("_")[0] for p in theirs}).to_numpy()
    table = pd.DataFrame(columns, index=pd.Index(test[dataset.ID_COLUMN], name="scene"))
    table.columns.names = ["source", "sign"]
    return table


def table_marks(marked: pd.DataFrame, others: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Test patches that show each sign, by source, with the size of each source."""
    table = marked.sum().unstack("sign").reindex(columns=list(SIGNS))
    sizes = {source: len(rows) for source, rows in others.items()}
    table.insert(0, "patches of the source", pd.Series(sizes))
    table.insert(1, "expected", pd.Series(EXPECTED_PATCHES))
    table["test patches"] = len(marked)
    return table.astype("Int64")


def marked_scenes(marked: pd.DataFrame, signs: Collection[str]) -> list[str]:
    """Test patches that show any of the signs, for any source."""
    chosen = marked.loc[:, marked.columns.get_level_values("sign").isin(list(signs))]
    return list(marked.index[chosen.any(axis=1)])


def table_versions_without(published: PublishedSweeps, marked: pd.DataFrame) -> pd.DataFrame:
    """Each published version minus an older one, on every test patch and without the ones
    that show the first sign, then the first two, then any.

    A step that would leave fewer than a tenth of the patches is skipped.
    """
    tables = {f"all {len(marked)} patches": table_published_at_equal_recall(published)}
    for last in range(1, len(SIGNS) + 1):
        out = marked_scenes(marked, SIGNS[:last])
        left = len(marked) - len(out)
        name = f"without {', '.join(SIGNS[:last])} ({left} patches)"
        if left >= len(marked) / 10:
            tables[name] = table_published_at_equal_recall(published, leave_out=out)
    return pd.concat(tables, names=["test patches"])
