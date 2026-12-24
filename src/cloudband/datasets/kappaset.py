"""KappaSet, the Sentinel-2 L1C cloud and shadow masks of KappaZeta.

9,251 sub-tiles of 512x512 pixels from 1,038 products, all 13 bands at 10 m, with dense
masks (Domnich et al., Zenodo record 7100327, CC BY 4.0). It serves here only as a test
set: nothing is trained or chosen on it.

Facts taken from the record's page and README: one NetCDF file per sub-tile with one
variable per band (B01 to B12, B8A) and `Label`; bands divided by 65,535 and brought to
10 m with a sinc filter; label codes 0 undefined, 1 clear, 2 cloud shadow, 3
semi-transparent cloud, 4 cloud, 5 missing. The README does not say how the files carry
the product's name, so product_of falls back to the path, and check_tiles looks at real
files before the long run.
"""

from __future__ import annotations

import io
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cloudband.acquisition.remote_zip import Entry, Fetch, read_entries
from cloudband.datasets.cloudsen12 import NODATA_VALUE, Sample
from cloudband.train.protocol import L1C_BANDS

URL = "https://zenodo.org/records/7100327/files/kappaset.zip?download=1"
EXPECTED_TILES = 9251
EXPECTED_PRODUCTS = 1038
TILE_SIZE = 512
LABEL_VARIABLE = "Label"
STORED_SCALE = 65535.0

# KappaSet code -> CloudSEN12 code. Undefined and missing pixels are not scored.
LABEL_CODES = {0: NODATA_VALUE, 1: 0, 2: 3, 3: 2, 4: 1, 5: NODATA_VALUE}

_TILE = re.compile(r"(?:^|[/_])tile_(\d+)_(\d+)$")
_GRID = re.compile(r"(?<![A-Z0-9])T(\d{2}[A-Z]{3})(?![A-Z0-9])")
_TIME = re.compile(r"(?<!\d)(\d{8}T\d{6})(?!\d)")


@dataclass(frozen=True)
class Tile:
    """One sub-tile: where it is in the archive and the product it was cut from."""

    entry: Entry
    product: str
    # Whether product holds the grid square and the sensing time, and so can be compared
    # with the products of CloudSEN12+.
    identified: bool

    @property
    def path(self) -> str:
        return self.entry.path


def product_of(path: str) -> tuple[str, bool]:
    """The product of a sub-tile, as `T35VLF_20200505T142729` when the path tells it.

    Otherwise the path without the tile's own numbers, which still groups the sub-tiles
    of one product.
    """
    stem = path.removesuffix(".nc")
    prefix = _TILE.sub("", stem)
    grid, taken = _GRID.search(stem), _TIME.search(stem)
    if grid and taken:
        return f"T{grid[1]}_{taken[1]}", True
    return prefix, False


def tiles_of(entries: Sequence[Entry]) -> list[Tile]:
    """The sub-tiles of the archive, in stored order, without repeated ones."""
    tiles, seen = [], set()
    for entry in entries:
        if not entry.path.endswith(".nc") or "__MACOSX" in entry.path:
            continue
        product, identified = product_of(entry.path)
        numbers = _TILE.search(entry.path.removesuffix(".nc"))
        key = (product, numbers.groups()) if identified and numbers else entry.path
        if key in seen:
            continue
        seen.add(key)
        tiles.append(Tile(entry, product, identified))
    if not tiles:
        raise ValueError("no NetCDF file in the archive: its structure is not the documented one")
    return tiles


def cloudsen12_products(scenes: pd.Series) -> set[str]:
    """The s2_id column of CloudSEN12+ in the form of product_of.

    s2_id is the whole product name, S2A_MSIL1C_20190812T050701_N0208_R019_T45UVP_..., whose
    first time is the sensing start. A name that cannot be read is refused: an unread one
    would look like a product that KappaSet does not share.
    """
    read = scenes.map(product_of)
    unread = scenes[[not identified for _, identified in read]]
    if len(unread):
        raise ValueError(f"no grid square and time in {len(unread)} s2_id, as {unread.iloc[0]!r}")
    return {product for product, _ in read}


def read_tile(tile: Tile, content: bytes) -> Sample:
    """The 13 bands in the models' order, as Sentinel-2 numbers, and the mapped label.

    Pixels without data in any band carry NODATA_VALUE, which the normalisation leaves out.
    """
    import h5py

    with h5py.File(io.BytesIO(content), "r") as file:
        missing = [name for name in (*L1C_BANDS, LABEL_VARIABLE) if name not in file]
        if missing:
            raise ValueError(f"{tile.path}: variables {missing} not found among {sorted(file)}")
        label = np.squeeze(file[LABEL_VARIABLE][()])
        image = np.stack([np.squeeze(file[name][()]) for name in L1C_BANDS])
    if label.shape != (TILE_SIZE, TILE_SIZE) or image.shape[1:] != label.shape:
        raise ValueError(f"{tile.path}: bands {image.shape} and label {label.shape}")

    codes = np.unique(label)
    if not np.isin(codes, list(LABEL_CODES)).all():
        raise ValueError(f"{tile.path}: label codes {codes.tolist()} outside {list(LABEL_CODES)}")
    lookup = np.array([LABEL_CODES[code] for code in range(len(LABEL_CODES))], dtype=np.uint8)
    annotation = lookup[label.astype(np.int64)]

    image = np.nan_to_num(image.astype(np.float32), nan=0.0)
    if image.max() <= 1.0:
        image = np.round(image * STORED_SCALE)
    if image.min() < 0 or image.max() > STORED_SCALE:
        raise ValueError(f"{tile.path}: values from {image.min()} to {image.max()}")
    image = image.astype(np.uint16)
    image[:, (image == 0).all(axis=0)] = NODATA_VALUE
    return Sample(tile.path, image, annotation, tile.product)


def read_tiles(fetch: Fetch, tiles: Sequence[Tile]) -> list[Sample]:
    """Sub-tiles stored close together, from a single request."""
    contents = read_entries(fetch, [tile.entry for tile in tiles])
    return [read_tile(tile, content) for tile, content in zip(tiles, contents, strict=True)]


def check_tiles(fetch: Fetch, tiles: Sequence[Tile], count: int = 6) -> pd.DataFrame:
    """Read a few sub-tiles spread over the archive and describe them.

    read_tile already refuses a file without the bands, the size or the label codes that
    the README gives. The table is for the eye: typical values of a visible, an infrared
    and the cirrus band, and the share of each class.
    """
    names = {0: "clear", 1: "thick cloud", 2: "thin cloud", 3: "shadow", NODATA_VALUE: "not scored"}
    rows = []
    for position in np.linspace(0, len(tiles) - 1, min(count, len(tiles))).astype(int):
        [sample] = read_tiles(fetch, [tiles[position]])
        medians = {
            f"{band} median": float(np.median(sample.image[L1C_BANDS.index(band)]))
            for band in ("B04", "B8A", "B10")
        }
        shares = {
            f"{name} %": 100 * float((sample.annotation == code).mean())
            for code, name in names.items()
        }
        rows.append({"tile": sample.identifier, **medians, **shares})
    return pd.DataFrame(rows).set_index("tile")
