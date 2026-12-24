import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.figure import Figure

from cloudband.acquisition.remote_zip import list_entries
from cloudband.datasets import kappaset as files
from cloudband.datasets.cloudsen12 import NODATA_VALUE
from cloudband.eval import operating_point as op
from cloudband.pipelines import kappaset as pipeline
from cloudband.pipelines.operating_point import LOSSES, SPLITS
from cloudband.train.protocol import L1C_BANDS

h5py = pytest.importorskip("h5py")

SIZE = 16


@pytest.fixture(autouse=True)
def small_tiles(monkeypatch):
    monkeypatch.setattr(files, "TILE_SIZE", SIZE)


def label(seed=0):
    codes = np.random.default_rng(seed).integers(1, 5, (SIZE, SIZE)).astype(np.uint8)
    codes[0, 0], codes[0, 1] = 0, 5
    return codes


def tile_bytes(codes, scale=True, without=()):
    """A sub-tile whose B04 tells the label code, so a model can read it off."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        for index, band in enumerate(L1C_BANDS):
            values = 1000.0 * (index + 1) + (100.0 * codes if band == "B04" else 0.0)
            values = np.broadcast_to(values, codes.shape).copy()
            values[codes == 5] = 0
            if band not in without:
                stored = values / 65535 if scale else values
                file[band] = stored.astype(np.float32 if scale else np.uint16)
        file["Label"] = codes
    return buffer.getvalue()


def build_archive(names, seed=0):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        target.writestr("kappaset/README.txt", "text")
        for i, name in enumerate(names):
            target.writestr(name, tile_bytes(label(seed + i)))
    data = buffer.getvalue()
    return (lambda start, end: data[start:end]), len(data)


NAMES = [
    f"kappaset/05/T35VLF_2020050{day}T093041_tile_{x}_7.nc" for day in (1, 2, 3) for x in (4, 5)
]


@pytest.mark.parametrize("path, product, identified", [
    ("kappaset/05/T35VLF_20200505T142729_tile_10_12.nc", "T35VLF_20200505T142729", True),
    ("k/S2A_MSIL1C_20200505T093041_N0209_R136_T35VLF_20200505T113006.SAFE/tile_1_2.nc",
     "T35VLF_20200505T093041", True),
    ("kappaset/05/productA/tile_3_4.nc", "kappaset/05/productA", False),
    ("kappaset/05/17.nc", "kappaset/05/17", False),
])
def test_the_product_comes_from_the_path(path, product, identified):
    assert files.product_of(path) == (product, identified)


def test_products_of_cloudsen12_are_written_the_same_way():
    """The names are rows of the published table."""
    name = "S2A_MSIL1C_20190812T050701_N0208_R019_T45UVP_20190812T084926"
    assert files.cloudsen12_products(pd.Series([name])) == {"T45UVP_20190812T050701"}
    assert files.product_of("kappaset/May/T45UVP_20190812T050701_tile_4_7.nc")[0] in (
        files.cloudsen12_products(pd.Series([name]))
    )


def test_a_cloudsen12_name_that_cannot_be_read_is_refused():
    with pytest.raises(ValueError, match="s2_id"):
        files.cloudsen12_products(pd.Series(["S2A_MSIL1C_20190812"]))


def test_repeated_sub_tiles_and_other_files_are_left_out():
    fetch, size = build_archive([NAMES[0], NAMES[1], NAMES[0].replace("/05/", "/test/")])
    tiles = files.tiles_of(list_entries(fetch, size))
    assert [tile.path for tile in tiles] == NAMES[:2]


@pytest.mark.parametrize("scale", [True, False])
def test_a_sub_tile_has_the_bands_in_order_and_the_codes_of_cloudsen12(scale):
    fetch, size = build_archive(NAMES[:1])
    [tile] = files.tiles_of(list_entries(fetch, size))
    codes = label()
    sample = files.read_tile(tile, tile_bytes(codes, scale=scale))
    assert sample.roi_id == "T35VLF_20200501T093041"
    expected = {0: 99, 1: 0, 2: 3, 3: 2, 4: 1, 5: 99}
    for code, mapped in expected.items():
        assert (sample.annotation[codes == code] == mapped).all()
    present = codes != 5
    for index, band in enumerate(L1C_BANDS):
        extra = 100 * codes[present].astype(int) if band == "B04" else 0
        assert (sample.image[index][present] == 1000 * (index + 1) + extra).all()
    assert (sample.image[:, ~present] == NODATA_VALUE).all()


def test_a_file_unlike_the_readme_stops_the_run():
    fetch, size = build_archive(NAMES[:1])
    [tile] = files.tiles_of(list_entries(fetch, size))
    with pytest.raises(ValueError, match="B10"):
        files.read_tile(tile, tile_bytes(label(), without=("B10",)))
    codes = label()
    codes[3, 3] = 9
    with pytest.raises(ValueError, match="label codes"):
        files.read_tile(tile, tile_bytes(codes))


class Reader(torch.nn.Module):
    """Predicts the class that B04 tells, with noise on the scores."""

    def __init__(self, seed, right=True):
        super().__init__()
        self.seed, self.right = seed, right

    def forward(self, x):
        # after the normalisation B04 still orders the codes: clear, shadow, thin, thick
        levels = x[0, 3].unique()[-4:]
        order = [0, 3, 2, 1] if self.right else [1, 2, 3, 0]
        logits = torch.zeros(1, 4, *x.shape[-2:])
        for level, name in zip(levels, order, strict=True):
            logits[0, name][x[0, 3] == level] = 2.0
        generator = torch.Generator().manual_seed(self.seed)
        return logits + torch.randn(logits.shape, generator=generator)


def networks(right=True):
    return {
        pipeline.member_name(model, suffix, seed): Reader(100 * s + 10 * seed + m, right)
        for s, suffix in enumerate(LOSSES)
        for seed in pipeline.seeds()
        for m, model in enumerate(("regnety", "convnext", "swin"))
    }


@pytest.fixture
def small_shards(monkeypatch):
    monkeypatch.setattr(pipeline, "SHARD_TILES", 4)
    monkeypatch.setattr(pipeline, "REQUEST_TILES", 2)


def scored(tmp_path, names=NAMES):
    fetch, size = build_archive(names)
    tiles = pipeline.listing(tmp_path, fetch, size)
    sent = []
    pipeline.score(
        tiles, tmp_path, lambda block: files.read_tiles(fetch, block), networks, "cpu",
        saved=sent.extend, log=lambda text: None,
    )
    return tiles, sent, fetch


def test_shards_are_saved_one_by_one_and_not_scored_again(tmp_path, small_shards):
    tiles, sent, fetch = scored(tmp_path)
    assert sent == [pipeline.shard_path(tmp_path, 0), pipeline.shard_path(tmp_path, 1)]

    def refused(*args):
        raise AssertionError("nothing is left to read or load")

    pipeline.score(tiles, tmp_path, refused, refused, "cpu", log=lambda text: None)

    before = op.Sweep.load(sent[1]).counts
    sent[1].unlink()
    read = []

    def reader(block):
        read.extend(tile.path for tile in block)
        return files.read_tiles(fetch, block)

    pipeline.score(tiles, tmp_path, reader, networks, "cpu", log=lambda text: None)
    assert read == NAMES[4:]
    assert np.array_equal(op.Sweep.load(sent[1]).counts, before)


def test_the_run_stops_when_the_models_do_not_find_clouds(tmp_path, small_shards):
    fetch, size = build_archive(NAMES)
    tiles = pipeline.listing(tmp_path, fetch, size)
    with pytest.raises(RuntimeError, match="cloud BOA"):
        pipeline.score(
            tiles, tmp_path, lambda block: files.read_tiles(fetch, block),
            lambda: networks(right=False), "cpu", log=lambda text: None,
        )
    assert not pipeline.shard_path(tmp_path, 0).exists()


def test_products_that_trained_the_models_leave_the_tables(tmp_path, small_shards):
    tiles, _, _ = scored(tmp_path)
    shared = {"T35VLF_20200502T093041"}
    external = pipeline.load(tiles, tmp_path, shared)
    assert external.counts.scenes == (*NAMES[:2], *NAMES[4:])
    everything = pipeline.load(tiles, tmp_path, set())
    kept = [0, 1, 4, 5]
    assert np.array_equal(
        external.of("ocm", " ft", 2), everything.of("ocm", " ft", 2)[kept]
    )
    summary = pipeline.table_listing(tiles, shared | {"T35VLF_20190101T000000"})
    assert summary["products"] == summary["products named in the files"] == 3
    assert summary["products also in CloudSEN12+ train or validation"] == 1
    assert summary["sub-tiles of those products, left out"] == 2
    assert summary["products in a grid square of CloudSEN12+ train or validation"] == 3


def test_tables_and_figures(tmp_path, small_shards):
    tiles, _, _ = scored(tmp_path)
    external = pipeline.load(tiles, tmp_path, set())

    def like_cloudsen12(suffix, seed):
        names = ("regnety", "convnext", "swin", "ocm")
        counts = np.stack([external.of(name, suffix, seed) for name in names])
        return op.Sweep(names, external.counts.scenes, external.products, external.biases, counts)

    cloudsen12 = {(suffix, seed, split): like_cloudsen12(suffix, seed)
                  for suffix in LOSSES for seed in pipeline.seeds() for split in SPLITS}

    classes = pipeline.table_classes(external)
    assert classes["% of pixels"].sum() == pytest.approx(100)
    assert (classes["sub-tiles with the class"] == len(NAMES)).all()

    trained = pipeline.table_as_trained(external)
    assert len(trained) == 2 * 2 * 4 and trained.notna().all().all()

    transfer = pipeline.table_bias_transfer(external, cloudsen12)
    assert len(transfer) == 2 * 4 * 5
    for metric in ("median BOA", "F1"):
        wide = transfer[metric].unstack("point")
        # the same data on both sides: what the validation picks is the best there is
        best = wide[f"best {metric} on KappaSet"]
        assert np.allclose(wide[f"best {metric} on CloudSEN12+"], best)
        assert (best >= wide["as trained"] - 1e-9).all()

    loss = pipeline.table_loss_at_equal_recall(external)
    direct = [
        op.curve(external.of("swin", " ft", s), external.biases).loc[0.0, "precision"]
        - op.curve(external.of("swin", "", s), external.biases).loc[0.0, "precision"]
        for s in pipeline.seeds()
    ]
    swin = loss.loc[("Swin-T + UPerNet 13 bands", "as trained", "precision"), "diff"]
    assert swin == pytest.approx(np.mean(direct))
    assert "BOA per product" in loss.index.get_level_values(-1)

    architecture = pipeline.table_architecture_at_equal_recall(external)
    parts = architecture["diff"].unstack("OCM - Swin")
    change = parts["Focal Tversky"] - parts["cross entropy"]
    assert np.allclose(parts["change with the loss"], change)

    assert isinstance(pipeline.figure_curves(external), Figure)
    assert isinstance(pipeline.figure_bias(external, cloudsen12), Figure)


def test_missing_cloudsen12_sweeps_name_the_notebook_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="operating_point_l1c13_molab.py"):
        pipeline.cloudsen12_sweeps(tmp_path)
