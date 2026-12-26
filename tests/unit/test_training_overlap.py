import numpy as np
import pandas as pd
import pytest

from cloudband.eval import operating_point as op
from cloudband.pipelines import boa_price
from cloudband.pipelines import training_overlap as overlap
from cloudband.pipelines.phase2_eval import published_name
from tests.unit.test_boa_price import calibrated

DEGREE = overlap.METRES_PER_DEGREE


def row(name, roi, square, day, east=0.0, north=0.0, label="high", size=509, split="test"):
    """A patch east and north metres from the point (10, 0)."""
    return {
        "tortilla:id": name, "roi_id": roi, "label_type": label, "real_proj_shape": size,
        "tortilla:data_split": split,
        "s2_id": f"S2A_MSIL1C_202001{day:02d}T100000_N0208_R019_T{square}_20200101T120000",
        "stac:centroid": f"POINT ({10 + east / DEGREE} {north / DEGREE})",
    }


@pytest.fixture
def index():
    return pd.DataFrame([
        row("apart", "R1", "31UAA", 1),
        row("by-roi", "R2", "31UBB", 2, east=5e5),
        row("by-square", "R3", "31UCC", 3, east=1e6),
        row("by-image", "R4", "31UDD", 4, east=2e6),
        row("s1", "R2", "40UXX", 9, east=9e6, label="scribble", split="train"),
        row("s2", "R8", "41UXX", 9, east=1e6 + 5000, north=5000, label="scribble"),
        row("s3", "R9", "31UDD", 4, east=2e6 + 50000, label="scribble", split="validation"),
        row("k1", "R7", "31UAA", 7, east=12600, size=2000, split="train"),
        row("n1", "R1", "31UAA", 1, label="nolabel"),
    ])


def test_each_sign_is_found_and_nothing_else(index):
    test = index[:4]
    others = overlap.sources(index)
    assert [len(t) for t in others.values()] == [3, 1]
    marked = overlap.marks(test, others)
    ground = marked[overlap.SCRIBBLE, "same ground"]
    assert ground.tolist() == [False, True, True, False]
    assert marked[overlap.SCRIBBLE, "same image"].tolist() == [False, False, False, True]
    assert marked[overlap.SCRIBBLE, "same grid square"].tolist() == [False, False, False, True]
    # 12.6 km away: past half the sum of the sides, 12.545 km
    assert not marked[overlap.TWO_K, "same ground"].any()
    assert marked[overlap.TWO_K, "same grid square"].tolist() == [True, False, False, False]
    table = overlap.table_marks(marked, others)
    assert table.loc[overlap.SCRIBBLE, "same ground"] == 2
    assert table.loc[overlap.TWO_K, "expected"] == 847
    assert overlap.marked_scenes(marked, overlap.SIGNS[:2]) == ["by-roi", "by-square", "by-image"]


def test_squares_that_overlap_across_the_date_line():
    test, other = np.array([[179.99, 0.0]]), np.array([[-179.99, 0.0]])
    assert overlap._overlapping(test, other, 5090).tolist() == [True]
    assert overlap._overlapping(test, other, 2000).tolist() == [False]


def test_kappaset_is_read_by_product_only(index):
    test = index[:4]
    product = overlap._products(test["s2_id"]).iloc[0]
    tiles = [type("T", (), {"product": product, "identified": True})()]
    marked = overlap.marks(test, {}, tiles)
    assert (overlap.KAPPASET, "same ground") not in marked
    assert marked[overlap.KAPPASET, "same image"].tolist() == [True, False, False, False]
    assert pd.isna(overlap.table_marks(marked, {}).loc[overlap.KAPPASET, "same ground"])


def test_an_unread_centre_or_product_is_refused(index):
    broken = index[:4].assign(**{"stac:centroid": "somewhere"})
    with pytest.raises(ValueError, match="unread centre"):
        overlap.marks(broken, overlap.sources(index))


def test_the_versions_are_compared_again_without_the_marked_patches(monkeypatch):
    monkeypatch.setattr(op.contrast, "__defaults__", (20, 0))
    counts = np.concatenate([calibrated(0.2, patches=4, pixels=2000, seed=i) for i in range(5)])
    scenes = tuple(f"s{i}" for i in range(20))
    rois = tuple(f"r{i // 2}" for i in range(20))
    published = {
        (v, split): op.Sweep((published_name(v),), scenes, rois, op.BIASES,
                             np.roll(counts, int(v), axis=0)[None])
        for v in boa_price.PUBLISHED_VERSIONS for split in ("validation", "test")
    }
    marked = pd.DataFrame(
        {(overlap.SCRIBBLE, s): [i < n for i in range(20)]
         for s, n in zip(overlap.SIGNS, (0, 4, 19), strict=True)},
        index=pd.Index(scenes, name="scene"),
    )
    marked.columns.names = ["source", "sign"]
    table = overlap.table_versions_without(published, marked)
    names = list(dict.fromkeys(table.index.get_level_values("test patches")))
    assert [n.split("(")[-1] for n in names] == ["all 20 patches", "20 patches)", "16 patches)"]
    whole, same, fewer = (table.loc[n, "diff"] for n in names)
    assert np.allclose(whole, same) and not np.allclose(whole, fewer)
