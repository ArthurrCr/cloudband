import types

import numpy as np
import pytest

from cloudband.eval import operating_point as op
from cloudband.pipelines import local_limit as pipeline
from cloudband.pipelines import trade_off
from cloudband.pipelines.kappaset import External
from cloudband.pipelines.l1c13_eval import LABELS, TRAINED
from tests.unit.test_significance import few_draws, saved  # noqa: F401


def test_a_grid_square_never_falls_on_both_sides():
    products = ["T1_a", "T1_b", "T2_a", "T3_a", "T3_a", "T4_a", "T5_a"]
    units = pipeline.squares(products)
    assert units.tolist() == ["T1", "T1", "T2", "T3", "T3", "T4", "T5"]
    places, half = pipeline.halves(units, splits=50)
    assert half == 2 and places.shape == (50, 7)
    for split in places:
        first = split < half
        assert not set(units[first]) & set(units[~first])
        assert len(set(units[first])) == half
    assert len({tuple(p) for p in places}) > 10


def test_a_smaller_sample_is_part_of_the_first_half():
    places, half = pipeline.halves([f"T{i}" for i in range(20)], splits=30)
    assert (places < 4).sum(axis=1).tolist() == [4] * 30
    assert ((places < 4) <= (places < half)).all()


def test_the_choice_is_the_one_of_the_limit_on_the_tiles_that_choose():
    rng = np.random.default_rng(0)
    counts = rng.integers(1, 500, (30, len(op.BIASES), 3, 3)).astype(np.int32)
    scores = trade_off.patch_scores(counts)
    places, half = pipeline.halves([f"T{i}" for i in range(30)], splits=6)
    weights = (places < half).astype(np.float32)
    got = pipeline.choose(pipeline.curves(scores, weights))
    for split, at in enumerate(got):
        inside = weights[split] > 0
        shadow, mask = (
            np.median(scores[k][inside][:, pipeline.ALONG], axis=0) for k in ("shadow", "mask")
        )
        allowed = np.flatnonzero(mask >= mask[0] - pipeline.MAIN_LIMIT)
        assert at == allowed[shadow[allowed].argmax()]


def test_the_other_ways_add_up_the_tiles_and_the_pixels():
    rng = np.random.default_rng(1)
    counts = rng.integers(1, 500, (12, len(op.BIASES), 3, 3)).astype(np.int32)
    counts[3, :, 1:] = 0  # only clear: its mask has no score, but its pixels count
    boa = trade_off.patch_scores(counts)["mask"]
    weights = np.ones((1, 12), dtype=np.float32)
    ways = pipeline.other_ways(counts, boa, weights)
    b = pipeline.ALONG[4]
    assert ways[pipeline.MEAN][0, 4] == pytest.approx(np.nanmean(boa[:, b]), rel=1e-6)
    pooled = trade_off.patch_scores(counts.sum(axis=0, keepdims=True))["mask"][0, b]
    assert ways[pipeline.PIXELS][0, 4] == pytest.approx(pooled)


@pytest.fixture(scope="module")
def found(saved):  # noqa: F811
    old = saved.external.counts
    names = tuple(f"T{i // 2}_{p}" for i, p in enumerate(old.rois))
    external = External(op.Sweep(old.models, old.scenes, names, old.biases, old.counts))
    both = pipeline.tables(saved.shadow, external, splits=25)
    return types.SimpleNamespace(changes=both[0], failures=both[1])


def test_the_tables_hold_every_network_source_and_way(found):
    names = [LABELS[m] for m in TRAINED]
    assert set(found.changes.index.get_level_values("model")) == set(names)
    assert len(found.changes) == len(names) * 2 * 5
    assert (found.changes["ci95 low"] <= found.changes["ci95 high"]).all()
    share = found.failures.filter(like="(%)")
    assert ((share >= 0) & (share <= 100)).all().all()
    assert (found.failures["mask loses over 1 (%)"]
            <= found.failures["mask loses over 0.5 (%)"]).all()


def test_the_two_tables_agree_on_the_whole_half(found):
    half = found.failures.index.get_level_values("squares that choose").max()
    whole = found.failures.xs(half, level="squares that choose")
    here = found.changes.xs(pipeline.HERE, level="bias from")["mean"]
    for score in ("shadow", "mask"):
        got = here.xs((score, pipeline.MEDIAN), level=("score", "way"))
        assert np.allclose(got.loc[whole.index], whole[score])
