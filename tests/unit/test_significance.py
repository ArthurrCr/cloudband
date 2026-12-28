import itertools
import types

import numpy as np
import pandas as pd
import pytest
import torch

from cloudband.eval import operating_point as op
from cloudband.pipelines import boa_price, kappaset
from cloudband.pipelines import significance as pipeline
from cloudband.pipelines.kappaset import External
from cloudband.pipelines.phase2_eval import published_name
from tests.unit.test_boa_price import calibrated
from tests.unit.test_operating_point import ENSEMBLES, models
from tests.unit.test_phase2_evaluation import samples


def pixels(rng, rois, per_roi, recall, false_alarms, seeds=3):
    """[seed, patch, (tp, tn, fp, fn)] of patches of 1000 pixels, 120 of them shadow."""
    shape = (seeds, rois * per_roi)
    tp, fp = rng.binomial(120, recall, shape), rng.binomial(880, false_alarms, shape)
    counts = np.stack([tp, 880 - fp, fp, 120 - tp], axis=-1).astype(float)
    return counts, np.repeat([f"roi{r}" for r in range(rois)], per_roi)


def test_the_swap_test_is_the_exact_one_when_every_swap_can_be_listed():
    rng = np.random.default_rng(1)
    a, rois = pixels(rng, 5, 2, 0.8, 0.05, seeds=2)
    b, _ = pixels(rng, 5, 2, 0.7, 0.03, seeds=2)
    codes = pd.factorize(rois)[0]

    def difference(swapped):
        first = np.where(swapped[codes][None, :, None], b, a)
        second = np.where(swapped[codes][None, :, None], a, b)
        rows = [op.contrast([(1, first), (-1, second)], rois, draws=2)["diff"]]
        return rows[0].loc[list(op.TESTED)]

    every = pd.DataFrame([
        difference(np.array(s)) for s in itertools.product([False, True], repeat=5)
    ])
    exact = (every.abs() >= every.iloc[0].abs() - 1e-9).mean()
    got = op.swap_test(a, b, rois, draws=20_000)
    assert np.allclose(got[exact.index], exact, atol=0.015)


def test_equal_models_are_seldom_told_apart_and_different_ones_always():
    rng = np.random.default_rng(0)
    p = []
    for _ in range(60):
        a, rois = pixels(rng, 20, 2, 0.8, 0.05)
        b, _ = pixels(rng, 20, 2, 0.8, 0.05)
        p.append(op.swap_test(a, b, rois, draws=300))
    assert (pd.DataFrame(p) < 0.05).mean().max() < 0.15
    a, rois = pixels(rng, 20, 2, 0.9, 0.05)
    b, _ = pixels(rng, 20, 2, 0.7, 0.05)
    assert op.swap_test(a, b, rois, draws=999)["median BOA"] == pytest.approx(1 / 1000)


def test_patches_without_shadow_have_no_boa_and_are_left_out_of_its_test():
    rng = np.random.default_rng(3)
    a, rois = pixels(rng, 8, 3, 0.85, 0.05)
    b, _ = pixels(rng, 8, 3, 0.75, 0.05)
    for counts in (a, b):
        counts[:, ::3, 0] = counts[:, ::3, 3] = 0
    assert op.swap_test(a, b, rois, draws=500).notna().all()


def test_a_patch_without_the_class_counts_as_asked():
    """The third patch has no annotated pixel, so it never counts."""
    counts = {"tp": np.array([60, 0, 0]), "fn": np.array([40, 0, 0]),
              "tn": np.array([90, 150, 0]), "fp": np.array([10, 50, 0])}
    expected = {op.LEFT_OUT: np.nan, op.OTHER_RECALL: 75, op.FULL_RECALL: 87.5, op.NO_RECALL: 37.5}
    assert set(expected) == set(op.ABSENT)
    for absent, value in expected.items():
        assert np.allclose(op._boa(counts, absent), [75, value, np.nan], equal_nan=True)
        rest = {"tp": counts["tn"], "fn": counts["fp"], "tn": counts["tp"], "fp": counts["fn"]}
        assert np.allclose(op._boa(rest, absent), [75, value, np.nan], equal_nan=True)
    with pytest.raises(ValueError, match="absent"):
        op._boa(counts, "ignored")


def test_the_way_to_count_them_reaches_the_interval_and_the_test_of_the_median_only():
    rng = np.random.default_rng(5)
    a, rois = pixels(rng, 12, 3, 0.85, 0.05)
    b, _ = pixels(rng, 12, 3, 0.75, 0.05)
    a[:, ::3, 2] += 200
    for counts in (a, b):
        counts[:, ::3, 0] = counts[:, ::3, 3] = 0
    tables = {how: op.contrast([(1, a), (-1, b)], rois, draws=50, absent=how) for how in op.ABSENT}
    for how, table in tables.items():
        median = [
            np.median(np.nan_to_num(op._boa(dict(zip(("tp", "tn", "fp", "fn"),
                                                     np.moveaxis(x, -1, 0))), how), nan=-1)
                      [:, slice(None) if how != op.LEFT_OUT else np.arange(36) % 3 > 0], axis=1)
            for x in (a, b)
        ]
        assert table.loc["median BOA", "diff"] == pytest.approx((median[0] - median[1]).mean())
        others = table.drop("median BOA")
        assert np.allclose(others, tables[op.LEFT_OUT].drop("median BOA"))
        assert op.swap_test(a, b, rois, draws=99, absent=how).between(0, 1).all()
    assert len({round(t.loc["median BOA", "diff"], 6) for t in tables.values()}) > 1


def test_the_same_networks_share_the_seeds_that_are_drawn():
    """Seeds that differ much, and a second point always 5 points of recall above the first."""
    rng = np.random.default_rng(2)
    base, rois = pixels(rng, 30, 2, 0.5, 0.05, seeds=5)
    for seed, recall in enumerate((36, 48, 60, 72, 84)):
        base[seed, :, 0], base[seed, :, 3] = recall, 120 - recall
    moved = base.copy()
    moved[..., 0] += 6
    moved[..., 3] -= 6
    terms = [(1, moved), (-1, base)]
    apart = op.contrast(terms, rois, draws=400).loc["recall"]
    shared = op.contrast(terms, rois, draws=400, share_seeds=True).loc["recall"]
    assert np.allclose(shared, 5)
    assert apart["ci95 low"] < 0 < apart["ci95 high"]


def test_weighted_medians_are_the_medians_of_the_repeated_values():
    rng = np.random.default_rng(4)
    values = rng.normal(size=15).round(1)
    values[3] = np.nan
    weights = rng.integers(0, 4, (50, 15))
    weights[7] = 0
    got = op.weighted_medians(values, weights)
    for draw, row in enumerate(weights):
        repeated = np.repeat(values, row)
        repeated = repeated[~np.isnan(repeated)]
        expected = np.median(repeated) if len(repeated) else np.nan
        assert got[draw] == pytest.approx(expected, nan_ok=True)


def test_the_fall_of_the_best_bias_agrees_with_the_table_by_share():
    parts = [calibrated(share, patches=6, pixels=3000, seed=i)
             for i, share in enumerate((0.05, 0.3, 0.8))]
    counts = [np.concatenate(parts), np.concatenate(parts)]
    rois = [f"roi{i % 6}" for i in range(18)]
    table = op.by_share(counts, op.BIASES, "shadow", groups=3)
    fall = op.fall_with_share(counts, rois, op.BIASES, "shadow", groups=3, draws=50)
    assert fall["rarest"] == pytest.approx(table["best bias"].iloc[0])
    assert fall["most common"] == pytest.approx(table["best bias"].iloc[-1])
    assert 0 < fall["ci95 low"] <= fall["ci95 high"]


# ---- the tables ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def saved():
    data = {"validation": samples(count=6), "test": samples(count=8)}
    shadow = {
        (suffix, seed, split): op.sweep_models(data[split], models(seed=seed), ENSEMBLES)
        for suffix in ("", " ft") for seed in range(5) for split in data
    }
    cloud = {
        (seed, split): op.sweep_models(
            data[split], models(seed=seed), ENSEMBLES, experiment="cloud"
        )
        for seed in range(5) for split in data
    }

    def score(version):
        found = torch.log_softmax(models(seed=int(10 * version))["swin"].logits[0], dim=0)
        return lambda image: {published_name(version): found}

    published = {
        (version, split): op.sweep_scores(data[split], score(version), [published_name(version)])
        for version in pipeline.PUBLISHED_VERSIONS for split in data
    }
    test = shadow["", 0, "test"]
    names = [
        kappaset.member_name(m, suffix, s)
        for suffix in ("", " ft") for s in range(5) for m in pipeline.TRAINED
    ]
    counts = np.stack([
        shadow[suffix, s, "test"].of(m)
        for suffix in ("", " ft") for s in range(5) for m in pipeline.TRAINED
    ])
    external = External(op.Sweep(tuple(names), test.scenes, test.rois, test.biases, counts))
    return types.SimpleNamespace(
        shadow=shadow, cloud=cloud, published=published, external=external
    )


@pytest.fixture(autouse=True)
def few_draws(monkeypatch):
    monkeypatch.setattr(pipeline, "INTERVAL_DRAWS", 40)
    monkeypatch.setattr(op.swap_test, "__defaults__", (40, 0, op.LEFT_OUT))
    monkeypatch.setattr(op.fall_with_share, "__defaults__", (op.SHARE_GROUPS, 20, 0))


def test_the_gains_are_those_of_the_tables_of_the_article(saved):
    table = pipeline.table_gain(saved.shadow, saved.cloud, saved.published, saved.external)
    assert len(table) == 4 * 4 * 4
    control = boa_price.table_control(saved.shadow, saved.cloud)
    for setting, name in ((pipeline.SHADOW, "shadow"), (pipeline.CLOUD, "cloud")):
        for metric in ("recall", *op.TESTED):
            got = table["diff"].xs((setting, metric), level=("setting", "metric"))
            assert np.allclose(got, control.loc[name].loc[got.index, metric])
    points = boa_price.table_published(saved.published)["median BOA"].unstack("point")
    got = table["diff"].xs((pipeline.PUBLISHED, "median BOA"), level=("setting", "metric"))
    assert np.allclose(got, (points["best median BOA"] - points["as published"])[got.index])
    transfer = kappaset.table_bias_transfer(saved.external, saved.shadow)["F1"].unstack("point")
    got = table["diff"].xs((pipeline.KAPPASET, "F1"), level=("setting", "metric"))
    expected = transfer["best median BOA on CloudSEN12+"] - transfer["as trained"]
    assert np.allclose(got, expected[got.index])


def test_the_tables_take_the_way_to_count_patches_without_the_class(saved):
    sources = saved.shadow, saved.cloud, saved.published, saved.external
    for how in op.ABSENT[1:]:
        gains = pipeline.table_gain(*sources, absent=how)["diff"]
        for model in pipeline.TRAINED:
            moved, still = pipeline._trained(saved.shadow, saved.cloud, model, "shadow", how)
            medians = [
                np.median(op._boa(dict(zip(("tp", "tn", "fp", "fn"), np.moveaxis(x, -1, 0))), how),
                          axis=1).mean()
                for x in (moved, still)
            ]
            got = gains[pipeline.SHADOW, pipeline.LABELS[model], "median BOA"]
            assert got == pytest.approx(medians[0] - medians[1])
    left_out = pipeline.table_equal_recall(saved.shadow, saved.published, saved.external)["diff"]
    other = pipeline.table_equal_recall(
        saved.shadow, saved.published, saved.external, absent=op.NO_RECALL
    )["diff"]
    is_median = left_out.index.get_level_values("metric") == "median BOA"
    assert np.allclose(left_out[~is_median], other[~is_median])


def test_a_verdict_needs_the_interval_and_the_adjusted_test():
    table = pd.DataFrame({
        "diff": [3.0, 2.0, 0.1, 2.0], "ci95 low": [2.0, -0.2, -0.4, 1.0],
        "ci95 high": [4.0, 4.2, 0.6, 3.0], "p": [0.001, 0.001, 0.9, np.nan],
    })
    found = pipeline._verdicts(table)
    assert found["supported"].tolist()[:3] == [True, False, False]
    assert pd.isna(found["supported"].iloc[3])
    assert found["under 1 point"].tolist() == [False, False, True, False]
    assert found["p holm"].iloc[0] == pytest.approx(0.003)


def test_the_other_tables_cover_every_comparison(saved):
    cloudy = pipeline.table_shadow_minus_cloud(saved.shadow, saved.cloud)["diff"]
    gains = pipeline.table_gain(saved.shadow, saved.cloud, saved.published, saved.external)["diff"]
    for (model, metric), value in cloudy.items():
        expected = gains[pipeline.SHADOW, model, metric] - gains[pipeline.CLOUD, model, metric]
        assert value == pytest.approx(expected)

    equal = pipeline.table_equal_recall(saved.shadow, saved.published, saved.external)
    assert len(equal) == (3 + 5 + 5) * 4
    versions = boa_price.table_published_at_equal_recall(saved.published)["diff"]
    for pair in ("2.0 - 1.0", "3.0 - 2.0", "4.0 - 3.0"):
        assert equal["diff"][pipeline.PUBLISHED, pair, "precision"] == pytest.approx(
            versions["recall 80%", pair, "precision"]
        )

    fall = pipeline.table_fall_with_share(saved.shadow, saved.cloud, saved.external)
    assert len(fall) == 3 * 4 and np.allclose(fall["rarest"] - fall["most common"], fall["fall"])
