import numpy as np
import pytest

from cloudband.eval import operating_point as op
from cloudband.pipelines import final_mask as fm
from cloudband.pipelines import significance
from cloudband.pipelines.phase2_eval import PUBLISHED_VERSIONS, library_label
from tests.unit.test_boa_price import calibrated
from tests.unit.test_significance import few_draws, saved  # noqa: F401

ZERO = int(np.flatnonzero(op.BIASES == 0)[0])


@pytest.fixture
def counts():
    rng = np.random.default_rng(0)
    return [rng.integers(0, 500, (12, len(op.BIASES), 3, 3)).astype(np.int32) for _ in range(2)]


def test_cloud_and_shadow_are_one_class_and_their_mix_up_costs_nothing(counts):
    positions = [ZERO, ZERO + 5]
    got = fm.invalid_at(counts, positions)
    for seed, position in enumerate(positions):
        c = counts[seed][:, position]
        assert np.array_equal(got[seed, :, 0], c[:, 1:, 1:].sum(axis=(1, 2)))
        assert np.array_equal(got[seed, :, 1], c[:, 0, 0])
        assert np.array_equal(got[seed, :, 2], c[:, 0, 1:].sum(axis=1))
        assert np.array_equal(got[seed, :, 3], c[:, 1:, 0].sum(axis=1))


def test_the_median_boa_of_the_mask_is_the_one_of_clear(counts):
    rois = [f"roi{i % 4}" for i in range(12)]
    positions = [ZERO, ZERO]
    mask = op.contrast([(1, fm.invalid_at(counts, positions))], rois, draws=5)["diff"]
    clear = op.contrast([(1, op.shadow_at(counts, positions, "clear"))], rois, draws=5)["diff"]
    assert mask["median BOA"] == pytest.approx(clear["median BOA"])
    assert mask["F1"] != pytest.approx(clear["F1"])


def test_the_share_of_clear_pixels_called_shadow(counts):
    c = counts[0][:, ZERO, op.CLEAR].sum(axis=0)
    got = op._pooled(fm.clear_called_shadow(counts[:1], [ZERO]).sum(axis=1))["recall"][0]
    assert got == pytest.approx(100 * c[op.SHADOW] / c.sum())


def test_the_final_mask_covers_every_model_and_its_clear_cost_agrees(saved):  # noqa: F811
    table = fm.table_final_mask(saved.shadow, saved.published, saved.external)
    assert len(table) == (4 + 4 + 4) * 4
    cost = fm.table_clear_cost(saved.shadow, saved.published, saved.external)
    recall = table["diff"].xs("recall", level="metric")
    left = cost["change"].xs("cloud and shadow left in", level="quantity")
    assert np.allclose(left, -recall[left.index])
    removed = cost.xs("clear pixels removed", level="quantity")
    called = cost.xs("clear pixels called shadow", level="quantity")
    assert (removed["before"] >= called["before"] - 1e-9).all()
    assert (removed["ci95 low"] <= removed["ci95 high"]).all()


def test_the_curves_of_the_mask_pass_through_its_table(saved):  # noqa: F811
    curves = fm.table_curves(saved.shadow, saved.published, mask=True)
    table = fm.table_final_mask(saved.shadow, saved.published, saved.external)["diff"]
    for setting, model, validation, _, _ in fm.cases(saved.shadow, saved.published):
        if setting != significance.PUBLISHED:
            continue
        bias = op.BIASES[fm.chosen(validation)[0]]
        for metric in ("recall", "median BOA", "F1"):
            change = curves.loc[(model, bias), metric] - curves.loc[(model, 0.0), metric]
            assert change == pytest.approx(table[setting, model, metric], nan_ok=True)


def test_the_gain_at_the_bias_of_the_benchmark_is_the_one_of_the_article(saved):  # noqa: F811
    split = fm.table_split_gain(saved.shadow, saved.published)["diff"]
    gains = significance.table_gain(
        saved.shadow, saved.cloud, saved.published, saved.external
    )["diff"]
    for setting in (significance.SHADOW, significance.PUBLISHED):
        for (model, metric), value in gains[setting].items():
            assert split[model, "best median BOA", metric] == pytest.approx(value)


def test_at_the_same_recall_the_values_are_read_between_two_biases():
    counts = calibrated(0.1, patches=8, pixels=4000)
    curve = op.curve(counts, op.BIASES)
    codes = np.arange(8) % 4
    got = fm._along_recall(counts, codes, np.ones((1, 4)), [80.0])
    below, above = curve[curve["recall"] <= 80].iloc[-1], curve[curve["recall"] > 80].iloc[0]
    for metric in ("precision", "median BOA"):
        low, high = sorted((below[metric], above[metric]))
        assert low - 1e-9 <= got[metric][0, 0] <= high + 1e-9


def test_exact_recall_compares_each_pair_at_each_recall(saved):  # noqa: F811
    table = fm.table_exact_recall(saved.shadow, saved.published, recalls=(50.0, 80.0), draws=20)
    assert len(table) == 5 * 2 * 3
    a, b, c = (table["diff"].xs(f"{library_label(x)} - {library_label(y)}", level="comparison")
               for x, y in zip(PUBLISHED_VERSIONS[1:], PUBLISHED_VERSIONS[:-1], strict=True))
    whole = table["diff"].xs(
        f"{library_label(PUBLISHED_VERSIONS[-1])} - {library_label(PUBLISHED_VERSIONS[0])}",
        level="comparison",
    )
    assert np.allclose(a + b + c, whole)


def test_the_bias_to_lead_is_the_smallest_that_passes_the_best_model(saved):  # noqa: F811
    table = fm.table_bias_to_lead(saved.shadow, saved.published)
    assert table["median BOA"].is_monotonic_decreasing and len(table) == 8
    best = table["median BOA"].max()
    for setting, model, _, test, _ in fm.cases(saved.shadow, saved.published):
        curve = sum(op.curve(c, op.BIASES)["median BOA"] for c in test) / len(test)
        bias = table.loc[model, "bias to lead"]
        before = curve[(curve.index >= 0) & (curve.index < (np.inf if np.isnan(bias) else bias))]
        assert (before <= best).all(), (setting, model)
        assert np.isnan(bias) or curve[bias] > best


def test_a_calibrated_model_has_its_optimum_where_the_share_says():
    share = 0.1
    curve = op.curve(calibrated(share, patches=4, pixels=60_000), op.BIASES).reset_index()
    curve = curve.assign(model="calibrated", **{"class": "shadow"})
    row = fm.table_optimum(curve, {"shadow": share}).iloc[0]
    assert row["expected"] == pytest.approx(np.log(9))
    assert row["best"] == pytest.approx(row["expected"], abs=0.35)


@pytest.mark.parametrize(("share", "worth"), [(0.096, 0.20), (0.376, 1.12)])
def test_what_three_points_of_precision_are_worth(share, worth):
    assert fm.boa_worth(79, 82, 80, share) == pytest.approx(worth, abs=0.01)
    pixels = 1e6
    positive = share * pixels
    tp = 0.8 * positive
    boa = [
        50 * (0.8 + 1 - (tp / p - tp) / (pixels - positive)) for p in (0.79, 0.82)
    ]
    assert fm.boa_worth(79, 82, 80, share) == pytest.approx(boa[1] - boa[0])
