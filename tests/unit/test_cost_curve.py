import numpy as np
import pytest

from cloudband.eval import operating_point as op
from cloudband.pipelines import cost_curve as cc
from cloudband.pipelines import final_mask as fm
from tests.unit.test_boa_price import calibrated
from tests.unit.test_significance import few_draws, saved  # noqa: F401

ZERO = int(np.flatnonzero(op.BIASES == 0)[0])


def test_the_two_errors_are_those_of_the_mask():
    counts = np.random.default_rng(0).integers(0, 500, (12, len(op.BIASES), 3, 3))
    _, _, fp, fn = np.moveaxis(fm.invalid_at([counts], [ZERO])[0], -1, 0)
    got = cc.mask_errors(counts)[:, ZERO]
    assert np.array_equal(got[:, 0], fp)
    assert np.array_equal(got[:, 1], fn)


@pytest.mark.parametrize("price", [1.0, 3.0, 9.0])
def test_a_calibrated_model_is_cheapest_at_the_log_of_the_price(price):
    errors = cc.mask_errors(calibrated(0.1, patches=8)).sum(axis=0)
    assert op.BIASES[cc.cheapest(errors, [price])[0]] == pytest.approx(np.log(price), abs=0.35)


def test_the_boa_over_all_pixels_picks_what_its_price_picks():
    counts = calibrated(0.1, patches=8).sum(axis=0, keepdims=True)
    annotated = counts[0, 0].sum(axis=1)
    price = cc.implied_price(annotated[op.SHADOW] / annotated.sum())
    by_boa = op.curve(counts, op.BIASES)["median BOA"].idxmax()
    # without cloud, the shadow against the rest is the mask against clear
    assert op.BIASES[cc.cheapest(cc.mask_errors(counts)[0], [price])[0]] == by_boa


def test_the_cheapest_among_equals_is_the_closest_to_the_arg_max():
    flat = np.ones((len(op.BIASES), 2))
    assert list(cc.cheapest(flat, [1.0, 5.0])) == [ZERO, ZERO]


def test_the_crossing_is_where_the_cheapest_bias_reaches_the_wanted_one():
    errors = cc.mask_errors(calibrated(0.1, patches=8)).sum(axis=0).astype(float)
    price = float(cc._crossing(errors, 1.0))
    i = int(np.flatnonzero(cc.FINE_PRICES == price)[0])
    before, at = op.BIASES[cc.cheapest(errors, cc.FINE_PRICES[i - 1:i + 1])]
    assert before < 1.0 <= at
    both = cc._crossing(np.stack([errors, errors * 3]), 1.0)
    assert np.allclose(both, price)
    assert np.isnan(cc._crossing(np.ones((len(op.BIASES), 2)), 1.0))


def test_the_table_of_costs_agrees_with_the_counts(saved):  # noqa: F811
    table = cc.table_cost(saved.shadow, saved.published, saved.external, prices=(2.0,), draws=50)
    assert len(table) == (4 + 4 + 4) * 3
    for setting, model, validation, test, _ in fm.cases(
        saved.shadow, saved.published, saved.external
    ):
        rows = table.loc[setting, model, 2.0]
        assert (rows["ci95 low"] <= rows["ci95 high"]).all()
        pixels = test[0][:, 0].sum()
        by_hand = np.mean([
            cc.cost(cc.mask_errors(t[:, ZERO]).sum(axis=0), 2.0) for t in test
        ])
        first = f"{cc.OF_THE_BOA} - {cc.AS_TRAINED}"
        assert rows.loc[first, "cost, as trained"] == pytest.approx(100 * by_hand / pixels)
        step = {c: rows.loc[f"{a} - {b}", "diff"] for c, (a, b) in enumerate(cc.PAIRS)}
        assert step[0] + step[2] == pytest.approx(step[1])
        # on the split where it was chosen, no bias costs less
        errors = cc.mask_errors(validation[0]).sum(axis=0)
        chosen = cc.cheapest(errors, [2.0])[0]
        assert cc.cost(errors, 2.0)[chosen] == cc.cost(errors, 2.0).min()


def test_at_the_break_even_price_the_two_biases_cost_the_same(saved):  # noqa: F811
    prices = cc.table_prices(saved.shadow, saved.published, draws=50)
    for setting, model, validation, test, _ in fm.cases(saved.shadow, saved.published):
        price = prices.loc[(setting, model, "better than as trained"), "price"]
        if not np.isfinite(price):
            continue
        moved, still = (
            sum(cc.mask_errors(t[:, p]).sum(axis=0) for t, p in zip(test, at, strict=True))
            for at in (fm.chosen(validation), [ZERO] * len(test))
        )
        assert cc.cost(moved, price) == pytest.approx(cc.cost(still, price))


def test_the_curves_are_never_below_the_lowest_cost(saved):  # noqa: F811
    table = cc.table_best_bias(saved.shadow, saved.published, prices=(1.0, 4.0))
    assert (table[[cc.AS_TRAINED, cc.OF_THE_BOA, cc.OF_THE_PRICE]] >= -1e-9).all(axis=None)


def test_the_added_shadow_is_shared_out_whole(saved):  # noqa: F811
    table = cc.table_added_shadow(saved.shadow, saved.published)
    parts = [
        "clear, kept before", "cloud or shadow, left in before", "already removed as cloud",
    ]
    assert np.allclose(table[parts].sum(axis=1), 100)
