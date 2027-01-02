import numpy as np
import pytest

from cloudband.eval import operating_point as op
from cloudband.pipelines import final_mask, significance
from cloudband.pipelines import trade_off as pipeline
from cloudband.pipelines.l1c13_eval import LABELS
from cloudband.pipelines.phase2_eval import library_label, published_name
from tests.unit.test_significance import few_draws, saved  # noqa: F401

ZERO = pipeline.ZERO


@pytest.fixture
def counts():
    rng = np.random.default_rng(0)
    return rng.integers(1, 500, (12, len(op.BIASES), 3, 3)).astype(np.int32)


def test_the_limit_keeps_the_best_shadow_score_that_the_mask_can_pay_for():
    shadow = 80 + np.arange(len(op.BIASES), dtype=float) / 10
    mask = np.full(len(op.BIASES), 90.0)
    mask[ZERO + 1 :] -= 0.1 * np.arange(1, len(op.BIASES) - ZERO)
    for limit in (0.25, 0.5, 1.0):
        at = pipeline.within_limit(shadow, mask, limit)
        assert op.BIASES[at] == pytest.approx(np.floor(limit * 10) / 10)
        assert mask[at] >= mask[ZERO] - limit - 1e-9
    assert pipeline.within_limit(shadow, mask, np.inf) == len(op.BIASES) - 1


def test_among_equal_scores_the_bias_closest_to_zero_is_taken():
    flat = np.full((3, len(op.BIASES)), 85.0)
    assert (pipeline.within_limit(flat, flat, 0.5) == ZERO).all()


def test_the_scores_of_a_patch_are_those_of_the_other_tables(counts):
    found = pipeline.patch_scores(counts)
    for score, read in pipeline.READ.items():
        for position in (ZERO, ZERO + 7):
            expected = pipeline._patch_boa(read([counts], [position]))[0]
            assert np.allclose(found[score][:, position], expected)


def test_the_mask_of_a_patch_falls_when_it_loses_more_clear_than_its_price():
    rng = np.random.default_rng(1)
    clear, contaminated = rng.integers(100, 900, (2, 200))
    lost = rng.integers(0, clear // 2)
    recovered = rng.integers(0, contaminated // 2)
    # all clear before; the mask then takes lost clear pixels and recovered contaminated ones
    counts = np.zeros((200, len(op.BIASES), 3, 3), dtype=np.int32)
    counts[:, :, 0, 0], counts[:, :, 2, 0] = clear[:, None], contaminated[:, None]
    counts[:, ZERO + 1 :, 0, 0] -= lost[:, None]
    counts[:, ZERO + 1 :, 0, 2] += lost[:, None]
    counts[:, ZERO + 1 :, 2, 0] -= recovered[:, None]
    counts[:, ZERO + 1 :, 2, 2] += recovered[:, None]
    mask = pipeline.patch_scores(counts)["mask"]
    price = pipeline.patch_price(counts)
    assert np.allclose(price, clear / contaminated)
    fell = mask[:, ZERO + 1] < mask[:, ZERO] - 1e-9
    assert 0 < fell.sum() < 200
    assert np.array_equal(fell, lost > price * recovered + 1e-9)


def test_medians_in_blocks_are_the_same_medians():
    rng = np.random.default_rng(2)
    values, weights = rng.normal(size=40), rng.integers(0, 3, (1203, 40)).astype(np.float32)
    assert np.array_equal(
        pipeline.medians(values, weights), op.weighted_medians(values, weights)
    )


@pytest.fixture(scope="module")
def changes(saved):  # noqa: F811
    return pipeline.table_changes(saved.shadow, saved.published, saved.external, draws=60)


def test_the_bias_of_best_shadow_score_gives_the_change_of_the_final_mask(saved, changes):  # noqa: F811
    expected = final_mask.table_final_mask(saved.shadow, saved.published, saved.external)
    expected = expected["diff"].xs("median BOA", level="metric")
    got = changes["diff"].loc[pipeline.BEST_SHADOW].xs("mask", level="score")
    assert len(got) == 12 and np.allclose(got, expected.loc[got.index])


def test_each_way_to_choose_the_bias_is_a_family_of_24_tests(changes):
    sizes = changes.groupby(level="constant").size()
    assert len(sizes) == 1 + len(pipeline.LIMITS) + len(pipeline.FIXED) and (sizes == 24).all()
    family = changes.loc[pipeline.limit_name(0.5)]
    assert np.allclose(family["p holm"].astype(float), pipeline.holm(family["p"]))
    assert (changes["ci95 low"][changes["small loss"]] > -significance.NEGLIGIBLE).all()


def test_the_limit_holds_on_the_validation_and_grows_with_it(saved, changes):  # noqa: F811
    for _, _, validation, _, _ in final_mask.cases(saved.shadow, saved.published):
        found = pipeline.positions(validation)
        for limit in pipeline.LIMITS:
            for counts, at in zip(validation, found[pipeline.limit_name(limit)], strict=True):
                mask = np.nanmedian(pipeline.patch_scores(counts)["mask"], axis=0)
                assert mask[at] >= mask[ZERO] - limit - 1e-9


def test_choosing_again_starts_from_the_same_bias_and_change(saved, changes):  # noqa: F811
    table = pipeline.table_choice(saved.shadow, saved.published, saved.external, draws=30)
    # the search goes from no bias up, so it is compared where the other did not go below 0
    for name in (pipeline.BEST_SHADOW, pipeline.limit_name(pipeline.MAIN_LIMIT)):
        both = table.loc[name].join(changes.loc[name], rsuffix=" kept")
        same = both[np.isclose(both["bias"].astype(float), both["bias kept"].astype(float))]
        assert len(same) and np.allclose(
            same["diff"].astype(float), same["diff kept"].astype(float)
        )
    assert (table["bias low"] <= table["bias high"]).all()
    listed = [case for case in final_mask.cases(saved.shadow, saved.published)][:1]
    rois = next(iter(saved.shadow.values())).rois
    again = pipeline.table_choice(listed, draws=30, of_validation=rois)
    assert np.allclose(again["diff"].astype(float), table.loc[again.index, "diff"].astype(float))


def test_the_pooled_bias_is_the_log_of_the_price():
    # one shadow pixel in ten, and scores such that a bias b turns into shadow every pixel
    # whose odds of shadow pass exp(-b): the best pooled bias is then ln 9
    odds = np.linspace(-4, 4, 161)
    shadow = 1 / (1 + np.exp(-odds))
    weight = np.exp(-0.5 * (odds + 2.2) ** 2)
    counts = np.zeros((1, len(op.BIASES), 3, 3))
    for i, bias in enumerate(op.BIASES):
        called = odds + bias > 1e-9
        for true, share in ((2, shadow), (0, 1 - shadow)):
            counts[0, i, true, 2] = (weight * share)[called].sum()
            counts[0, i, true, 0] = (weight * share)[~called].sum()
    counts = (1e6 * counts).astype(np.int64)
    case = ("setting", "model", [counts], [counts], ["r"])
    row = pipeline.table_pooled([case]).loc[("setting", "model")]
    assert abs(row["best bias, shadow"] - row["expected bias, shadow"]) < 0.11
    assert np.isclose(row["expected bias, mask"], row["expected bias, shadow"])
    still = counts[0, ZERO]
    hit = still[2, 2]
    assert np.isclose(row["mask F1"], 200 * hit / (2 * hit + still[0, 2] + still[2, 0]))


def test_the_groups_of_clear_sky_hold_every_patch_with_a_score(saved):  # noqa: F811
    table = pipeline.table_by_clear(saved.shadow, saved.published, saved.external, draws=20)
    label = library_label(4.0)
    test = saved.published[4.0, "test"].of(published_name(4.0))
    assert table["patches"].xs(label, level="model").sum() == (
        ~np.isnan(pipeline.patch_price(test))
    ).sum()
    prices = pipeline.table_prices(saved.shadow, saved.published, saved.external)
    assert len(prices) == 12 and prices["patches priced below that (%)"].between(0, 100).all()


def test_the_median_is_one_of_the_four_ways(saved, changes):  # noqa: F811
    table = pipeline.table_ways(saved.shadow, saved.published, saved.external, draws=20)
    names = [pipeline.BEST_SHADOW, pipeline.limit_name(pipeline.MAIN_LIMIT)]
    got = table["diff"].xs("median of the patches", level="way")
    assert np.allclose(got, changes["diff"].loc[names].loc[got.index])
    at = final_mask.chosen([saved.published[4.0, "validation"].of(published_name(4.0))])
    test = [saved.published[4.0, "test"].of(published_name(4.0))]
    moved, still = (final_mask.invalid_at(test, p) for p in (at, [ZERO]))
    expected = op.contrast([(1, moved), (-1, still)], saved.published[4.0, "test"].rois, draws=2)
    row = table["diff"].loc[
        pipeline.BEST_SHADOW, significance.PUBLISHED, library_label(4.0), "mask"
    ]
    assert row["mean of the regions"] == pytest.approx(expected["diff"]["BOA per ROI"])


def test_the_loss_is_read_without_a_bias(saved):  # noqa: F811
    longer = {s: saved.shadow[s, 0, "test"] for s in ("", pipeline.FT_SUFFIX)}
    table = pipeline.table_loss(saved.shadow, longer, draws=40)
    assert len(table) == 2 * 4 * 2
    row = table.loc[("30 epochs, 5 seeds", LABELS["swin"], "mask")]
    expected = [
        np.mean([
            np.nanmedian(pipeline.patch_scores(saved.shadow[s, k, "test"].of("swin"))["mask"][:, ZERO])
            for k in range(5)
        ])
        for s in (pipeline.FT_SUFFIX, "")
    ]
    assert row["diff"] == pytest.approx(expected[0] - expected[1])
    assert row["Focal Tversky"] - row["cross entropy"] == pytest.approx(row["diff"])


def test_the_way_starts_at_no_change(saved):  # noqa: F811
    path = pipeline.table_path(saved.shadow, saved.published)
    start = path.xs(0.0, level="bias")
    assert len(start) == 8 and np.allclose(start, 0)


def test_the_value_is_read_where_the_curve_first_reaches_the_level():
    along = np.array([[80.0, 82, 84, 83]] * 3)
    value = np.array([[90.0, 89, 85, 80]] * 3)
    got = pipeline._at_level(np.array([80.0, 83.0, 85.0]), along, value)
    assert got[:2] == pytest.approx([90, 87]) and np.isnan(got[2])


def test_a_loss_is_compared_with_the_bias_that_gives_the_same_shadow_score(saved):  # noqa: F811
    moved = dict(saved.shadow)
    for seed in range(5):
        before = saved.shadow["", seed, "test"]
        counts = before.counts.copy()
        counts[:, :, ZERO] = counts[:, :, ZERO + 5]
        moved[pipeline.FT_SUFFIX, seed, "test"] = op.Sweep(
            before.models, before.scenes, before.rois, before.biases, counts
        )
    # a loss that is only that bias loses nothing more, when the curve still rises there
    table = pipeline.table_same_shadow(moved, draws=20).astype(float)
    same = table[np.isclose(table["bias"], 0.5)]
    assert len(table) == 4 and len(same) and np.allclose(same["diff"], 0, atol=1e-6)


def test_the_efficacy_is_that_of_the_published_table():
    """Tang et al. (2024), Table II, experiment I B: two classes with 31.8% and 68.2%."""
    # precision 0.889 and recall 0.857 of the rarer class, overall accuracy 0.920
    share, precision, recall = 0.318, 0.889, 0.857
    hit = share * recall
    false = hit / precision - hit
    counts = np.zeros((3, 3))
    counts[op.SHADOW, op.SHADOW], counts[op.SHADOW, op.CLEAR] = hit, share - hit
    counts[op.CLEAR, op.SHADOW], counts[op.CLEAR, op.CLEAR] = false, 1 - share - false
    got = pipeline.efficacies(1e6 * counts)
    assert got[:4] == pytest.approx([88.9, 85.7, 81.4, 81.7], abs=0.15)
    # the recalls of the two classes in the same table are 0.857 and 0.950
    assert got[4:] == pytest.approx([90.35, 90.35], abs=0.05)


def test_the_efficacy_of_the_two_biases_is_read_beside_its_own(saved):  # noqa: F811
    table = pipeline.table_efficacy(saved.shadow, saved.published, saved.external, draws=20)
    assert len(table) == 3 * 12 * len(pipeline.EFFICACY)
    assert np.allclose(table["diff"].astype(float), (table["with"] - table["without"]).astype(float))
    row = table.loc[(pipeline.BEST_SHADOW, final_mask.PUBLISHED, library_label(4.0), "efficacy")]
    test = saved.published[4.0, "test"].of(published_name(4.0))
    pooled = test.sum(axis=0, dtype=np.int64)
    at = pipeline.positions([saved.published[4.0, "validation"].of(published_name(4.0))])
    at = at[pipeline.BEST_SHADOW][0]
    assert row["with"] == pytest.approx(pipeline.efficacies(pooled[at])[2])


def test_the_operating_points_agree_with_the_changes(saved):  # noqa: F811
    points = pipeline.table_operating_points(saved.shadow, saved.published, saved.external)
    assert len(points) == 3 * 12
    name, setting, model = (
        pipeline.BEST_SHADOW, final_mask.PUBLISHED, library_label(4.0)
    )
    changes = pipeline.table_changes(saved.shadow, saved.published, saved.external)
    for score in ("shadow", "mask"):
        row = changes.loc[(name, setting, model, score)]
        got = points[f"{score} score"].astype(float)
        assert got[name, setting, model] == pytest.approx(row["with"])
        assert got[pipeline.AS_TRAINED, setting, model] == pytest.approx(row["without"])


def test_what_is_spent_agrees_with_the_patches_that_lose(saved):  # noqa: F811
    spent = pipeline.table_spent_by_clear(saved.shadow, saved.published, saved.external)
    assert set(spent.index.get_level_values(2)) >= {"all"}
    test = saved.published[4.0, "test"].of(published_name(4.0))
    at = pipeline.positions([saved.published[4.0, "validation"].of(published_name(4.0))])
    before, after = test[:, pipeline.ZERO], test[:, at[pipeline.BEST_SHADOW][0]]
    fell = [
        pipeline._patch_scores(c.astype(float), [1, 2]) for c in (before, after)
    ]
    row = spent.loc[(final_mask.PUBLISHED, library_label(4.0), "all")]
    assert row["patches"] == len(fell[0])
    column = "spends over the price (% of the patches)"
    assert row[column] == pytest.approx(100 * np.mean(fell[1] < fell[0] - 1e-12))


def test_the_versions_are_compared_two_by_two(saved):  # noqa: F811
    table = pipeline.table_version_pairs(saved.published, draws=20)
    versions = {version for version, _ in saved.published}
    assert len(table) == len(versions) * (len(versions) - 1)
    points = pipeline.table_operating_points(saved.shadow, saved.published, saved.external)
    for version, column in ((3.0, "earlier"), (4.0, "later")):
        expected = points.loc[
            (pipeline.AS_TRAINED, final_mask.PUBLISHED, library_label(version)), "mask score"
        ]
        assert table.loc[("4.0 - 3.0", "mask"), column] == pytest.approx(float(expected))


def test_the_longer_training_is_read_at_the_constant_that_is_given(saved):  # noqa: F811
    test = saved.shadow["", 0, "test"]
    table = pipeline.table_long_training(
        {"30 epochs": test}, {("ocm", "30 epochs"): 1.3}, draws=20
    ).astype(float)
    at = int(np.flatnonzero(op.BIASES == 1.3)[0])
    scores = pipeline.patch_scores(test.of("ocm"))
    for score, boa in scores.items():
        row = table.loc[(LABELS["ocm"], "30 epochs", score)]
        assert row["with"] == pytest.approx(np.nanmedian(boa[:, at]))
        assert row["without"] == pytest.approx(np.nanmedian(boa[:, ZERO]))


def test_the_price_tells_every_sign_when_the_model_spends_the_same_everywhere(saved):  # noqa: F811
    clear = np.arange(20, 420, 20)
    contaminated = 420 - clear
    counts = np.zeros((20, len(op.BIASES), 3, 3), dtype=np.int32)
    counts[:, :, 0, 0], counts[:, :, 2, 0] = clear[:, None], 15
    counts[:, :, 1, 1] = contaminated[:, None] - 15
    # the best bias is the first above 0; there each patch loses 13 clear for 10 shadow
    after = slice(ZERO + 1, None)
    counts[:, after, 0, 0] -= 13
    counts[:, after, 0, 2] += 13
    counts[:, after, 2, 0] -= 10
    counts[:, after, 2, 2] += 10
    units = tuple(f"r{i}" for i in range(20))
    published = {
        (version, split): op.Sweep(
            (published_name(version),), units, units, op.BIASES, counts[None]
        ) for version in (1.0, 2.0, 3.0, 4.0) for split in ("validation", "test")
    }
    table = pipeline.table_price_predicts(saved.shadow, published)
    table = table.loc[final_mask.PUBLISHED]
    assert (table["sign told by the price (%)"] == 100).all()
    assert np.allclose(table["rank correlation"].astype(float), 1)


def test_the_fall_is_gone_when_the_patches_that_cause_it_stay_without_the_bias(
    counts,
):
    rng = np.random.default_rng(2)
    share = np.tile([0.05, 0.2, 0.4, 0.6, 0.9], 40)
    test = np.zeros((200, len(op.BIASES), 3, 3), dtype=np.int32)
    clear = (1000 * share).astype(int)
    test[:, :, 0, 0], test[:, :, 2, 2] = clear[:, None], (1000 - clear)[:, None]
    lost = rng.integers(1, 20, 200)
    low = share < 0.5
    test[low, ZERO + 1 :, 0, 0] -= lost[low, None]
    test[low, ZERO + 1 :, 0, 2] += lost[low, None]
    # a validation where only shadow called after the bias is right, so a bias is chosen
    validation = np.zeros_like(counts)
    validation[:, :, 0, 0] = 500
    validation[:, : ZERO + 3, 2, 0], validation[:, ZERO + 3 :, 2, 2] = 100, 100
    case = ("setting", "model", [validation], [test], [f"r{i // 5}" for i in range(200)])
    table = pipeline.table_held([case], draws=100).loc[("setting", "model")]
    assert table.loc["none", "diff"] < 0
    assert table.loc["0-50, together", "diff"] == 0
    assert table.loc["75-100", "diff"] == table.loc["none", "diff"]
    assert table.loc["none", "left of the fall (%)"] == 100
    random = pipeline.table_held_at_random([case], sets=50).loc[("setting", "model")]
    assert random["patches held"] == 120
    assert np.isclose(random["whole change"], table.loc["none", "diff"])
    assert random["whole change"] < random["diff"] <= 0
    assert random["low"] <= random["diff"] <= random["high"]
