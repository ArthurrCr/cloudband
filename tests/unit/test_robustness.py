import numpy as np
import pandas as pd
import pytest

from cloudband.eval import phase2, robustness
from tests.unit.test_phase2_evaluation import Fixed, annotation, samples


@pytest.fixture(scope="module")
def counts():
    truth, data = annotation(0), samples(count=20)
    return {
        seed: phase2.score_models(
            data,
            {"good": Fixed(truth, 4.0, seed), "bad": Fixed(truth, 1.0, seed + 10),
             "worse": Fixed(truth, 0.5, seed + 20)},
            {},
        )
        for seed in range(3)
    }


def per_seed(values):
    rows = [(m, "shadow", s, v) for m, vs in values.items() for s, v in enumerate(vs)]
    frame = pd.DataFrame(rows, columns=["model", "experiment", "seed", "F1"])
    return frame.set_index(["model", "experiment", "seed"])


def test_flips_count_every_choice_of_one_seed_per_model():
    table = robustness.seed_flips(per_seed({"a": [1.0, 4.0], "b": [2.0, 0.0]}), [("a", "b")], "F1")
    row = table.loc[("shadow", "a - b")]
    # differences -1, 1, 2, 4: one of the four disagrees with the mean
    assert row["mean diff"] == 1.5 and row["% flipped"] == 25
    assert (row["min"], row["max"]) == (-1, 4)


def test_the_metrics_are_those_of_the_evaluation(counts):
    table = robustness.metrics_per_seed(counts)
    median = phase2.median_table(counts)
    assert set(robustness.METRICS) <= set(table.columns)
    assert not table[list(robustness.METRICS)].isna().any().any()
    assert table.loc[("good", "shadow", 1), "median BOA"] == pytest.approx(
        100 * median.loc[("good", "shadow"), "seed 1"]
    )


def test_agreement_is_1_with_itself_and_misses_count_the_other_way():
    index = pd.MultiIndex.from_product(
        [["a", "b", "c"], ["shadow"], [0]], names=["model", "experiment", "seed"]
    )
    table = pd.DataFrame({"F1": [3, 2, 1], "IoU": [1, 2, 3], "% missed": [0, 1, 2]}, index=index)
    found = robustness.metric_agreement(
        table, ["a", "b", "c"], "shadow", ["F1", "IoU", "% missed"]
    )
    assert found.loc["F1", "IoU"] == -1 and found.loc["F1", "% missed"] == 1


def test_a_contrast_of_two_models_is_the_paired_comparison(counts):
    contrast = robustness.paired_contrast(counts, {"good": 1, "bad": -1}, "shadow", draws=500)
    paired = phase2.paired_comparison(counts, "good", "bad", "roi").loc["shadow"]
    assert contrast["n"] == paired["n"]
    assert contrast["mean diff"] == pytest.approx(100 * paired["mean diff"])
    assert contrast["p"] == pytest.approx(paired["p"])
    assert contrast["ROI+seed ci95 low"] < contrast["mean diff"] < contrast["ROI+seed ci95 high"]


def test_the_interaction_is_the_difference_of_the_differences(counts):
    whole = robustness.paired_contrast(
        counts, {"good": 1, "bad": -1, "worse": -1}, "shadow", draws=50
    )
    first = robustness.paired_contrast(counts, {"good": 1, "bad": -1}, "shadow", draws=50)
    third = robustness.paired_contrast(counts, {"worse": 1}, "shadow", draws=50)
    assert whole["mean diff"] == pytest.approx(first["mean diff"] - third["mean diff"])
    assert np.isfinite(whole).all()
