import math

import numpy as np
import pandas as pd
import pytest
import torch

from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval import phase2 as evaluation
from cloudband.eval.metrics import balanced_overall_accuracy
from cloudband.models.ocm import OcmEnsemble
from cloudband.pipelines.cloudsen12 import per_scene_metric, score_split
from cloudband.train.predictor import build_predictor

SIZE = 12


class Fixed(torch.nn.Module):
    """Logits that favour one class map, softly enough for the ensemble to matter."""

    def __init__(self, classes, strength=2.0, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        logits = rng.normal(0, 1, (1, 4, *classes.shape)).astype(np.float32)
        for c in range(4):
            logits[0, c][classes == c] += strength
        self.register_buffer("logits", torch.from_numpy(logits))

    def forward(self, x):
        return self.logits.expand(x.shape[0], -1, -1, -1)


def annotation(seed):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, (SIZE, SIZE))
    labels[:2, :2] = 99
    return labels


def samples(count=10, per_roi=5):
    rng = np.random.default_rng(42)
    return [
        Sample(
            identifier=f"p{i:03d}",
            image=rng.integers(100, 5000, (3, SIZE, SIZE)).astype(np.int16),
            annotation=annotation(i),
            roi_id=f"0{i // per_roi}",
        )
        for i in range(count)
    ]


def models(truth_seed=0):
    truth = annotation(truth_seed)
    return {
        "regnety": Fixed(truth, strength=1.0, seed=1),
        "convnext": Fixed(truth, strength=1.5, seed=2),
        "swin": Fixed(truth, strength=0.5, seed=3),
    }


def score(data=None, members=None):
    return evaluation.score_models(
        data or samples(), members or models(), {"ocm": ("regnety", "convnext")}
    )


def test_counts_cover_every_annotated_pixel_once_per_experiment():
    counts = score()

    assert set(counts["model"]) == {"regnety", "convnext", "ocm", "swin"}
    totals = counts.groupby(["model", "scene", "experiment"])[["tp", "tn", "fp", "fn"]].sum()
    assert (totals.sum(axis=1) == SIZE * SIZE - 4).all()
    assert counts.groupby("scene")["roi"].nunique().max() == 1


def test_the_per_patch_boa_matches_the_existing_scoring_pipeline():
    """The new single pass must give what build_predictor + score_split gave before."""
    data, members = samples(), models()
    counts = score(data, members)

    for name, model in (
        ("ocm", OcmEnsemble((members["regnety"], members["convnext"]))),
        ("swin", members["swin"]),
        ("regnety", members["regnety"]),
    ):
        old = per_scene_metric(
            score_split(data, build_predictor(model, "cpu", bands_selected=True)),
            balanced_overall_accuracy,
        )
        assert evaluation.legacy_check(counts, name, old) == pytest.approx(0.0, abs=1e-12)


def test_roi_counts_are_summed_before_the_boa_is_taken():
    counts = score()
    per_scene = counts[(counts.model == "swin") & (counts.experiment == "cloud")]
    first_roi = per_scene[per_scene.roi == "00"][["tp", "tn", "fp", "fn"]].sum()
    expected = 0.5 * (
        first_roi.tp / (first_roi.tp + first_roi.fn) + first_roi.tn / (first_roi.tn + first_roi.fp)
    )

    roi = evaluation.unit_boa(counts, "roi").loc["swin"]

    assert roi.loc["00", "cloud"] == pytest.approx(expected)
    assert len(roi) == 2


def test_a_class_absent_from_a_unit_leaves_its_boa_undefined():
    frame = pd.DataFrame(
        [("m", "s", "r", "cloud", 0, 10, 2, 0)], columns=list(evaluation.COLUMNS)
    )
    assert math.isnan(evaluation.boa(frame).iloc[0])


def test_holm_adjustment():
    adjusted = evaluation.holm([0.01, 0.04, 0.03, np.nan])
    assert adjusted[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert math.isnan(adjusted[3])


def test_a_better_model_shows_a_positive_difference_with_an_interval_above_zero():
    data = samples(count=40)
    counts_by_seed = {}
    for seed in range(2):
        per_sample = []
        for sample in data:
            truth = sample.annotation.copy()
            truth[truth == 99] = 0
            per_sample.append(
                evaluation.score_models(
                    [sample],
                    {"regnety": Fixed(truth, 6.0, seed), "convnext": Fixed(truth, 6.0, seed + 5),
                     "swin": Fixed(truth, 0.3, seed + 9)},
                    {"ocm": ("regnety", "convnext")},
                )
            )
        counts_by_seed[seed] = pd.concat(per_sample, ignore_index=True)

    tables = evaluation.report(counts_by_seed)

    for name in ("OCM vs Swin, per ROI", "OCM vs Swin, per patch"):
        table = tables[name]
        assert (table["mean diff"] > 0).all()
        assert (table["ci95 low"] > 0).all()
        assert (table["p holm"] >= table["p"]).all()
    assert tables["OCM vs Swin, per ROI"]["n"].max() == 8
    assert tables["OCM vs Swin, per patch"]["n"].max() == 40
    seeds = tables["whole split, per seed"]
    assert list(seeds.columns[:2]) == ["mean", "sd"]
    assert seeds.loc[("ocm", "cloud"), "mean"] > seeds.loc[("swin", "cloud"), "mean"]


def test_counts_survive_a_round_trip_with_ids_that_look_like_numbers(tmp_path):
    counts = score()
    path = tmp_path / "counts.csv"

    evaluation.save_counts(counts, path)
    back = evaluation.load_counts(path)

    assert not (tmp_path / "counts.csv.partial").exists()
    assert set(back["roi"]) == {"00", "01"}
    pd.testing.assert_frame_equal(
        evaluation.unit_boa(back, "roi"), evaluation.unit_boa(counts, "roi")
    )


def test_an_ensemble_of_unknown_models_is_refused():
    with pytest.raises(ValueError, match="needs models"):
        evaluation.score_models(samples(), models(), {"ocm": ("regnety", "missing")})


def test_a_function_predictor_gives_the_counts_of_the_same_model():
    """The published model is reached through a function; same model, same counts."""
    from cloudband.train.normalize import dynamic_z_score

    data, members = samples(), models()
    swin = members["swin"]

    def predict(image):
        tensor = torch.from_numpy(dynamic_z_score(image.astype(np.float32))).unsqueeze(0)
        with torch.no_grad():
            return swin(tensor).argmax(dim=1).numpy()

    through_function = evaluation.score_predictor(data, predict, "swin")
    through_module = score(data, members).query("model == 'swin'").reset_index(drop=True)

    pd.testing.assert_frame_equal(through_function, through_module)


def test_the_published_model_joins_every_seed_and_gets_its_own_comparisons():
    data = samples()
    truth = annotation(0)
    truth[truth == 99] = 0
    published = evaluation.score_predictor(
        data, lambda image: truth, "ocm published"
    )
    counts_by_seed = evaluation.with_reference({0: score(data), 1: score(data)}, published)

    tables = evaluation.report(counts_by_seed, published="ocm published")

    assert "OCM vs ocm published, per ROI" in tables
    assert "Swin vs ocm published, per ROI" in tables
    assert tables["whole split, per seed"].loc[("ocm published", "cloud"), "sd"] == 0.0
    with pytest.raises(ValueError, match="different patches"):
        evaluation.with_reference({0: score(data)}, published.iloc[:3])
    with pytest.raises(ValueError, match="already has"):
        evaluation.with_reference(counts_by_seed, published)


def test_share_bins_include_the_lower_edge_and_the_last_includes_100():
    share = pd.Series([0.0, 9.99, 10.0, 29.9, 30.0, 59.9, 60.0, 100.0])
    assert evaluation.share_bin(share).tolist() == [
        "0–10%", "0–10%", "10–30%", "10–30%", "30–60%", "30–60%", "60–100%", "60–100%"
    ]


def test_shadow_has_its_own_narrower_ranges():
    index = pd.MultiIndex.from_tuples(
        [("a", "cloud"), ("a", "shadow"), ("b", "cloud"), ("b", "shadow"), ("c", "shadow")],
        names=["scene", "experiment"],
    )
    binned = evaluation.share_bin_by_experiment(pd.Series([8.0, 8.0, 45.0, 45.0, 4.9], index=index))
    assert binned.astype(str).tolist() == ["0–10%", "5–15%", "30–60%", "40–100%", "0–5%"]
    shadow = sorted(set(binned[binned.index.get_level_values("experiment") == "shadow"]),
                    key=list(binned.cat.categories).index)
    assert shadow == ["0–5%", "5–15%", "40–100%"]


def test_the_class_share_is_the_positive_side_of_each_experiment():
    counts = score()
    share = evaluation.class_share(counts)
    one = counts[(counts.model == "swin") & (counts.scene == "p000")].set_index("experiment")
    annotated = one.loc["cloud", ["tp", "tn", "fp", "fn"]].sum()
    assert share.loc[("p000", "cloud")] == pytest.approx(
        (one.loc["cloud", "tp"] + one.loc["cloud", "fn"]) / annotated * 100
    )
    # the three classes partition the annotated pixels
    assert share.groupby(level="scene").sum().to_numpy() == pytest.approx(100.0)

    broken = counts.copy()
    broken.loc[broken.index[0], "fn"] += 5
    with pytest.raises(ValueError, match="disagree"):
        evaluation.class_share(broken)


def test_boa_by_share_is_the_median_over_the_patches_with_a_defined_boa():
    data = samples(count=30)
    counts_by_seed = {0: score(data), 1: score(data, models(truth_seed=1))}
    table = evaluation.boa_by_share(counts_by_seed)

    binned = evaluation.share_bin_by_experiment(evaluation.class_share(counts_by_seed[0]))
    frame = counts_by_seed[1].join(binned, on=["scene", "experiment"])
    frame["boa"] = evaluation.boa(frame)
    for (experiment, bin_label, model), row in table.iterrows():
        part = frame[(frame.experiment == experiment) & (frame.bin == bin_label)
                     & (frame.model == model)]
        assert row["n"] == part["boa"].notna().sum()
        assert row["seed 1"] == pytest.approx(part["boa"].median())
    sizes = table["n"].groupby(level=["experiment", "bin"]).first()
    assert (sizes.groupby(level="experiment").sum() <= 30).all()
    assert list(table.columns[:3]) == ["n", "mean", "sd"]


def test_the_median_table_follows_the_cloudsen12_convention():
    data = samples(count=30)
    counts_by_seed = {0: score(data), 1: score(data, models(truth_seed=1))}
    table = evaluation.median_table(counts_by_seed)

    per_patch = evaluation.unit_boa(counts_by_seed[1], "scene").loc["swin"]
    assert table.loc[("swin", "shadow"), "seed 1"] == pytest.approx(per_patch["shadow"].median())
    assert table.loc[("swin", "shadow"), "n"] == per_patch["shadow"].notna().sum()
    assert table.loc[("swin", "shadow"), "mean"] == pytest.approx(
        table.loc[("swin", "shadow"), ["seed 0", "seed 1"]].mean()
    )
    assert "median per patch, per seed" in evaluation.report(counts_by_seed)



def test_the_tail_table_reads_the_per_patch_boa_of_each_seed():
    data = samples(count=30)
    counts_by_seed = {0: score(data), 1: score(data, models(truth_seed=1))}
    tails = evaluation.boa_tails(counts_by_seed)
    medians = evaluation.median_table(counts_by_seed)

    for seed in (0, 1):
        per_patch = evaluation.unit_boa(counts_by_seed[seed], "scene").loc["swin", "shadow"].dropna()
        assert len(per_patch) == tails.loc[("swin", "shadow"), "n"]
    both = [evaluation.unit_boa(counts_by_seed[s], "scene").loc["swin", "shadow"].dropna()
            for s in (0, 1)]
    row = tails.loc[("swin", "shadow")]
    assert row["P50"] == pytest.approx(medians.loc[("swin", "shadow"), "mean"] * 100)
    assert row["P10"] == pytest.approx(np.mean([b.quantile(0.10) for b in both]) * 100)
    assert row["min"] == pytest.approx(np.mean([b.min() for b in both]) * 100)
    assert row["% < 90"] == pytest.approx(np.mean([(b < 0.9).mean() for b in both]) * 100)
    assert list(tails.columns) == ["n", "P50", "P25", "P10", "P5", "min", "% < 90", "% < 80"]
    assert (tails["P50"] >= tails["P25"]).all() and (tails["P10"] >= tails["min"]).all()

    long = evaluation.patch_boa(counts_by_seed)
    assert set(long.columns) == {"model", "scene", "experiment", "boa", "seed"}
    assert long["boa"].notna().all()


def test_class_metrics_sum_the_split_and_take_the_median_per_patch():
    data = samples(count=30)
    counts_by_seed = {0: score(data), 1: score(data, models(truth_seed=1))}
    per_seed = evaluation.class_metrics_per_seed(counts_by_seed)
    table = evaluation.class_metrics(counts_by_seed)
    assert list(table.columns) == ["n", "recall", "precision", "F1", "IoU", "F1 per patch",
                                   "IoU per patch", "% missed"]

    frame = counts_by_seed[1]
    part = frame[(frame.model == "swin") & (frame.experiment == "shadow")]
    tp, fp, fn = part["tp"].sum(), part["fp"].sum(), part["fn"].sum()
    row = per_seed.loc[("swin", "shadow", 1)]
    assert row["recall"] == pytest.approx(tp / (tp + fn) * 100)
    assert row["precision"] == pytest.approx(tp / (tp + fp) * 100)
    assert row["F1"] == pytest.approx(2 * tp / (2 * tp + fp + fn) * 100)
    both = part[(part.tp + part.fn > 0) & (part.tn + part.fp > 0)]
    f1 = 2 * both.tp / (2 * both.tp + both.fp + both.fn)
    assert row["F1 per patch"] == pytest.approx(f1.median() * 100)
    assert row["n"] == len(both)
    assert table.loc[("swin", "shadow"), "F1"] == pytest.approx(
        per_seed.xs(("swin", "shadow"), level=["model", "experiment"])["F1"].mean()
    )


def test_a_patch_without_any_predicted_class_pixel_is_missed_and_scores_half():
    frame = pd.DataFrame(
        [("m", "a", "r", "shadow", 0, 90, 0, 10), ("m", "b", "r", "shadow", 5, 90, 0, 5)],
        columns=list(evaluation.COLUMNS),
    )
    table = evaluation.class_metrics({0: frame})
    assert table.loc[("m", "shadow"), "% missed"] == pytest.approx(50)
    assert evaluation.boa(frame.iloc[[0]]).iloc[0] == pytest.approx(0.5)


def test_false_alarms_are_read_on_the_patches_without_the_class():
    frame = pd.DataFrame(
        [
            ("m", "a", "r", "shadow", 0, 100, 0, 0),    # clean
            ("m", "b", "r", "shadow", 0, 99, 1, 0),     # one pixel invented
            ("m", "c", "r", "shadow", 0, 80, 20, 0),    # a fifth of the patch invented
            ("m", "d", "r", "shadow", 5, 90, 5, 0),     # has shadow: not counted here
        ],
        columns=list(evaluation.COLUMNS),
    )
    row = evaluation.false_alarms({0: frame}).loc[("m", "shadow")]
    assert row["n"] == 3
    assert row["% with any pixel"] == pytest.approx(200 / 3)
    assert row["% with ≥ 1% of the patch"] == pytest.approx(200 / 3)
    assert row["mean % of the patch"] == pytest.approx((0 + 1 + 20) / 3)


def test_the_clear_pixel_audit_finds_padding_kept_as_clear():
    counts = score(samples(count=10))
    clean = evaluation.clear_pixel_audit(counts)
    assert clean["patches"] == 10

    padded = counts.copy()
    clear = padded["experiment"] == "clear"
    # 3 x 509 pixels of padding labelled clear, taken from the cloud side of each patch
    padded.loc[clear, "fn"] += 3 * 509
    audit = evaluation.clear_pixel_audit(padded)
    assert audit["fewest clear pixels"] >= 3 * 509
    assert audit["patches with no clear pixel"] == 0
