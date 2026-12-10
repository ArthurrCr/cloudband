"""Phase 2 test evaluation: confusion counts per patch, then every comparison from them.

The test patches are scored once per seed and processing level, for every model of the
comparison in the same pass: each OCM backbone on its own, the OCM ensemble (the mean of
the two backbones' softmax, exactly as OcmEnsemble), and Swin+UPerNet. What is kept is the
confusion matrix of every patch and experiment, not a metric, so the per-patch BOA, the
per-ROI BOA (the five patches of a location summed first) and the whole-split BOA all
come from one inference.

Why per ROI: the 975 test patches are 195 locations with five dates each, so patches of
one location are not independent. A paired test over patches counts each location five
times; over ROIs it counts it once. Both are reported, and every confidence interval
resamples ROIs, never single patches.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval.experiments import EXPERIMENTS, prediction_masks, run_experiments
from cloudband.labels import cloudsen12 as labels
from cloudband.train.normalize import dynamic_z_score

COUNTS = ("tp", "tn", "fp", "fn")
COLUMNS = ("model", "scene", "roi", "experiment", *COUNTS)


def score_models(
    samples: Iterable[Sample],
    members: Mapping[str, torch.nn.Module],
    ensembles: Mapping[str, tuple[str, ...]],
    device: str = "cpu",
) -> pd.DataFrame:
    """Confusion counts of every patch, for every member model and every ensemble.

    Samples hold the R-G-NIR bands, as the local cache returns them, and are normalized
    with the dynamic Z-score training uses. Each member runs once per patch; an
    ensemble averages its members' softmax and takes the arg max.
    """
    for name, parts in ensembles.items():
        missing = [part for part in parts if part not in members]
        if missing:
            raise ValueError(f"ensemble {name!r} needs models {missing}")
    for model in members.values():
        model.to(device).eval()

    rows = []
    for sample in samples:
        reference = labels.label_masks(sample.annotation)
        annotated = labels.valid_mask(sample.annotation)
        labels.verify_partition(reference, int(np.count_nonzero(annotated)))

        image = dynamic_z_score(sample.image.astype(np.float32))
        tensor = torch.from_numpy(image).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = {name: model(tensor) for name, model in members.items()}
            predicted = {name: values.argmax(dim=1) for name, values in logits.items()}
            for name, parts in ensembles.items():
                mean = torch.stack([torch.softmax(logits[p], dim=1) for p in parts]).mean(0)
                predicted[name] = mean.argmax(dim=1)

        for name, classes in predicted.items():
            prediction = classes.squeeze(0).cpu().numpy()
            rows.extend(_count_rows(name, sample, prediction, reference, annotated))
    if not rows:
        raise ValueError("no samples were scored")
    return pd.DataFrame(rows, columns=list(COLUMNS))


def score_predictor(
    samples: Iterable[Sample],
    predict: Callable[[np.ndarray], np.ndarray],
    name: str,
) -> pd.DataFrame:
    """Confusion counts of every patch for a model reached through a function.

    For the published OmniCloudMask, whose package takes the raw R-G-NIR stack and
    returns the class map, so it sees the same patches as the trained models, with
    its own normalization.
    """
    rows = []
    for sample in samples:
        reference = labels.label_masks(sample.annotation)
        annotated = labels.valid_mask(sample.annotation)
        labels.verify_partition(reference, int(np.count_nonzero(annotated)))
        prediction = np.asarray(predict(sample.image)).squeeze()
        rows.extend(_count_rows(name, sample, prediction, reference, annotated))
    if not rows:
        raise ValueError("no samples were scored")
    return pd.DataFrame(rows, columns=list(COLUMNS))


def _count_rows(name, sample, prediction, reference, annotated):
    prediction = prediction.astype(np.int64)
    if prediction.shape != sample.annotation.shape:
        raise ValueError(
            f"{name} predicted {prediction.shape} for an annotation of "
            f"{sample.annotation.shape}"
        )
    confusions = run_experiments(reference, prediction_masks(prediction), annotated)
    return [
        (name, sample.identifier, sample.roi_id, experiment,
         confusion.tp, confusion.tn, confusion.fp, confusion.fn)
        for experiment, confusion in confusions.items()
    ]


def with_reference(
    counts_by_seed: Mapping[int, pd.DataFrame], reference: pd.DataFrame
) -> dict[int, pd.DataFrame]:
    """Add a model without seeds (the published one) to every seed's counts.

    It must cover exactly the same patches, so a paired comparison never drops or
    invents one.
    """
    names = set(reference["model"])
    combined = {}
    for seed, frame in counts_by_seed.items():
        clash = names & set(frame["model"])
        if clash:
            raise ValueError(f"seed {seed} already has models {sorted(clash)}")
        if set(frame["scene"]) != set(reference["scene"]):
            raise ValueError(f"seed {seed} and the reference cover different patches")
        combined[seed] = pd.concat([frame, reference], ignore_index=True)
    return combined


def save_counts(frame: pd.DataFrame, path) -> None:
    """Write next to the target and rename, so a cut copy is never read as complete."""
    from pathlib import Path

    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    frame.to_csv(partial, index=False)
    partial.replace(path)


def load_counts(path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"scene": str, "roi": str})
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return frame


def boa(counts: pd.DataFrame) -> pd.Series:
    """Balanced overall accuracy from summed counts; NaN when a class side is absent."""
    positive = counts["tp"] + counts["fn"]
    negative = counts["tn"] + counts["fp"]
    sensitivity = counts["tp"] / positive.where(positive > 0)
    specificity = counts["tn"] / negative.where(negative > 0)
    return 0.5 * (sensitivity + specificity)


def unit_boa(counts: pd.DataFrame, unit: str) -> pd.DataFrame:
    """BOA per model and unit ("scene" or "roi"), one column per experiment.

    A ROI's counts are the sum of its patches' counts, so the ROI is scored as one
    image of five dates rather than as the mean of five scores.
    """
    if unit not in ("scene", "roi"):
        raise ValueError(f"unit must be 'scene' or 'roi', not {unit!r}")
    if unit == "roi" and counts["roi"].isna().any():
        raise ValueError("some patches have no ROI; the per-ROI analysis needs all of them")
    summed = counts.groupby(["model", unit, "experiment"])[list(COUNTS)].sum()
    return boa(summed).unstack("experiment")[list(EXPERIMENTS)]


def pooled_boa(counts: pd.DataFrame) -> pd.DataFrame:
    """BOA of the whole split per model, from every patch's counts summed.

    Not the CloudSEN12 convention, which takes the median of the per-patch BOA
    (median_table); kept as a second view of the same counts.
    """
    summed = counts.groupby(["model", "experiment"])[list(COUNTS)].sum()
    return boa(summed).unstack("experiment")[list(EXPERIMENTS)]


def _across_seeds(per_seed: Mapping[str, pd.Series]) -> pd.DataFrame:
    """One column per seed, with their mean and SD in front."""
    table = pd.DataFrame(per_seed)
    values = table.to_numpy()
    table.insert(0, "sd", values.std(axis=1, ddof=1) if values.shape[1] > 1 else np.nan)
    table.insert(0, "mean", values.mean(axis=1))
    return table


def seed_table(counts_by_seed: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """Whole-split BOA (summed counts) of every model and experiment, per seed."""
    table = _across_seeds(
        {f"seed {seed}": pooled_boa(frame).stack() for seed, frame in counts_by_seed.items()}
    )
    table.index.names = ["model", "experiment"]
    return table


def median_table(counts_by_seed: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """Median BOA per patch of every model and experiment, per seed (CloudSEN12 convention).

    As Aybar et al. (2022), Table 6: the BOA of each patch, then the median over the
    patches where it is defined, that is, holding both the class and its complement.
    n is how many patches that is; it depends on the annotation only.
    """
    per_patch = {seed: unit_boa(frame, "scene") for seed, frame in counts_by_seed.items()}
    table = _across_seeds(
        {
            f"seed {seed}": boa_per_patch.groupby(level="model").median().stack()
            for seed, boa_per_patch in per_patch.items()
        }
    )
    table.index.names = ["model", "experiment"]
    defined = next(iter(per_patch.values())).notna().groupby(level="model").sum().stack()
    table.insert(0, "n", defined.reindex(table.index).astype(int))
    return table


def seed_averaged(counts_by_seed: Mapping[int, pd.DataFrame], model: str, unit: str):
    """One model's BOA per unit, averaged across seeds."""
    frames = [unit_boa(frame, unit).loc[model] for frame in counts_by_seed.values()]
    return pd.concat(frames).groupby(level=0).mean()


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjustment, NaN left as NaN."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    present = np.flatnonzero(~np.isnan(p))
    order = present[np.argsort(p[present])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _cluster_bootstrap(differences: pd.Series, clusters: pd.Series, draws: int, seed: int):
    """95% interval of the mean difference, resampling whole ROIs with replacement."""
    grouped = pd.DataFrame({"d": differences.to_numpy(), "c": clusters.to_numpy()})
    by_cluster = grouped.groupby("c")["d"].agg(["sum", "count"])
    sums, sizes = by_cluster["sum"].to_numpy(), by_cluster["count"].to_numpy()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_comparison(
    counts_by_seed: Mapping[int, pd.DataFrame],
    model_a: str,
    model_b: str,
    unit: str,
    draws: int = 10_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Model A against model B, paired by unit, after averaging each model over seeds.

    Per experiment: units with a defined BOA for both, mean BOA of each, mean and median
    difference (A minus B), a 95% interval of the mean difference that resamples ROIs,
    the Wilcoxon signed-rank p-value, and that p-value adjusted with Holm over the three
    experiments.
    """
    a = seed_averaged(counts_by_seed, model_a, unit)
    b = seed_averaged(counts_by_seed, model_b, unit)
    any_frame = next(iter(counts_by_seed.values()))
    roi_of = any_frame.drop_duplicates(unit).set_index(unit)["roi"] if unit == "scene" else None

    rows = []
    for experiment in EXPERIMENTS:
        joined = pd.DataFrame({"a": a[experiment], "b": b[experiment]}).dropna()
        difference = joined["a"] - joined["b"]
        row = {"experiment": experiment, "n": len(joined)}
        if len(joined) == 0:
            rows.append(row)
            continue
        clusters = (
            pd.Series(joined.index, index=joined.index)
            if roi_of is None
            else roi_of.reindex(joined.index)
        )
        low, high = _cluster_bootstrap(difference, clusters, draws, seed)
        if (difference == 0).all():
            p_value = 1.0
        else:
            p_value = float(wilcoxon(joined["a"], joined["b"]).pvalue)
        row.update(
            {
                f"boa {model_a}": joined["a"].mean(),
                f"boa {model_b}": joined["b"].mean(),
                "mean diff": difference.mean(),
                "ci95 low": low,
                "ci95 high": high,
                "median diff": difference.median(),
                f"{model_a} better in": float((difference > 0).mean()),
                "p": p_value,
            }
        )
        rows.append(row)
    table = pd.DataFrame(rows).set_index("experiment")
    table["p holm"] = holm(table["p"]) if "p" in table else np.nan
    return table


def report(
    counts_by_seed: Mapping[int, pd.DataFrame], published: Sequence[str] = ()
) -> dict[str, pd.DataFrame]:
    """Every table of the comparison, from the counts of each seed.

    published names the published OmniCloudMask models in the counts. The OCM
    ensemble and Swin are each compared with every one of them. They were trained on
    other data and with another recipe, so they are reference points, not part of the
    controlled comparison.
    """
    if isinstance(published, str):
        published = (published,)
    tables = {
        "median per patch, per seed": median_table(counts_by_seed),
        "whole split, per seed": seed_table(counts_by_seed),
        "OCM vs Swin, per ROI": paired_comparison(counts_by_seed, "ocm", "swin", "roi"),
        "OCM vs Swin, per patch": paired_comparison(counts_by_seed, "ocm", "swin", "scene"),
        "regnety alone vs Swin, per ROI": paired_comparison(
            counts_by_seed, "regnety", "swin", "roi"
        ),
        "convnext alone vs Swin, per ROI": paired_comparison(
            counts_by_seed, "convnext", "swin", "roi"
        ),
    }
    for name in published:
        for model, label in (("ocm", "OCM"), ("swin", "Swin")):
            tables[f"{label} vs {name}, per ROI"] = paired_comparison(
                counts_by_seed, model, name, "roi"
            )
    return tables


def stacked(tables: Mapping[str, pd.DataFrame], titles: Sequence[str]) -> pd.DataFrame:
    """Several comparison tables in one, indexed by comparison and experiment.

    The per-model BOA columns are dropped, since their names differ between tables;
    what remains is the difference, its interval, the share of units and the p-values.
    """
    columns = ["n", "mean diff", "ci95 low", "ci95 high", "median diff", "p", "p holm"]
    frames = {}
    for title in titles:
        table = tables[title]
        better = next(c for c in table.columns if c.endswith(" better in"))
        frame = table[columns[:5]].assign(**{"first better in": table[better]})
        frames[title.split(",")[0]] = frame.join(table[columns[5:]])
    return pd.concat(frames, names=["comparison", "experiment"])


def legacy_check(counts: pd.DataFrame, model: str, legacy: pd.DataFrame) -> float:
    """Largest gap between the per-patch BOA from these counts and an earlier saved one."""
    fresh = unit_boa(counts, "scene").loc[model]
    legacy = legacy.copy()
    legacy.index = legacy.index.astype(str)
    joined = fresh.join(legacy, lsuffix="_new", rsuffix="_old", how="inner")
    gaps = [
        (joined[f"{e}_new"] - joined[f"{e}_old"]).abs().max()
        for e in EXPERIMENTS
        if f"{e}_old" in joined
    ]
    return float(np.nanmax(gaps)) if gaps else float("nan")


SHARE_BINS = (0.0, 10.0, 30.0, 60.0, 100.0)
# Shadow covers much less of a patch than clear or cloud, so its ranges are narrower.
SHARE_BINS_BY_EXPERIMENT = {
    "clear": SHARE_BINS,
    "cloud": SHARE_BINS,
    "shadow": (0.0, 5.0, 15.0, 40.0, 100.0),
}


def share_labels(bins: Sequence[float] = SHARE_BINS) -> list[str]:
    return [f"{low:g}–{high:g}%" for low, high in zip(bins[:-1], bins[1:])]


# The lower tail of the per-patch BOA: the median hides how often and how badly a model
# fails, so the tail table and the distribution figure show it.
TAIL_QUANTILES = (0.5, 0.25, 0.10, 0.05)
TAIL_THRESHOLDS = (0.90, 0.80)


def patch_boa(counts_by_seed: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """BOA of every patch where it is defined, one row per seed, model, experiment and patch.

    Defined means the patch holds both the experiment's class and its complement, as
    in the median of the CloudSEN12 convention (median_table).
    """
    frames = []
    for seed, frame in counts_by_seed.items():
        long = unit_boa(frame, "scene").stack().rename("boa").reset_index()
        frames.append(long.dropna(subset=["boa"]).assign(seed=seed))
    return pd.concat(frames, ignore_index=True)


def boa_tails(
    counts_by_seed: Mapping[int, pd.DataFrame],
    quantiles: Sequence[float] = TAIL_QUANTILES,
    thresholds: Sequence[float] = TAIL_THRESHOLDS,
) -> pd.DataFrame:
    """The lower tail of the per-patch BOA of every model and experiment, in percent.

    Per seed: the quantiles of the per-patch BOA (P50 is the median of the CloudSEN12
    convention), its minimum, and the percentage of patches below each threshold. Then
    the mean over the seeds, as the median is reported; a model without seeds has the
    same value in every seed. n is the patch count, which depends on the annotation only.
    """
    grouped = patch_boa(counts_by_seed).groupby(["model", "experiment", "seed"])["boa"]
    columns = {"n": grouped.count()}
    for q in quantiles:
        columns[f"P{round(q * 100)}"] = grouped.quantile(q) * 100
    columns["min"] = grouped.min() * 100
    for t in thresholds:
        columns[f"% < {round(t * 100)}"] = grouped.apply(lambda b, t=t: (b < t).mean() * 100)
    per_seed = pd.DataFrame(columns)
    return per_seed.groupby(level=["model", "experiment"]).mean()


# Metrics of the class itself, beside the BOA. The BOA averages the accuracy on the
# class and on its complement, so a false alarm of a rare class barely moves it; recall
# (1 - omission error), precision (1 - commission error), F1 and IoU look at the class
# pixels only. False alarms are measured where the BOA is not defined at all: on the
# patches without the class.
FALSE_ALARM_SHARE = 0.01


def _class_frame(frame: pd.DataFrame) -> pd.DataFrame:
    positive = frame["tp"] + frame["fn"]
    negative = frame["tn"] + frame["fp"]
    union = frame["tp"] + frame["fp"] + frame["fn"]
    return frame.assign(
        both=(positive > 0) & (negative > 0),
        absent=(positive == 0) & (negative > 0),
        missed=(positive > 0) & (frame["tp"] + frame["fp"] == 0),
        f1=2 * frame["tp"] / (frame["tp"] + union).where(union > 0),
        iou=frame["tp"] / union.where(union > 0),
        false_share=frame["fp"] / negative.where(negative > 0),
    )


def class_metrics_per_seed(counts_by_seed: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """Recall, precision, F1 and IoU of each experiment's class, per model and seed, in %.

    The first four sum every patch's counts over the split. "F1 per patch" and "IoU per
    patch" are medians over the patches where the BOA is defined (both the class and
    its complement present), as the CloudSEN12 median. "% missed" is the share of
    those patches where the model predicts no pixel of the class at all: a BOA of
    exactly 50 %.
    """
    keys = ["model", "experiment"]
    frames = []
    for seed, frame in counts_by_seed.items():
        frame = _class_frame(frame)
        summed = frame.groupby(keys)[list(COUNTS)].sum()
        tp, fp, fn = summed["tp"], summed["fp"], summed["fn"]
        defined = frame[frame["both"]].groupby(keys)
        table = pd.DataFrame({
            "n": defined.size(),
            "recall": tp / (tp + fn) * 100,
            "precision": tp / (tp + fp) * 100,
            "F1": 2 * tp / (2 * tp + fp + fn) * 100,
            "IoU": tp / (tp + fp + fn) * 100,
            "F1 per patch": defined["f1"].median() * 100,
            "IoU per patch": defined["iou"].median() * 100,
            "% missed": defined["missed"].mean() * 100,
        })
        frames.append(table.assign(seed=seed).set_index("seed", append=True))
    return pd.concat(frames)


def class_metrics(counts_by_seed: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """class_metrics_per_seed averaged over the seeds, indexed by model and experiment."""
    return class_metrics_per_seed(counts_by_seed).groupby(level=["model", "experiment"]).mean()


def false_alarms(
    counts_by_seed: Mapping[int, pd.DataFrame], share: float = FALSE_ALARM_SHARE
) -> pd.DataFrame:
    """How much of the class each model invents on the patches without it, in %.

    The patches without the class are left out of its BOA, so a model that paints
    shadow on shadow-free scenes is not penalised there. n is how many such patches
    there are (from the annotation only); then the share of them where the model marks
    at least one pixel, the share where it marks at least `share` of the patch, and
    the mean share of the patch it marks. Per seed, then the mean over the seeds.
    """
    keys = ["model", "experiment"]
    threshold = f"% with ≥ {share * 100:g}% of the patch"
    frames = []
    for seed, frame in counts_by_seed.items():
        frame = _class_frame(frame)
        grouped = frame[frame["absent"]].groupby(keys)
        table = pd.DataFrame({
            "n": grouped.size(),
            "% with any pixel": grouped["fp"].apply(lambda v: (v > 0).mean() * 100),
            threshold: grouped["false_share"].apply(lambda v: (v >= share).mean() * 100),
            "mean % of the patch": grouped["false_share"].mean() * 100,
        })
        frames.append(table.assign(seed=seed).set_index("seed", append=True))
    return pd.concat(frames).groupby(level=keys).mean()


def class_share(counts: pd.DataFrame) -> pd.Series:
    """Percent of each patch's annotated pixels in each experiment's class.

    The class of an experiment is its positive side (cloud is thick plus thin cloud
    against clear and shadow), so its pixels are tp + fn. It comes from the
    annotation alone, so every model of the counts must agree on it.
    """
    totals = counts[list(COUNTS)].sum(axis=1)
    share = (counts["tp"] + counts["fn"]) / totals.where(totals > 0) * 100
    frame = counts[["model", "scene", "experiment"]].assign(share=share)
    spread = frame.groupby(["scene", "experiment"])["share"].agg(["min", "max"])
    if not np.allclose(spread["min"], spread["max"], equal_nan=True):
        raise ValueError("the models disagree on the class share of some patches")
    return spread["min"].rename("share")


def share_bin(share: pd.Series, bins: Sequence[float] = SHARE_BINS) -> pd.Series:
    """Bin label of each share: each range includes its lower edge, the last also 100."""
    labels = share_labels(bins)
    position = np.searchsorted(np.asarray(bins[1:-1]), share.to_numpy(), side="right")
    return pd.Series(
        pd.Categorical([labels[p] for p in position], categories=labels, ordered=True),
        index=share.index, name="bin",
    )


def share_bin_by_experiment(
    share: pd.Series, bins: Mapping[str, Sequence[float]] = SHARE_BINS_BY_EXPERIMENT
) -> pd.Series:
    """Bin label of each (scene, experiment) share, with each experiment's own ranges.

    The labels of all experiments form one ordered category, sorted by their edges,
    so the ranges of any one experiment come out in order.
    """
    edges = sorted({pair for b in bins.values() for pair in zip(b[:-1], b[1:])})
    order = [f"{low:g}–{high:g}%" for low, high in edges]
    parts = []
    for experiment, part in share.groupby(level="experiment"):
        parts.append(share_bin(part, bins[experiment]).astype(str))
    labels = pd.concat(parts).reindex(share.index)
    return pd.Series(
        pd.Categorical(labels, categories=order, ordered=True), index=share.index, name="bin"
    )


def boa_by_share(
    counts_by_seed: Mapping[int, pd.DataFrame],
    bins: Mapping[str, Sequence[float]] = SHARE_BINS_BY_EXPERIMENT,
) -> pd.DataFrame:
    """Median BOA per patch of every model in each range of class share, per experiment.

    Patches are grouped by the share of the experiment's class in them, in that
    experiment's ranges (SHARE_BINS_BY_EXPERIMENT: shadow has narrower ones); within a
    range, the BOA follows the CloudSEN12 convention: the median of the per-patch BOA
    over the patches where it is defined. Returns, per (experiment, bin, model), the
    number of those patches n, each seed's median, their mean and SD.
    """
    frames = list(counts_by_seed.values())
    binned = share_bin_by_experiment(class_share(frames[0]), bins)
    per_seed, sizes = {}, None
    for seed, frame in counts_by_seed.items():
        frame = frame.join(binned, on=["scene", "experiment"]).assign(boa=boa(frame))
        grouped = frame.groupby(["experiment", "bin", "model"], observed=True)["boa"]
        per_seed[f"seed {seed}"] = grouped.median()
        if sizes is None:
            sizes = grouped.count().groupby(level=["experiment", "bin"]).max().rename("n")
    table = _across_seeds(per_seed).join(sizes, on=["experiment", "bin"])
    return table[["n", *[c for c in table.columns if c != "n"]]]


def clear_pixel_audit(counts: pd.DataFrame) -> pd.Series:
    """How many clear pixels the patches carry, to catch padding kept as data.

    Padding kept by a wrong crop is labelled clear and has a fixed size, so it shows
    as a floor under every patch's clear count and as many patches with exactly that
    count. With the 509 window and three padding columns that is 3 x 509 = 1,527.
    Uses one model's rows; the clear count depends on the annotation only.
    """
    first = counts["model"].iloc[0]
    clear = counts[(counts["model"] == first) & (counts["experiment"] == "clear")]
    pixels = (clear["tp"] + clear["fn"]).astype(int)
    annotated = clear[list(COUNTS)].sum(axis=1).astype(int)
    common = pixels[pixels < annotated].value_counts()
    return pd.Series({
        "patches": len(pixels),
        "annotated pixels per patch, min": int(annotated.min()),
        "annotated pixels per patch, max": int(annotated.max()),
        "fewest clear pixels": int(pixels.min()),
        "patches with no clear pixel": int((pixels == 0).sum()),
        "patches with only clear pixels": int((pixels == annotated).sum()),
        "patches with exactly 3 x 509 clear pixels": int((pixels == 3 * 509).sum()),
        "most repeated clear count (patches not fully clear)":
            int(common.index[0]) if len(common) else 0,
        "patches with that count": int(common.iloc[0]) if len(common) else 0,
    })

