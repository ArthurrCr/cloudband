"""What a bias on the score of one class alone does to a trained model.

A loss that weighs false negatives more (Focal Tversky, beta > alpha) predicts more of a
rare class. So does adding a constant b to that class's log-probability before the arg
max, with no training. Sweeping b separates the two: if a cross-entropy model with the
right b reaches the recall and the precision of the Focal Tversky one, the loss moved the
operating point; if it does not, the loss changed what the network separates.

The sweep needs one inference. A pixel becomes shadow once b exceeds its margin, the best
other log-probability minus the shadow one, and what it is otherwise does not depend on
b. So each patch keeps a histogram of the margins, and its confusion matrix at every b is
a cumulative sum. At b = 0 the counts are those of the ordinary arg max.

The bias is a hyperparameter: it is chosen on the validation split and read on the test.

Cloud can be swept as well: the bias then goes on both of its scores, thick and thin.

What bias a patch asks for follows from how rare the class is in it. The BOA averages the
recall of the class and that of the rest, so with a share p of the patch a missed pixel
costs as much as (1 - p) / p false ones, and with calibrated probabilities the BOA is
highest at a bias of log((1 - p) / p) (Menon et al., 2021, "Long-tail learning via logit
adjustment", arXiv 2007.07314). expected_bias gives it and by_share compares it with the
bias that is in fact the best.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval.experiments import (
    EXPERIMENTS,
    PREDICTED_SHADOW,
    PREDICTED_THICK_CLOUD,
    PREDICTED_THIN_CLOUD,
)
from cloudband.labels import cloudsen12 as labels
from cloudband.train.normalize import dynamic_z_score

# Added to the log-probability of the swept class; 0 is the arg max.
BIASES = np.round(np.arange(-40, 41) / 10, 1)
CLEAR, CLOUD, SHADOW = range(len(EXPERIMENTS))
CLASSES = len(EXPERIMENTS)
# The outputs of the networks that make up each class that can be swept.
OUTPUTS = {
    "cloud": (PREDICTED_THICK_CLOUD, PREDICTED_THIN_CLOUD),
    "shadow": (PREDICTED_SHADOW,),
}


@dataclass(frozen=True)
class Sweep:
    """Pixels of every patch by annotated and predicted class, at every bias.

    counts[model, patch, bias, annotated, predicted], classes in the order of EXPERIMENTS.
    """

    models: tuple[str, ...]
    scenes: tuple[str, ...]
    rois: tuple[str, ...]
    biases: np.ndarray
    counts: np.ndarray

    def of(self, model: str) -> np.ndarray:
        return self.counts[self.models.index(model)]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with partial.open("wb") as handle:
            np.savez_compressed(
                handle, models=np.array(self.models), scenes=np.array(self.scenes),
                rois=np.array(self.rois), biases=self.biases, counts=self.counts,
            )
        partial.replace(path)

    @classmethod
    def load(cls, path: Path) -> Sweep:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                tuple(data["models"].tolist()), tuple(data["scenes"].tolist()),
                tuple(data["rois"].tolist()), data["biases"], data["counts"],
            )


def annotated_classes(annotation: np.ndarray) -> np.ndarray:
    """Class of each pixel in the order of EXPERIMENTS, -1 where there is no annotation."""
    classes = np.full(annotation.shape, -1, dtype=np.int64)
    for index, name in enumerate(EXPERIMENTS):
        classes[labels.label_masks(annotation)[name]] = index
    return classes


def sweep_patch(
    log_probabilities: torch.Tensor,
    annotated: torch.Tensor,
    biases: torch.Tensor,
    experiment: str = "shadow",
) -> np.ndarray:
    """counts[bias, annotated, predicted] of one patch, from its (4, H, W) scores."""
    swept, outputs = EXPERIMENTS.index(experiment), list(OUTPUTS[experiment])
    # without a bias on it, a pixel of another class is clear or the one left of cloud
    # and shadow
    left = CLOUD if swept == SHADOW else SHADOW
    others = log_probabilities.clone()
    others[outputs] = -torch.inf
    best, winner = others.max(dim=0)
    is_left = torch.isin(winner, torch.tensor(OUTPUTS[EXPERIMENTS[left]], device=winner.device))
    margin = best - log_probabilities[outputs].amax(dim=0)
    # index of the first bias above the margin; len(biases) when none is
    first = torch.searchsorted(biases, margin.contiguous(), right=True)

    steps = len(biases) + 1
    keep = annotated >= 0
    key = (annotated[keep] * 2 + is_left[keep].long()) * steps + first[keep]
    histogram = torch.bincount(key, minlength=CLASSES * 2 * steps).reshape(CLASSES, 2, steps)
    histogram = histogram.cpu().numpy()

    turned = histogram.cumsum(axis=2)[:, :, :-1]
    stays = histogram.sum(axis=2, keepdims=True) - turned
    counts = np.empty((len(biases), CLASSES, CLASSES), dtype=np.int32)
    counts[:, :, CLEAR] = stays[:, 0].T
    counts[:, :, left] = stays[:, 1].T
    counts[:, :, swept] = turned.sum(axis=1).T
    return counts


def sweep_scores(
    samples: Iterable[Sample],
    score: Callable[[np.ndarray], Mapping[str, torch.Tensor]],
    names: Sequence[str],
    device: str = "cpu",
    biases: np.ndarray = BIASES,
    experiment: str = "shadow",
) -> Sweep:
    """The sweep of any models, given what turns a patch into their log-probabilities."""
    grid = torch.as_tensor(biases, dtype=torch.float32, device=device)
    scenes, rois, counts = [], [], []
    for sample in samples:
        annotated = torch.from_numpy(annotated_classes(sample.annotation)).to(device)
        scores = score(sample.image)
        counts.append(
            np.stack([sweep_patch(scores[n], annotated, grid, experiment) for n in names])
        )
        scenes.append(sample.identifier)
        rois.append(sample.roi_id)
    if not counts:
        raise ValueError("no samples were scored")
    return Sweep(
        tuple(names), tuple(scenes), tuple(rois), np.asarray(biases), np.stack(counts, axis=1)
    )


def member_scores(
    members: Mapping[str, torch.nn.Module],
    ensembles: Mapping[str, tuple[str, ...]],
    device: str = "cpu",
) -> Callable[[np.ndarray], dict[str, torch.Tensor]]:
    """From a patch to the (4, H, W) log-probabilities of every member and ensemble. An
    ensemble's score is the log of its members' mean softmax."""
    for model in members.values():
        model.to(device).eval()

    def score(image: np.ndarray) -> dict[str, torch.Tensor]:
        batch = torch.from_numpy(dynamic_z_score(image.astype(np.float32))).unsqueeze(0)
        with torch.no_grad():
            logits = {n: m(batch.to(device))[0].float() for n, m in members.items()}
            scores = {n: torch.log_softmax(v, dim=0) for n, v in logits.items()}
            for name, parts in ensembles.items():
                mean = torch.stack([torch.softmax(logits[p], dim=0) for p in parts]).mean(0)
                scores[name] = mean.log()
        return scores

    return score


def sweep_models(
    samples: Iterable[Sample],
    members: Mapping[str, torch.nn.Module],
    ensembles: Mapping[str, tuple[str, ...]],
    device: str = "cpu",
    biases: np.ndarray = BIASES,
    experiment: str = "shadow",
) -> Sweep:
    """The sweep of every member and ensemble, with the scoring of eval/phase2.score_models."""
    score = member_scores(members, ensembles, device)
    return sweep_scores(samples, score, (*members, *ensembles), device, biases, experiment)


# ---- metrics along the sweep -----------------------------------------------------


def binary_counts(confusion: np.ndarray, experiment: str) -> dict[str, np.ndarray]:
    """tp, tn, fp and fn of one class from [..., annotated, predicted]."""
    k = EXPERIMENTS.index(experiment)
    tp = confusion[..., k, k].astype(np.int64)
    fn = confusion[..., k, :].sum(axis=-1) - tp
    fp = confusion[..., :, k].sum(axis=-1) - tp
    return {"tp": tp, "tn": confusion.sum(axis=(-2, -1)) - tp - fn - fp, "fp": fp, "fn": fn}


# What the BOA of a patch without the class (or without the rest) is. LEFT_OUT is what
# the code of CloudSEN12 does (docs/AUDIT.md); the others only test how much it matters.
LEFT_OUT, OTHER_RECALL, FULL_RECALL, NO_RECALL = (
    "left out", "recall of the other class", "missing recall = 100", "missing recall = 0",
)
ABSENT = (LEFT_OUT, OTHER_RECALL, FULL_RECALL, NO_RECALL)


def _boa(c: Mapping[str, np.ndarray], absent: str = LEFT_OUT) -> np.ndarray:
    if absent not in ABSENT:
        raise ValueError(f"absent is one of {ABSENT}, not {absent!r}")
    with np.errstate(invalid="ignore", divide="ignore"):
        of_class, of_rest = c["tp"] / (c["tp"] + c["fn"]), c["tn"] / (c["tn"] + c["fp"])
    if absent != LEFT_OUT:
        value = {FULL_RECALL: 1.0, NO_RECALL: 0.0}.get(absent)
        # the one that is missing takes the value only where the other exists, so a patch
        # with no annotated pixel has no BOA in any of the ways
        of_class, of_rest = (
            np.where(np.isnan(one) & ~np.isnan(other), other if value is None else value, one)
            for one, other in ((of_class, of_rest), (of_rest, of_class))
        )
    return 50 * (of_class + of_rest)


def curve(
    confusion: np.ndarray,
    biases: np.ndarray,
    experiment: str = "shadow",
    absent: str = LEFT_OUT,
) -> pd.DataFrame:
    """Metrics (%) of one model at every bias, from counts[patch, bias, ...].

    Recall, precision and F1 sum the pixels of the split; "median BOA" is the CloudSEN12
    convention, over the patches that hold the class and its complement unless absent, one
    of ABSENT, says how to count the others.
    """
    pooled = binary_counts(confusion.sum(axis=0, dtype=np.int64), experiment)
    tp, fp, fn = pooled["tp"], pooled["fp"], pooled["fn"]
    with np.errstate(invalid="ignore", divide="ignore"):
        table = pd.DataFrame({
            "recall": 100 * tp / (tp + fn),
            "precision": 100 * tp / (tp + fp),
            "F1": 200 * tp / (2 * tp + fp + fn),
        })
    table["median BOA"] = np.nanmedian(
        _boa(binary_counts(confusion, experiment), absent), axis=0
    )
    return table.set_index(pd.Index(biases, name="bias"))


def best_bias(validation: pd.DataFrame, metric: str) -> float:
    """The bias of highest metric on the validation; among equals, the closest to 0."""
    best = validation.index[validation[metric] == validation[metric].max()]
    return float(min(best, key=abs))


def bias_for_recall(validation: pd.DataFrame, recall: float) -> float:
    """The bias whose validation recall is closest to the wanted one."""
    return float((validation["recall"] - recall).abs().idxmin())


def matched_recall(
    base: Sequence[tuple[np.ndarray, np.ndarray]],
    target: Sequence[tuple[np.ndarray, np.ndarray]],
    biases: np.ndarray,
) -> pd.DataFrame:
    """The base model moved to the target's shadow recall, seed by seed, read on the test.

    base and target are (validation, test) counts[patch, bias, ...] of each seed. The
    base's bias is the one that gives, on the validation, the recall that the target has
    there without a bias. The rows are the base as trained, the base moved and the target
    as trained: when the last two share recall and precision, the losses differ by an
    operating point only.
    """
    rows = []
    for seed, (b, t) in enumerate(zip(base, target, strict=True)):
        wanted = curve(t[0], biases).loc[0.0, "recall"]
        bias = bias_for_recall(curve(b[0], biases), wanted)
        base_test, target_test = curve(b[1], biases), curve(t[1], biases)
        rows += [
            {"seed": seed, "model": "base", "bias": 0.0, **base_test.loc[0.0]},
            {"seed": seed, "model": "base, moved", "bias": bias, **base_test.loc[bias]},
            {"seed": seed, "model": "target", "bias": 0.0, **target_test.loc[0.0]},
        ]
    return pd.DataFrame(rows).set_index(["model", "seed"])


def largest_gap(found: Sweep, model: str, counts: pd.DataFrame, experiment: str) -> float:
    """Largest share of a patch that the model's sweep at bias 0 counts otherwise than
    counts, the saved rows of that model (scene, experiment, tp, tn, fp, fn)."""
    expected = counts[counts["experiment"] == experiment].set_index("scene")
    expected = expected.loc[list(found.scenes)]
    zero = int(np.flatnonzero(found.biases == 0)[0])
    got = binary_counts(found.of(model)[:, zero], experiment)
    pixels = sum(got.values())
    return max(
        float((np.abs(values - expected[name].to_numpy()) / pixels).max())
        for name, values in got.items()
    )


# ---- the bias that the share of the class asks for ----------------------------------

SHARE_GROUPS = 5


def shares(confusion: np.ndarray, experiment: str) -> np.ndarray:
    """Share of each patch annotated as the class, from counts[patch, bias, ...]; nan
    where the class or the rest is absent, as these patches have no BOA."""
    annotated = confusion[:, 0].sum(axis=-1, dtype=np.int64)
    with np.errstate(invalid="ignore"):
        share = annotated[:, EXPERIMENTS.index(experiment)] / annotated.sum(axis=1)
    return np.where((share > 0) & (share < 1), share, np.nan)


def expected_bias(share: np.ndarray) -> np.ndarray:
    """log((1 - p) / p), the bias of highest BOA under calibrated probabilities."""
    return np.log((1 - share) / share)


def by_share(
    seeds: Sequence[np.ndarray],
    biases: np.ndarray,
    experiment: str,
    groups: int = SHARE_GROUPS,
) -> pd.DataFrame:
    """The expected and the best bias in groups of patches, from the rarest to the most
    common share of the class.

    seeds are counts[patch, bias, ...] of one network, one per seed. The best bias is the
    one of highest median BOA in the group, read on those same patches: it shows what the
    metric rewards and is no estimate of how a chosen bias would do.
    """
    share = shares(seeds[0], experiment)
    group = pd.qcut(share, groups, labels=False, duplicates="drop")
    rows = []
    for number in np.unique(group[~np.isnan(group)]):
        inside = group == number
        curves = [curve(counts[inside], biases, experiment) for counts in seeds]
        best = [best_bias(c, "median BOA") for c in curves]
        gains = [c.loc[b, "median BOA"] - c.loc[0.0, "median BOA"]
                 for c, b in zip(curves, best, strict=True)]
        rows.append({
            "patches": int(inside.sum()),
            "class share (%)": 100 * float(np.median(share[inside])),
            "expected bias": float(np.median(expected_bias(share[inside]))),
            "best bias": float(np.mean(best)),
            "lowest seed": min(best),
            "highest seed": max(best),
            "median BOA gain": float(np.mean(gains)),
        })
    return pd.DataFrame(rows).rename_axis("group")


# ---- differences at chosen points --------------------------------------------------

DRAWS = 2000


def _pooled(counts: np.ndarray) -> dict[str, np.ndarray]:
    tp, _, fp, fn = np.moveaxis(counts, -1, 0)
    return {
        "recall": 100 * tp / (tp + fn),
        "precision": 100 * tp / (tp + fp),
        "F1": 200 * tp / (2 * tp + fp + fn),
    }


def shadow_at(
    confusions: Sequence[np.ndarray], positions: Sequence[int], experiment: str = "shadow"
) -> np.ndarray:
    """[seed, patch, (tp, tn, fp, fn)] of the class, shadow unless another is named, each
    seed at its own bias position."""
    rows = []
    for confusion, position in zip(confusions, positions, strict=True):
        found = binary_counts(confusion[:, position], experiment)
        rows.append(np.stack([found[name] for name in ("tp", "tn", "fp", "fn")], axis=-1))
    return np.stack(rows).astype(float)


def contrast(
    terms: Sequence[tuple[int, np.ndarray]],
    rois: Sequence[str],
    draws: int = DRAWS,
    seed: int = 0,
    *,
    share_seeds: bool = False,
    absent: str = LEFT_OUT,
) -> pd.DataFrame:
    """A signed sum of models, each given by shadow_at, for every metric, in points.

    ((1, a), (-1, b)) is a minus b; four terms give an interaction. "BOA per ROI" is the
    mean over ROIs of the BOA of the ROI's summed pixels, the unit of eval/phase2. The 95%
    interval resamples the ROIs, the same ones for every term, and the seeds of each term
    apart. share_seeds draws the same seeds for every term, for terms that are the same
    networks read at two points. absent, one of ABSENT, changes the median BOA only.
    """
    codes, names = pd.factorize(np.asarray(rois))
    count = len(names)
    patches = [np.flatnonzero(codes == roi) for roi in range(count)]
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, count, (draws, count))
    weights = np.stack([np.bincount(pick, minlength=count) for pick in picks]).astype(float)
    shared = rng.integers(0, len(terms[0][1]), (draws, len(terms[0][1]))) if share_seeds else None

    point: dict[str, float] = {}
    sampled: dict[str, np.ndarray] = {}
    for sign, counts in terms:
        by_roi = np.stack([counts[:, index].sum(axis=1) for index in patches], axis=1)
        per_patch = _boa(
            dict(zip(("tp", "tn", "fp", "fn"), np.moveaxis(counts, -1, 0))), absent
        )
        per_roi = _boa(dict(zip(("tp", "tn", "fp", "fn"), np.moveaxis(by_roi, -1, 0))))
        defined = ~np.isnan(per_roi).any(axis=0)
        values = _pooled(by_roi.sum(axis=1))
        values["median BOA"] = np.nanmedian(per_patch, axis=1)
        values["BOA per ROI"] = per_roi[:, defined].mean(axis=1)
        resampled = _pooled(np.einsum("br,krq->bkq", weights, by_roi))
        resampled["median BOA"] = np.stack([
            np.nanmedian(per_patch[:, np.concatenate([patches[r] for r in pick])], axis=1)
            for pick in picks
        ])
        kept = weights[:, defined]
        resampled["BOA per ROI"] = (kept @ per_roi[:, defined].T) / kept.sum(1, keepdims=True)
        seeds = rng.integers(0, len(counts), (draws, len(counts))) if shared is None else shared
        for metric, value in values.items():
            draw = np.take_along_axis(resampled[metric], seeds, axis=1).mean(axis=1)
            point[metric] = point.get(metric, 0.0) + sign * float(value.mean())
            sampled[metric] = sampled.get(metric, 0.0) + sign * draw
    bounds = {metric: np.percentile(draw, [2.5, 97.5]) for metric, draw in sampled.items()}
    table = pd.DataFrame({
        "diff": point,
        "ci95 low": {metric: low for metric, (low, _) in bounds.items()},
        "ci95 high": {metric: high for metric, (_, high) in bounds.items()},
    })
    return table.rename_axis("metric")


# ---- tests ---------------------------------------------------------------------------

TEST_DRAWS = 10_000
TESTED = ("median BOA", "precision", "F1")


def swap_test(
    a: np.ndarray,
    b: np.ndarray,
    rois: Sequence[str],
    draws: int = TEST_DRAWS,
    seed: int = 0,
    absent: str = LEFT_OUT,
) -> pd.Series:
    """Two-sided p-value of a minus b for each metric in TESTED, a and b given by shadow_at.

    If the two did not differ, swapping them inside a ROI would change nothing but chance:
    each draw swaps them, all seeds together, in about half of the ROIs. It asks whether
    the difference holds over other ROIs for these trained networks. How much it changes
    with the seed is in the interval of contrast, so read both.
    """
    codes, names = pd.factorize(np.asarray(rois))
    rng = np.random.default_rng(seed)
    swaps = rng.random((draws, len(names))) < 0.5

    def by_roi(counts):
        return np.stack([counts[:, codes == r].sum(axis=1) for r in range(len(names))], axis=1)

    def boa_of(counts):
        return _boa(dict(zip(("tp", "tn", "fp", "fn"), np.moveaxis(counts, -1, 0))), absent)

    (roi_a, roi_b), (boa_a, boa_b) = map(by_roi, (a, b)), map(boa_of, (a, b))
    defined = ~np.isnan(boa_a).any(axis=0) & ~np.isnan(boa_b).any(axis=0)
    boa_a, boa_b, patch_roi = boa_a[:, defined], boa_b[:, defined], codes[defined]

    def differences(swapped):
        change = np.einsum("dr,srk->dsk", swapped.astype(float), roi_b - roi_a)
        first = _pooled(roi_a.sum(axis=1) + change)
        second = _pooled(roi_b.sum(axis=1) - change)
        found = {m: (first[m] - second[m]).mean(axis=1) for m in TESTED if m != "median BOA"}
        of_patch = swapped[:, patch_roi]
        found["median BOA"] = np.mean([
            np.median(np.where(of_patch, y, x), axis=1) - np.median(np.where(of_patch, x, y), axis=1)
            for x, y in zip(boa_a, boa_b, strict=True)
        ], axis=0)
        return found

    observed = differences(np.zeros((1, len(names)), dtype=bool))
    blocks = [differences(swaps[i : i + 500]) for i in range(0, draws, 500)]
    return pd.Series({
        m: (1 + sum((np.abs(block[m]) >= abs(observed[m][0]) - 1e-9).sum() for block in blocks))
        / (draws + 1)
        for m in TESTED
    }, name="p")


def weighted_medians(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Median of values with each one repeated weights[draw, value] times, for every draw;
    nan where a draw holds none."""
    present = ~np.isnan(values)
    order = np.argsort(values[present])
    values = values[present][order]
    reached = np.cumsum(weights[:, present][:, order], axis=1)
    total = reached[:, -1:]
    low = (reached <= np.floor((total - 1) / 2)).sum(axis=1)
    high = (reached <= np.floor(total / 2)).sum(axis=1)
    last = len(values) - 1
    medians = (values[np.minimum(low, last)] + values[np.minimum(high, last)]) / 2
    return np.where(total[:, 0] > 0, medians, np.nan)


def fall_with_share(
    seeds: Sequence[np.ndarray],
    rois: Sequence[str],
    biases: np.ndarray,
    experiment: str,
    groups: int = SHARE_GROUPS,
    draws: int = 1000,
    seed: int = 0,
) -> pd.Series:
    """Best bias in the group of by_share where the class is rarest minus the one where it is
    most common, with a 95% interval over ROIs and seeds. The groups are kept as they are."""
    group = pd.qcut(shares(seeds[0], experiment), groups, labels=False, duplicates="drop")
    codes, names = pd.factorize(np.asarray(rois))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(names), (draws, len(names)))
    of_roi = np.stack([np.bincount(p, minlength=len(names)) for p in picks]).astype(np.float32)
    chosen = rng.integers(0, len(seeds), (draws, len(seeds)))
    closest = np.argsort(np.abs(biases), kind="stable")

    def best(medians):
        return biases[closest][np.argmax(medians[:, closest], axis=1)]

    points, sampled = [], []
    for number in (0, np.nanmax(group)):
        inside = group == number
        weights = of_roi[:, codes[inside]]
        values = [_boa(binary_counts(counts[inside], experiment)) for counts in seeds]
        points.append(np.mean([best(np.nanmedian(v, axis=0)[None])[0] for v in values]))
        per_seed = np.stack([
            best(np.stack([weighted_medians(v[:, i], weights) for i in range(len(biases))], axis=1))
            for v in values
        ], axis=1)
        sampled.append(np.take_along_axis(per_seed, chosen, axis=1).mean(axis=1))
    low, high = np.percentile(sampled[0] - sampled[1], [2.5, 97.5])
    return pd.Series({
        "rarest": points[0], "most common": points[1], "fall": points[0] - points[1],
        "ci95 low": low, "ci95 high": high,
    })
