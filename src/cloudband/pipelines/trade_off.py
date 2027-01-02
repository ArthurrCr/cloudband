"""What the shadow score gains and the score of the mask loses along the bias.

E26 in docs/experimentos.md, with the rule and the predictions written before the
intervals. final_mask reads the bias of highest shadow score, the far end of the curve.
Here the whole way to it is read, with four questions:

- how much shadow score is left when the mask may lose only a little on the validation;
- where the mask loses: in one patch its BOA falls when the clear pixels lost for each
  contaminated one recovered exceed the clear pixels that the patch has for each
  contaminated one. That ratio is the price the patch puts on a contaminated pixel, and
  the pooled one, (1 - p) / p over all pixels, only speaks for the pooled BOA;
- how the change depends on the way patches are added up;
- whether a loss made to find more shadow, Focal Tversky, makes the same exchange.

Everything comes from counts saved before; no model is run.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cloudband.eval import operating_point as sweep
from cloudband.eval.phase2 import holm
from cloudband.pipelines import kappaset, operating_point, significance
from cloudband.pipelines.boa_price import PublishedSweeps
from cloudband.pipelines.final_mask import cases, chosen, invalid_at
from cloudband.pipelines.kappaset import External
from cloudband.pipelines.l1c13_eval import FT_SUFFIX, LABELS, TRAINED
from cloudband.pipelines.label_edges import (
    _interval,
    _over_seeds,
    _patch_boa,
    _roi_weights,
)
from cloudband.pipelines.operating_point import Sweeps
from cloudband.pipelines.phase2_eval import published_name

LIMITS = (0.25, 0.5, 1.0)  # points of median BOA the mask may lose on the validation
MAIN_LIMIT = 0.5
FIXED = (0.5, 1.0)
CLEAR_EDGES = (0, 10, 25, 50, 75, 100)  # % of the patch
HELD_TOGETHER = 50
RANDOM_SETS = 1000
READ = {"shadow": sweep.shadow_at, "mask": invalid_at}
BEST_SHADOW = "best shadow score"
CHOICE_DRAWS = 1000
CHUNK = 500
ZERO = int(np.flatnonzero(sweep.BIASES == 0)[0])


def limit_name(limit: float) -> str:
    return f"mask loss up to {limit:g}"


def fixed_name(bias: float) -> str:
    return f"bias of {bias:g}"


# ---- choosing the bias -----------------------------------------------------------------


def patch_scores(counts: np.ndarray) -> dict[str, np.ndarray]:
    """The BOA of every patch at every bias, [patch, bias], of the shadow and of the mask of
    cloud and shadow. The BOA of the mask is that of clear, its complement."""
    return {
        "shadow": sweep._boa(sweep.binary_counts(counts, "shadow")),
        "mask": sweep._boa(sweep.binary_counts(counts, "clear")),
    }


def within_limit(shadow: np.ndarray, mask: np.ndarray, limit: float) -> np.ndarray:
    """Position of the bias of highest shadow score among those whose mask score is at most
    limit below the one with no bias, from [..., bias]; among equals, the closest to 0."""
    order = np.argsort(np.abs(sweep.BIASES), kind="stable")
    allowed = mask >= mask[..., [ZERO]] - limit - 1e-9
    return order[np.where(allowed, shadow, -np.inf)[..., order].argmax(axis=-1)]


def positions(validation: Sequence[np.ndarray]) -> dict[str, list[int]]:
    """The biases that are compared, each as one position per seed."""
    found = {BEST_SHADOW: chosen(validation)}
    medians = [
        {name: np.nanmedian(boa, axis=0) for name, boa in patch_scores(v).items()}
        for v in validation
    ]
    for limit in LIMITS:
        found[limit_name(limit)] = [
            int(within_limit(m["shadow"], m["mask"], limit)) for m in medians
        ]
    for bias in FIXED:
        at = int(np.flatnonzero(sweep.BIASES == bias)[0])
        found[fixed_name(bias)] = [at] * len(validation)
    return found


# ---- the change of the two scores ------------------------------------------------------


def medians(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """sweep.weighted_medians in blocks of draws, to keep the memory low."""
    return np.concatenate([
        sweep.weighted_medians(values, weights[i : i + CHUNK])
        for i in range(0, len(weights), CHUNK)
    ])


def _supported(table: pd.DataFrame, families: list[str]) -> pd.DataFrame:
    table["p holm"] = table.groupby(level=families)["p"].transform(holm)
    apart = (table["ci95 low"] > 0) | (table["ci95 high"] < 0)
    table["supported"] = apart & (table["p holm"] < significance.LEVEL)
    table["small loss"] = table["ci95 low"] > -significance.NEGLIGIBLE
    return table


def table_changes(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    external: External | None = None,
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """The change of the two median BOA for each bias, with its interval over ROIs and
    seeds and the p-value of the swap test, adjusted over the models, settings and scores of
    one way to choose the bias."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        weights = _roi_weights(units, draws, seed)
        still = [ZERO] * len(test)
        for score, read in READ.items():
            before_counts = read(test, still)
            before = _over_seeds([medians(b, weights) for b in _patch_boa(before_counts)], seed)
            for name, at in positions(validation).items():
                after_counts = read(test, at)
                after = _over_seeds(
                    [medians(b, weights) for b in _patch_boa(after_counts)], seed
                )
                rows[name, setting, model, score] = {
                    "bias": float(np.mean(sweep.BIASES[at])),
                    "without": before[0], "with": after[0], **_interval(after - before),
                    "p": sweep.swap_test(after_counts, before_counts, units)["median BOA"],
                }
    table = pd.DataFrame(rows).T.rename_axis(["constant", "setting", "model", "score"])
    return _supported(table, ["constant"])


def table_choice(
    cloudsen12: Sweeps | list,
    published: PublishedSweeps | None = None,
    external: External | None = None,
    draws: int = CHOICE_DRAWS,
    seed: int = 0,
    of_validation: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The same changes with the bias chosen again in every draw: the ROIs of the validation
    are resampled, the bias is chosen on them, and the change is read on resampled ROIs of
    the test. "bias low" and "bias high" hold 95% of the biases, the mean of the seeds. A list
    of cases needs of_validation, the ROI of each patch of its validation."""
    limits = {BEST_SHADOW: np.inf, limit_name(MAIN_LIMIT): MAIN_LIMIT}
    if of_validation is None:
        of_validation = cloudsen12["", kappaset.seeds()[0], "validation"].rois
    rows = {}
    along = np.flatnonzero(sweep.BIASES >= 0)
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        weights = {
            "validation": _roi_weights(of_validation, draws, seed + 1),
            "test": _roi_weights(units, draws, seed),
        }
        curves = {
            split: [
                {
                    score: np.stack([medians(boa[:, b], weights[split]) for b in along], axis=1)
                    for score, boa in patch_scores(counts).items()
                }
                for counts in seeds
            ]
            for split, seeds in (("validation", validation), ("test", test))
        }
        for name, limit in limits.items():
            # on along, position 0 is no bias and the closest to 0 comes first
            at = [
                np.where(c["mask"] >= c["mask"][:, :1] - limit - 1e-9, c["shadow"], -np.inf)
                .argmax(axis=1)
                for c in curves["validation"]
            ]
            biases = _over_seeds([sweep.BIASES[along][a] for a in at], seed)
            low, high = np.percentile(biases[1:], [2.5, 97.5])
            for score in READ:
                change = _over_seeds([
                    np.take_along_axis(c[score], a[:, None], axis=1)[:, 0] - c[score][:, 0]
                    for c, a in zip(curves["test"], at, strict=True)
                ], seed)
                rows[name, setting, model, score] = {
                    "bias": biases[0], "bias low": low, "bias high": high, **_interval(change),
                }
    return pd.DataFrame(rows).T.rename_axis(["constant", "setting", "model", "score"])


def table_pooled(
    cloudsen12: Sweeps | list,
    published: PublishedSweeps | None = None,
    external: External | None = None,
) -> pd.DataFrame:
    """With the pixels of every patch added up: the F1 of the mask of cloud and shadow with no
    bias and what the biases change in it, and the bias of highest pooled BOA on the test
    beside the one that the share of the class gives, ln((1 - p) / p), for shadow and for the
    mask."""
    def f1(pooled: np.ndarray) -> float:
        hit = pooled[1:, 1:].sum()
        return 200 * hit / (2 * hit + pooled[0, 1:].sum() + pooled[1:, 0].sum())

    def best(pooled: np.ndarray, one: int) -> tuple[float, float]:
        inside, outside = pooled[:, one], np.delete(pooled, one, axis=1).sum(axis=1)
        boa = inside[:, one] / inside.sum(axis=1) - outside[:, one] / outside.sum(axis=1)
        price = np.log(outside[0].sum() / inside[0].sum())
        return sweep.BIASES[boa.argmax()], price if one else -price

    rows = {}
    for setting, model, validation, test, _ in cases(cloudsen12, published, external):
        pooled = [t.astype(float).sum(axis=0) for t in test]
        at = positions(validation)
        level = {
            name: np.mean([f1(p[b]) for p, b in zip(pooled, biases, strict=True)])
            for name, biases in {
                "none": [ZERO] * len(test), BEST_SHADOW: at[BEST_SHADOW],
                limit_name(MAIN_LIMIT): at[limit_name(MAIN_LIMIT)],
            }.items()
        }
        row = {"mask F1": level.pop("none")}
        row |= {f"change in mask F1, {name}": v - row["mask F1"] for name, v in level.items()}
        for label, one in (("shadow", sweep.SHADOW), ("mask", sweep.CLEAR)):
            found = [best(p, one) for p in pooled]
            row[f"best bias, {label}"], row[f"expected bias, {label}"] = np.mean(found, axis=0)
        rows[setting, model] = row
    return pd.DataFrame(rows).T.rename_axis(["setting", "model"])


# ---- where and how the mask loses ------------------------------------------------------


def patch_price(counts: np.ndarray) -> np.ndarray:
    """Clear pixels per contaminated one of every patch, from [patch, bias, ...]; nan in the
    patches with only one of the two, whose mask has no BOA."""
    annotated = counts[:, ZERO].sum(axis=-1, dtype=np.int64)
    clear, contaminated = annotated[:, sweep.CLEAR], annotated[:, sweep.CLEAR + 1 :].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        price = clear / contaminated
    return np.where((clear > 0) & (contaminated > 0), price, np.nan)


def _exchange(test: Sequence[np.ndarray], at: Sequence[int]) -> float:
    """Clear pixels lost per contaminated one recovered, over the test, mean of the seeds."""
    rates = []
    for counts, position in zip(test, at, strict=True):
        summed = counts.sum(axis=0, dtype=np.int64)
        change = (summed[ZERO] - summed[position])[:, sweep.CLEAR].astype(float)
        rates.append(change[sweep.CLEAR] / change[sweep.CLEAR + 1 :].sum())
    return float(np.mean(rates))


def table_by_clear(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    external: External | None = None,
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """The median, over the patches of each group of clear sky, of the change that the bias
    of best shadow score makes in the BOA of the mask."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        weights = _roi_weights(units, draws, seed)
        price = patch_price(test[0])
        clear = 100 * price / (1 + price)
        group = pd.cut(clear, CLEAR_EDGES, labels=False)
        moved, still = (
            _patch_boa(invalid_at(test, p)) for p in (chosen(validation), [ZERO] * len(test))
        )
        for number, (low, high) in enumerate(itertools.pairwise(CLEAR_EDGES)):
            inside = group == number
            if not inside.any():
                continue
            change = [(a - b)[inside] for a, b in zip(moved, still, strict=True)]
            drawn = _over_seeds([medians(c, weights[:, inside]) for c in change], seed)
            rows[setting, model, f"{low}-{high}"] = {
                "patches": int(inside.sum()), **_interval(drawn),
                "falls in (% of patches)": 100 * np.mean([(c < -1e-9).mean() for c in change]),
                "price, median": float(np.nanmedian(price[inside])),
            }
    return pd.DataFrame(rows).T.rename_axis(["setting", "model", "clear sky (%)"])


def table_held(
    cloudsen12: Sweeps | list,
    published: PublishedSweeps | None = None,
    external: External | None = None,
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Which patches make the median score of the mask fall: the change that the bias of best
    shadow score makes when the patches of one group of clear sky, or of every group up to
    HELD_TOGETHER % of clear sky, stay without it. "left of the fall" is the share of the whole
    change that remains."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        weights = _roi_weights(units, draws, seed)
        price = patch_price(test[0])
        clear = 100 * price / (1 + price)
        moved, still = (
            _patch_boa(invalid_at(test, p)) for p in (chosen(validation), [ZERO] * len(test))
        )
        before = _over_seeds([medians(s, weights) for s in still], seed)
        groups = {"none": np.zeros(len(clear), dtype=bool)} | {
            f"{low}-{high}": (clear > low) & (clear <= high)
            for low, high in itertools.pairwise(CLEAR_EDGES)
        } | {f"0-{HELD_TOGETHER}, together": clear <= HELD_TOGETHER}
        for name, held in groups.items():
            mixed = [np.where(held, s, m) for m, s in zip(moved, still, strict=True)]
            after = _over_seeds([medians(m, weights) for m in mixed], seed)
            rows[setting, model, name] = {"patches held": int(held.sum()),
                                          **_interval(after - before)}
    table = pd.DataFrame(rows).T.rename_axis(["setting", "model", "held without the bias"])
    whole = table["diff"].xs("none", level=2)
    table["left of the fall (%)"] = [
        100 * d / whole[s, m] for (s, m, _), d in table["diff"].items()
    ]
    return table


def table_held_at_random(
    cloudsen12: Sweeps | list,
    published: PublishedSweeps | None = None,
    external: External | None = None,
    sets: int = RANDOM_SETS,
    seed: int = 0,
) -> pd.DataFrame:
    """The reference of table_held: the same change when the patches that stay without the bias
    are as many as the ones up to HELD_TOGETHER % of clear sky, but drawn at random among the
    patches with a score. "low" and "high" hold 95% of the sets."""
    rows = {}
    for setting, model, validation, test, _ in cases(cloudsen12, published, external):
        price = patch_price(test[0])
        scored = np.flatnonzero(np.isfinite(price))
        held = int((100 * price[scored] / (1 + price[scored]) <= HELD_TOGETHER).sum())
        moved, still = (
            _patch_boa(invalid_at(test, p))[:, scored]
            for p in (chosen(validation), [ZERO] * len(test))
        )
        before = np.nanmedian(still, axis=1)
        rng = np.random.default_rng(seed)
        changes = []
        for _ in range(sets):
            out = np.zeros(len(scored), dtype=bool)
            out[rng.choice(len(scored), held, replace=False)] = True
            changes.append((np.nanmedian(np.where(out, still, moved), axis=1) - before).mean())
        rows[setting, model] = {
            "patches held": held, "whole change": (np.nanmedian(moved, axis=1) - before).mean(),
            "diff": np.mean(changes), "low": np.percentile(changes, 2.5),
            "high": np.percentile(changes, 97.5),
        }
    return pd.DataFrame(rows).T.rename_axis(["setting", "model"])


def table_spent_by_clear(
    cloudsen12: Sweeps, published: PublishedSweeps, external: External | None = None
) -> pd.DataFrame:
    """The clear pixels lost per contaminated one recovered with the bias of best shadow
    score, in the patches of each group of clear sky and in all of them, beside the price of
    the median patch, and the share of the patches where it spends more than their price."""
    rows = {}
    for setting, model, validation, test, _ in cases(cloudsen12, published, external):
        lost, recovered = [], []
        for counts, position in zip(test, positions(validation)[BEST_SHADOW], strict=True):
            moved = counts[:, position].astype(float) - counts[:, ZERO]
            lost.append(moved[:, sweep.CLEAR, sweep.CLEAR + 1 :].sum(axis=1))
            recovered.append(-moved[:, sweep.CLEAR + 1 :, sweep.CLEAR].sum(axis=1))
        lost, recovered = np.mean(lost, axis=0), np.mean(recovered, axis=0)
        annotated = test[0][:, ZERO].astype(float).sum(axis=2)
        clear, contaminated = annotated[:, 0], annotated[:, 1:].sum(axis=1)
        both = (clear > 0) & (contaminated > 0)
        share = 100 * clear / np.maximum(clear + contaminated, 1)
        groups = {f"{low}-{high}": both & (share > low) & (share <= high)
                  for low, high in itertools.pairwise(CLEAR_EDGES)}
        for name, group in {**groups, "all": both}.items():
            rows[setting, model, name] = {
                "patches": int(group.sum()),
                "clear lost per contaminated recovered": lost[group].sum() / recovered[group].sum(),
                "price, median patch": np.median(clear[group] / contaminated[group]),
                "spends over the price (% of the patches)": 100 * np.mean(
                    lost[group] * contaminated[group] > recovered[group] * clear[group]
                ),
            }
    return pd.DataFrame(rows).T.rename_axis(["setting", "model", "clear sky (%)"])


def table_prices(
    cloudsen12: Sweeps, published: PublishedSweeps, external: External | None = None
) -> pd.DataFrame:
    """The price of the pooled pixels and those of the patches, beside the clear pixels that
    each model loses for a contaminated one."""
    rows = {}
    for setting, model, validation, test, _ in cases(cloudsen12, published, external):
        annotated = test[0][:, 0].sum(axis=(0, 2), dtype=np.int64)
        price = patch_price(test[0])
        price = price[~np.isnan(price)]
        rate = _exchange(test, chosen(validation))
        rows[setting, model] = {
            "price, all pixels": annotated[sweep.CLEAR] / annotated[sweep.CLEAR + 1 :].sum(),
            "price, median patch": np.median(price),
            "clear lost per contaminated recovered": rate,
            "patches priced below that (%)": 100 * (price < rate).mean(),
        }
    return pd.DataFrame(rows).T.rename_axis(["setting", "model"])


def _ways(counts: np.ndarray, weights: np.ndarray, units: Sequence[str]) -> dict[str, np.ndarray]:
    """The BOA of one seed added up in four ways, for every draw, from [patch, 4]."""
    boa = _patch_boa(counts)
    defined = ~np.isnan(boa)
    codes, names = pd.factorize(np.asarray(units))
    by_unit = np.stack([np.bincount(codes, c, minlength=len(names)) for c in counts.T], axis=1)
    of_unit = _patch_boa(by_unit)
    whole = ~np.isnan(of_unit)
    first = np.unique(codes, return_index=True)[1][whole]
    pooled = weights @ counts.astype(np.float64)
    return {
        "median of the patches": medians(boa, weights),
        "mean of the patches": weights[:, defined] @ boa[defined] / weights[:, defined].sum(axis=1),
        "mean of the regions": weights[:, first] @ of_unit[whole] / weights[:, first].sum(axis=1),
        "all pixels": _patch_boa(pooled),
    }


def table_ways(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    external: External | None = None,
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """The change of the two scores with the patches added up in four ways, for the bias of
    best shadow score and for the one with a limit."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        weights = _roi_weights(units, draws, seed)
        biases = positions(validation)
        for score, read in READ.items():
            still = [_ways(c, weights, units) for c in read(test, [ZERO] * len(test))]
            for name in (BEST_SHADOW, limit_name(MAIN_LIMIT)):
                moved = [_ways(c, weights, units) for c in read(test, biases[name])]
                for way in still[0]:
                    drawn = _over_seeds(
                        [m[way] - s[way] for m, s in zip(moved, still, strict=True)], seed
                    )
                    rows[name, setting, model, score, way] = _interval(drawn)
    return pd.DataFrame(rows).T.rename_axis(["constant", "setting", "model", "score", "way"])


# ---- the scores at each constant -----------------------------------------------------

AS_TRAINED = "none"


def table_operating_points(
    cloudsen12: Sweeps, published: PublishedSweeps, external: External | None = None
) -> pd.DataFrame:
    """What every model scores with no bias and with the two of the article, mean of the
    seeds: the two medians, precision, recall and F1 of shadow over all pixels, the clear
    pixels that the mask removes, the contamination that it leaves in and the area called
    shadow over the annotated one."""
    rows = {}
    for setting, model, validation, test, _ in cases(cloudsen12, published, external):
        found = positions(validation)
        chosen = {AS_TRAINED: [ZERO] * len(test)}
        chosen |= {name: found[name] for name in (limit_name(MAIN_LIMIT), BEST_SHADOW)}
        for name, at in chosen.items():
            by_seed = []
            for counts, position in zip(test, at, strict=True):
                patches = counts[:, position].astype(float)
                pooled = patches.sum(axis=0)
                precision, recall = efficacies(pooled)[:2]
                removed = pooled[sweep.CLEAR, sweep.CLEAR + 1 :].sum() / pooled[sweep.CLEAR].sum()
                contaminated = pooled[sweep.CLEAR + 1 :]
                scores = [_patch_scores(patches, classes) for classes in (
                    [sweep.SHADOW], [sweep.CLOUD, sweep.SHADOW]
                )]
                by_seed.append({
                    "bias": sweep.BIASES[position],
                    "shadow score": np.median(scores[0]), "mask score": np.median(scores[1]),
                    "precision": precision, "recall": recall,
                    "F1": 2 * precision * recall / (precision + recall),
                    "clear removed (%)": 100 * removed,
                    "contamination left (%)":
                        100 * contaminated[:, sweep.CLEAR].sum() / contaminated.sum(),
                    "area, predicted over annotated":
                        pooled[:, sweep.SHADOW].sum() / pooled[sweep.SHADOW].sum(),
                    "patches with a shadow score": len(scores[0]),
                    "patches with a mask score": len(scores[1]),
                })
            rows[name, setting, model] = pd.DataFrame(by_seed).mean()
    return pd.DataFrame(rows).T.rename_axis(["constant", "setting", "model"])


def _patch_scores(patches: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    """Balanced accuracy, in %, of the classes taken as one against the rest, in the patches
    that hold both."""
    rest = [c for c in range(sweep.CLASSES) if c not in classes]
    halves = []
    for side in (list(classes), rest):
        annotated = patches[:, side].sum(axis=(1, 2))
        hit = patches[:, side][:, :, side].sum(axis=(1, 2))
        halves.append(np.divide(hit, annotated, out=np.full(len(hit), np.nan), where=annotated > 0))
    both = 50 * (halves[0] + halves[1])
    return both[~np.isnan(both)]


# ---- another metric for rare classes ---------------------------------------------------

EFFICACY = (
    "precision", "recall", "efficacy", "efficacy of the mask", "balanced accuracy",
    "balanced accuracy of the mask",
)
BEST_EFFICACY = "best efficacy"


def efficacies(counts: np.ndarray) -> np.ndarray:
    """[..., EFFICACY], in points, from pooled counts [..., annotated, predicted].

    The image classification efficacy of Tang et al. (2024, Table I) takes from the precision
    and the recall of a class its share s of the pixels, (x - s) / (1 - s), and averages the
    two. For the mask, clear against cloud and shadow, it does so with the overall accuracy
    and the sum of the squared shares. The two balanced accuracies are of the same pixels."""
    counts = counts.astype(float)
    total = counts.sum(axis=(-2, -1))
    hit = counts[..., sweep.SHADOW, sweep.SHADOW]
    share = counts[..., sweep.SHADOW, :].sum(axis=-1) / total
    called = counts[..., :, sweep.SHADOW].sum(axis=-1)
    precision = np.divide(hit, called, out=np.full(hit.shape, np.nan), where=called > 0)
    recall = hit / counts[..., sweep.SHADOW, :].sum(axis=-1)
    clear = counts[..., sweep.CLEAR, :].sum(axis=-1) / total
    removed = counts[..., sweep.CLEAR, sweep.CLEAR + 1 :].sum(axis=-1) / total
    left = counts[..., sweep.CLEAR + 1 :, sweep.CLEAR].sum(axis=-1) / total
    by_chance = clear**2 + (1 - clear) ** 2
    false = (called - hit) / total / (1 - share)
    return 100 * np.stack([
        precision, recall, ((precision + recall) / 2 - share) / (1 - share),
        (1 - removed - left - by_chance) / (1 - by_chance), (recall + 1 - false) / 2,
        1 - (removed / clear + left / (1 - clear)) / 2,
    ], axis=-1)


def _drawn_efficacies(
    test: Sequence[np.ndarray], at: Sequence[int], weights: np.ndarray, seed: int
) -> np.ndarray:
    """[EFFICACY, draw], each seed at its own bias."""
    by_seed = [
        efficacies(
            (weights @ counts[:, position].reshape(len(counts), -1).astype(np.float64))
            .reshape(len(weights), sweep.CLASSES, sweep.CLASSES)
        ) for counts, position in zip(test, at, strict=True)
    ]
    return np.stack(
        [_over_seeds([b[:, i] for b in by_seed], seed) for i in range(len(EFFICACY))]
    )


def table_efficacy(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    external: External | None = None,
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """The change of the efficacy of shadow and of the mask, all pixels together, with the
    two biases of the shadow score and with the one of best efficacy on the validation. Read
    after the other tables, with no prediction."""
    draws = draws or significance.INTERVAL_DRAWS
    order = np.argsort(np.abs(sweep.BIASES), kind="stable")
    rows = {}
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        found = positions(validation)
        own = [
            int(order[np.nanargmax(efficacies(v.sum(axis=0, dtype=np.int64))[order, 2])])
            for v in validation
        ]
        weights = _roi_weights(units, draws, seed).astype(np.float64)
        still = _drawn_efficacies(test, [ZERO] * len(test), weights, seed)
        for name, at in {
            limit_name(MAIN_LIMIT): found[limit_name(MAIN_LIMIT)],
            BEST_SHADOW: found[BEST_SHADOW], BEST_EFFICACY: own,
        }.items():
            moved = _drawn_efficacies(test, at, weights, seed)
            for i, score in enumerate(EFFICACY):
                rows[name, setting, model, score] = {
                    "bias": float(np.mean(sweep.BIASES[at])), "without": still[i, 0],
                    "with": moved[i, 0], **_interval(moved[i] - still[i]),
                }
    return pd.DataFrame(rows).T.rename_axis(["constant", "setting", "model", "score"])


# ---- a loss that makes the same exchange -----------------------------------------------


def _loss_rows(
    tversky: Mapping[str, Sequence[np.ndarray]],
    entropy: Mapping[str, Sequence[np.ndarray]],
    units: Sequence[str],
    draws: int,
) -> dict[tuple[str, str], dict[str, float]]:
    rows = {}
    for model in entropy:
        for score, read in READ.items():
            a, b = (read(c[model], [ZERO] * len(c[model])) for c in (tversky, entropy))
            found = sweep.contrast([(1, a), (-1, b)], units, draws=draws).loc["median BOA"]
            rows[LABELS[model], score] = {
                "cross entropy": float(np.nanmedian(_patch_boa(b), axis=1).mean()),
                "Focal Tversky": float(np.nanmedian(_patch_boa(a), axis=1).mean()),
                **found, "p": sweep.swap_test(a, b, units)["median BOA"],
            }
    return rows


def table_loss(
    cloudsen12: Sweeps,
    longer: Mapping[str, sweep.Sweep] | None = None,
    draws: int | None = None,
) -> pd.DataFrame:
    """Focal Tversky minus cross entropy in the two scores, no bias, on the test. longer
    holds the sweeps of 60 epochs by loss suffix, one seed each: their interval has the ROIs
    only and their p-values are adjusted apart."""
    draws = draws or significance.INTERVAL_DRAWS
    units = operating_point._rois(cloudsen12)

    def of(suffix: str) -> dict[str, list[np.ndarray]]:
        return {
            m: [cloudsen12[suffix, s, "test"].of(m) for s in kappaset.seeds()] for m in TRAINED
        }

    tables = {"30 epochs, 5 seeds": _loss_rows(of(FT_SUFFIX), of(""), units, draws)}
    if longer is not None:
        shared = [m for m in TRAINED if m in longer[""].models]
        tversky, entropy = ({m: [longer[s].of(m)] for m in shared} for s in (FT_SUFFIX, ""))
        tables["60 epochs, seed 0"] = _loss_rows(tversky, entropy, longer[""].rois, draws)
    table = pd.concat(
        {name: pd.DataFrame(rows).T for name, rows in tables.items()},
        names=["training", "model", "score"],
    )
    return _supported(table, ["training"])


def _at_level(level: np.ndarray, along: np.ndarray, value: np.ndarray) -> np.ndarray:
    """value where along first reaches level, [draw] and [draw, bias], between its two
    nearest biases; nan where it never does."""
    out = np.full(len(level), np.nan)
    for draw, (wanted, curve, read) in enumerate(zip(level, along, value, strict=True)):
        reached = np.flatnonzero(curve >= wanted)
        if len(reached) and curve[0] <= wanted:
            after = reached[0]
            before = max(after - 1, 0)
            step = curve[after] - curve[before]
            share = (wanted - curve[before]) / step if step > 0 else 0.0
            out[draw] = read[before] + share * (read[after] - read[before])
    return out


def table_same_shadow(
    cloudsen12: Sweeps,
    longer: Mapping[str, sweep.Sweep] | None = None,
    draws: int = CHOICE_DRAWS,
    seed: int = 0,
) -> pd.DataFrame:
    """The mask score of Focal Tversky minus that of cross entropy with the bias that gives
    it the same shadow score, both read on the test, since the question is which of the two
    loses less and not which bias to use. The match is made again in every draw. "bias" is
    the one that matches."""
    along = np.flatnonzero(sweep.BIASES >= 0)
    rows = {}

    def read(training: str, tversky, entropy, units: Sequence[str]) -> None:
        weights = _roi_weights(units, draws, seed)
        for model in entropy:
            curve = {name: [] for name in READ}
            loss = {name: [] for name in READ}
            for ce, ft in zip(entropy[model], tversky[model], strict=True):
                ours, theirs = patch_scores(ce), patch_scores(ft)
                for name in READ:
                    curve[name].append(
                        np.stack([medians(ours[name][:, b], weights) for b in along], axis=1)
                    )
                    loss[name].append(medians(theirs[name][:, ZERO], weights))
            path = {
                name: np.stack([
                    _over_seeds([c[:, b] for c in curves], seed) for b in range(len(along))
                ], axis=1) for name, curves in curve.items()
            }
            level = {name: _over_seeds(found, seed + 1) for name, found in loss.items()}
            matched = _at_level(level["shadow"], path["shadow"], path["mask"])
            bias = np.broadcast_to(sweep.BIASES[along], path["shadow"].shape)
            change = level["mask"] - matched
            low, high = np.nanpercentile(change[1:], [2.5, 97.5])
            rows[training, LABELS[model]] = {
                "shadow score": level["shadow"][0], "mask, Focal Tversky": level["mask"][0],
                "mask, cross entropy and bias": matched[0],
                "bias": _at_level(level["shadow"], path["shadow"], bias)[0],
                "diff": change[0], "ci95 low": low, "ci95 high": high,
                "draws with no match (%)": 100 * np.isnan(change[1:]).mean(),
            }

    def of(suffix: str) -> dict[str, list[np.ndarray]]:
        return {
            m: [cloudsen12[suffix, s, "test"].of(m) for s in kappaset.seeds()] for m in TRAINED
        }

    read("30 epochs, 5 seeds", of(FT_SUFFIX), of(""), operating_point._rois(cloudsen12))
    if longer is not None:
        shared = [m for m in TRAINED if m in longer[""].models]
        tversky, entropy = ({m: [longer[s].of(m)] for m in shared} for s in (FT_SUFFIX, ""))
        read("60 epochs, seed 0", tversky, entropy, longer[""].rois)
    return pd.DataFrame(rows).T.rename_axis(["training", "model"])


# ---- the whole way ---------------------------------------------------------------------


def table_path(
    cloudsen12: Sweeps, published: PublishedSweeps, external: External | None = None
) -> pd.DataFrame:
    """The change of the two median BOA at every bias from 0, mean of the seeds."""
    rows = {}
    along = np.flatnonzero(sweep.BIASES >= 0)
    for setting, model, _, test, _ in cases(cloudsen12, published, external):
        found = [
            {name: np.nanmedian(boa[:, along], axis=0) for name, boa in patch_scores(c).items()}
            for c in test
        ]
        change = {n: np.mean([f[n] - f[n][0] for f in found], axis=0) for n in READ}
        for i, bias in enumerate(sweep.BIASES[along]):
            rows[setting, model, bias] = {n: change[n][i] for n in READ}
    return pd.DataFrame(rows).T.rename_axis(["setting", "model", "bias"])


# ---- checks asked by the reviewers of the draft (E33) ---------------------------------------


def table_version_pairs(
    published: PublishedSweeps, draws: int | None = None, seed: int = 0
) -> pd.DataFrame:
    """The two scores of every pair of published versions as distributed, the later minus the
    earlier. "opposite" marks a pair whose scores move to different sides, both supported."""
    draws = draws or significance.INTERVAL_DRAWS
    versions = sorted({version for version, _ in published})
    first = published[versions[0], "test"]
    weights = _roi_weights(first.rois, draws, seed)
    rows = {}
    for earlier, later in itertools.combinations(versions, 2):
        for score, read in READ.items():
            a, b = (
                read([published[v, "test"].of(published_name(v))], [ZERO])
                for v in (later, earlier)
            )
            after, before = (medians(_patch_boa(c)[0], weights) for c in (a, b))
            rows[f"{later} - {earlier}", score] = {
                "earlier": before[0], "later": after[0], **_interval(after - before),
                "p": sweep.swap_test(a, b, first.rois)["median BOA"],
            }
    table = pd.DataFrame(rows).T.rename_axis(["pair", "score"])
    table["p holm"] = holm(table["p"])
    apart = (table["ci95 low"] > 0) | (table["ci95 high"] < 0)
    table["supported"] = apart & (table["p holm"] < significance.LEVEL)
    sides = (np.sign(table["diff"].astype(float)) * table["supported"]).unstack("score")
    table["opposite"] = (sides.prod(axis=1) < 0).reindex(table.index, level="pair").to_numpy()
    return table


def table_long_training(
    budgets: Mapping[str, sweep.Sweep],
    biases: Mapping[tuple[str, str], float],
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """The change that the bias of best shadow score makes in the two scores of networks with
    one seed. budgets holds the test sweep of each training length, and biases the constant of
    each (network, length), chosen on the validation split of the same networks."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for (network, budget), bias in biases.items():
        found = budgets[budget]
        weights = _roi_weights(found.rois, draws, seed)
        at = int(np.abs(sweep.BIASES - bias).argmin())
        for score, read in READ.items():
            a, b = (read([found.of(network)], [p]) for p in (at, ZERO))
            after, before = (medians(_patch_boa(c)[0], weights) for c in (a, b))
            rows[LABELS[network], budget, score] = {
                "bias": float(sweep.BIASES[at]), "without": before[0], "with": after[0],
                **_interval(after - before),
            }
    return pd.DataFrame(rows).T.rename_axis(["model", "training", "score"])


def table_price_predicts(
    cloudsen12: Sweeps, published: PublishedSweeps, external: External | None = None
) -> pd.DataFrame:
    """How well the price of a patch alone says what the bias of best shadow score does to
    the BOA of its mask: the share of the patches that change whose sign is the one expected
    if the model spent the same in every patch, what it spends over the whole test, beside the
    share that always answering the most common sign gets right, and the rank correlation
    between the price and the change. Mean of the seeds."""
    rows = {}
    for setting, model, validation, test, _ in cases(cloudsen12, published, external):
        at = chosen(validation)
        price, rate = patch_price(test[0]), _exchange(test, at)
        moved, still = (_patch_boa(invalid_at(test, p)) for p in (at, [ZERO] * len(test)))
        found = []
        for change in moved - still:
            inside = np.isfinite(price) & (np.abs(change) > 1e-9)
            rises = change[inside] > 0
            found.append({
                "patches that change": int(inside.sum()),
                "sign told by the price (%)": 100 * np.mean(rises == (price[inside] > rate)),
                "most common sign (%)": 100 * max(rises.mean(), 1 - rises.mean()),
                "rank correlation": spearmanr(price[inside], change[inside]).statistic,
            })
        rows[setting, model] = {
            "clear lost per contaminated recovered": rate, **pd.DataFrame(found).mean(),
        }
    return pd.DataFrame(rows).T.rename_axis(["setting", "model"])
