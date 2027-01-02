"""What a bias on the shadow score does beyond the shadow column of the benchmark.

A user who removes contaminated pixels applies cloud and shadow as one mask, the
valid/invalid experiment of CloudSEN12 (Aybar et al., 2022, Table 6). The bias that the
shadow column rewards is read here on that mask, and on the clear pixels it costs. The
other tables answer what the size of the shadow gain means:

- how much of it a bias chosen by F1 already gives;
- what a gain in precision is worth in balanced accuracy at a fixed recall, over a range
  of recalls and not at one only;
- how small a bias puts any model above the best one as trained.

Everything comes from the counts saved by the shadow sweeps; no model is run. The bias is
chosen on the CloudSEN12+ validation split by the median BOA in shadow, as in
significance.table_gain, whose intervals, tests and verdicts are used here too.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from cloudband.eval import operating_point as sweep
from cloudband.pipelines import kappaset, operating_point, significance
from cloudband.pipelines.boa_price import PublishedSweeps
from cloudband.pipelines.kappaset import External
from cloudband.pipelines.l1c13_eval import LABELS, TRAINED
from cloudband.pipelines.operating_point import SPLITS, Sweeps
from cloudband.pipelines.phase2_eval import (
    PUBLISHED_VERSIONS,
    library_label,
    published_name,
)
from cloudband.pipelines.significance import KAPPASET, PUBLISHED, SHADOW

RECALLS = (70.0, 75.0, 80.0, 85.0, 90.0)
RECALL_DRAWS = 1000

# setting, model, validation counts, test counts, unit of the test patches
Case = tuple[str, str, list[np.ndarray], list[np.ndarray], Sequence[str]]


def cases(
    cloudsen12: Sweeps, published: PublishedSweeps, external: External | None = None
) -> Iterator[Case]:
    """The cross-entropy networks, the published versions and, with external, the same
    networks on KappaSet with the validation of CloudSEN12+. A list of cases already made, in
    the place of the first argument, is given back as it is, so the tables read other models."""
    if isinstance(cloudsen12, list):
        yield from cloudsen12
        return
    rois = operating_point._rois(cloudsen12)
    own = {
        (model, split): [cloudsen12["", seed, split].of(model) for seed in kappaset.seeds()]
        for model in TRAINED for split in SPLITS
    }
    for model in TRAINED:
        yield SHADOW, LABELS[model], *(own[model, split] for split in SPLITS), rois
    for version in PUBLISHED_VERSIONS:
        counts = ([published[version, split].of(published_name(version))] for split in SPLITS)
        yield PUBLISHED, library_label(version), *counts, rois
    if external is not None:
        for model in TRAINED:
            test = [external.of(model, "", seed) for seed in kappaset.seeds()]
            yield KAPPASET, LABELS[model], own[model, "validation"], test, external.products


def chosen(validation: Sequence[np.ndarray], metric: str = "median BOA") -> list[int]:
    """Position of the bias of highest metric in shadow, for each seed."""
    return [
        int(np.flatnonzero(
            sweep.BIASES == sweep.best_bias(sweep.curve(v, sweep.BIASES), metric)
        )[0])
        for v in validation
    ]


def _zeros(test: Sequence[np.ndarray]) -> list[int]:
    return [significance._zero(sweep.BIASES)] * len(test)


def invalid_at(confusions: Sequence[np.ndarray], positions: Sequence[int]) -> np.ndarray:
    """[seed, patch, (tp, tn, fp, fn)] of cloud and shadow as one class."""
    return sweep.shadow_at(confusions, positions, "clear")[..., [1, 0, 3, 2]]


def clear_called_shadow(
    confusions: Sequence[np.ndarray], positions: Sequence[int]
) -> np.ndarray:
    """[seed, patch, 4] whose recall is the share of clear pixels called shadow."""
    rows = []
    for confusion, position in zip(confusions, positions, strict=True):
        clear = confusion[:, position, sweep.CLEAR].astype(float)
        hit = clear[:, sweep.SHADOW]
        rows.append(np.stack([hit, 0 * hit, 0 * hit, clear.sum(axis=1) - hit], axis=-1))
    return np.stack(rows)


def _change(moved: np.ndarray, still: np.ndarray, units: Sequence[str]) -> pd.DataFrame:
    return sweep.contrast(
        [(1, moved), (-1, still)], units, draws=significance.INTERVAL_DRAWS, share_seeds=True
    )


def table_final_mask(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    external: External,
    absent: str = sweep.LEFT_OUT,
) -> pd.DataFrame:
    """What the bias chosen for shadow changes on the mask of cloud and shadow together, in
    points. absent says how the patches without clear or without contaminated pixels count
    when the mask is read; the bias stays the one of the benchmark's own rule."""
    tables = {}
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        moved, still = (invalid_at(test, p) for p in (chosen(validation), _zeros(test)))
        tables[setting, model] = significance._row(
            moved, still, units, same_networks=True, absent=absent
        )
    return significance._verdicts(pd.concat(tables, names=["setting", "model"]))


def table_clear_cost(
    cloudsen12: Sweeps, published: PublishedSweeps, external: External
) -> pd.DataFrame:
    """Clear pixels lost and contaminated ones kept, in % of each, before and after the
    bias, with the interval of the change; and false shadow pixels per one recovered."""
    rows = {}
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        positions = chosen(validation), _zeros(test)
        kept = [sweep.shadow_at(test, p, "clear") for p in positions]
        quantities = {
            "clear pixels called shadow": ([clear_called_shadow(test, p) for p in positions], 1),
            "clear pixels removed": (kept, -1),
            "cloud and shadow left in": ([invalid_at(test, p) for p in positions], -1),
        }
        for name, ((moved, still), sign) in quantities.items():
            change = _change(moved, still, units).loc["recall"]
            before = sweep.contrast([(1, still)], units, draws=2).loc["recall", "diff"]
            before = before if sign == 1 else 100 - before
            low, high = sorted(sign * change[["ci95 low", "ci95 high"]])
            rows[setting, model, name] = {
                "before": before, "after": before + sign * change["diff"],
                "change": sign * change["diff"], "ci95 low": low, "ci95 high": high,
            }
        moved, still = (sweep.shadow_at(test, p).sum(axis=1) for p in positions)
        gained = moved - still
        rows[setting, model, "false shadow per pixel recovered"] = {
            "after": float((gained[:, 2] / gained[:, 0]).mean())
        }
    return pd.DataFrame(rows).T.rename_axis(["setting", "model", "quantity"])


def table_curves(
    cloudsen12: Sweeps, published: PublishedSweeps, mask: bool = False
) -> pd.DataFrame:
    """Every metric on the test along the bias added to the shadow score, mean of the seeds:
    of the shadow, or with mask of cloud and shadow together."""
    def curve(counts: np.ndarray) -> pd.DataFrame:
        if not mask:
            return sweep.curve(counts, sweep.BIASES)
        # the same mask with contaminated pixels as the class: rows and columns merged
        merged = np.zeros((*counts.shape[:2], 3, 3), dtype=np.int64)
        merged[..., 0, 0] = counts[..., 0, 0]
        merged[..., 0, 2] = counts[..., 0, 1:].sum(axis=-1)
        merged[..., 2, 0] = counts[..., 1:, 0].sum(axis=-1)
        merged[..., 2, 2] = counts[..., 1:, 1:].sum(axis=(-2, -1))
        return sweep.curve(merged, sweep.BIASES)

    return pd.concat({
        model: sum(curve(c) for c in test) / len(test)
        for _, model, _, test, _ in cases(cloudsen12, published)
    }, names=["model"])


def table_split_gain(cloudsen12: Sweeps, published: PublishedSweeps) -> pd.DataFrame:
    """The gain in shadow at the bias of best F1 on the validation, beside the one at the
    bias of best median BOA: the first is what recalibrating gives without spending F1."""
    rows = {}
    for _, model, validation, test, units in cases(cloudsen12, published):
        still = sweep.shadow_at(test, _zeros(test))
        for name, metric in (("best F1", "F1"), ("best median BOA", "median BOA")):
            positions = chosen(validation, metric)
            moved = sweep.shadow_at(test, positions)
            predicted, annotated = (
                moved[..., columns].sum(axis=(1, 2)) for columns in ([0, 2], [0, 3])
            )
            table = _change(moved, still, units)
            for metric_read in ("median BOA", "F1", "precision", "recall"):
                rows[model, name, metric_read] = {
                    **table.loc[metric_read],
                    "bias": float(np.mean(sweep.BIASES[positions])),
                    "shadow area, predicted / true": float((predicted / annotated).mean()),
                }
    return pd.DataFrame(rows).T.rename_axis(["model", "bias chosen by", "metric"])


def _by_unit(units: Sequence[str]) -> tuple[np.ndarray, int]:
    codes, names = pd.factorize(np.asarray(units))
    return codes, len(names)


def _along_recall(
    counts: np.ndarray, codes: np.ndarray, weights: np.ndarray, recalls: Sequence[float]
) -> dict[str, np.ndarray]:
    """[draw, recall] of each metric of one model, read between the biases around each
    recall, with every unit repeated weights[draw, unit] times."""
    binary = sweep.binary_counts(counts, "shadow")
    summed = {
        name: weights @ np.stack([
            np.bincount(codes, value[:, b], minlength=weights.shape[1])
            for b in range(value.shape[1])
        ], axis=1)
        for name, value in binary.items()
    }
    of_class = summed["tp"] / (summed["tp"] + summed["fn"])
    of_rest = summed["tn"] / (summed["tn"] + summed["fp"])
    boa = sweep._boa(binary)
    curves = {
        "precision": 100 * summed["tp"] / (summed["tp"] + summed["fp"]),
        "BOA of all pixels": 50 * (of_class + of_rest),
        "median BOA": np.stack([
            sweep.weighted_medians(boa[:, b], weights[:, codes]) for b in range(boa.shape[1])
        ], axis=1),
    }
    return {
        name: np.stack([
            np.interp(recalls, 100 * r, v) for r, v in zip(of_class, values, strict=True)
        ])
        for name, values in curves.items()
    }


def table_exact_recall(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    recalls: Sequence[float] = RECALLS,
    draws: int = RECALL_DRAWS,
    seed: int = 0,
) -> pd.DataFrame:
    """Two models at exactly the same recall on the test, for several recalls.

    significance.table_equal_recall places the recall on the validation and leaves up to
    about one point of it on the test. Here each resample is read at the recall itself, so
    no recall is left over. That uses the labels of the test, to compare models only.
    """
    sources = {
        library_label(v): [published[v, "test"].of(published_name(v))] for v in PUBLISHED_VERSIONS
    } | {LABELS[m]: [cloudsen12["", s, "test"].of(m) for s in kappaset.seeds()]
         for m in ("ocm", "swin")}
    codes, count = _by_unit(operating_point._rois(cloudsen12))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, count, (draws, count))
    # the first row is the data as they are
    weights = np.stack(
        [np.ones(count), *(np.bincount(p, minlength=count) for p in picks)]
    ).astype(float)
    read = {}
    for name, counts in sources.items():
        found = [_along_recall(c, codes, weights, recalls) for c in counts]
        drawn = rng.integers(0, len(counts), (draws + 1, len(counts)))
        drawn[0] = np.arange(len(counts))
        read[name] = {
            metric: np.take_along_axis(
                np.stack([f[metric] for f in found]), drawn.T[..., None], axis=0
            ).mean(axis=0)
            for metric in found[0]
        }
    versions = [library_label(v) for v in PUBLISHED_VERSIONS]
    pairs = [*zip(versions[1:], versions[:-1], strict=True), (versions[-1], versions[0]),
             (LABELS["ocm"], LABELS["swin"])]
    rows = {}
    for a, b in pairs:
        for metric in read[a]:
            difference = read[a][metric] - read[b][metric]
            low, high = np.percentile(difference[1:], [2.5, 97.5], axis=0)
            for i, recall in enumerate(recalls):
                rows[f"{a} - {b}", recall, metric] = {
                    "diff": difference[0, i], "ci95 low": low[i], "ci95 high": high[i],
                }
    return pd.DataFrame(rows).T.rename_axis(["comparison", "recall", "metric"])


def table_bias_to_lead(cloudsen12: Sweeps, published: PublishedSweeps) -> pd.DataFrame:
    """Median BOA in shadow as trained, mean of the seeds, and the smallest bias that puts
    each model above the best one, which stays as trained. Read on the test."""
    curves = {
        model: sum(sweep.curve(c, sweep.BIASES)["median BOA"] for c in test) / len(test)
        for _, model, _, test, _ in cases(cloudsen12, published)
    }
    table = pd.DataFrame({"median BOA": {m: c.loc[0.0] for m, c in curves.items()}})
    best = table["median BOA"].max()
    above = {m: [b for b, v in c.items() if b >= 0 and v > best] for m, c in curves.items()}
    table["bias to lead"] = pd.Series({m: min(b, default=np.nan) for m, b in above.items()})
    return table.sort_values("median BOA", ascending=False).rename_axis("model")


def table_optimum(curves: pd.DataFrame, shares: Mapping[str, float]) -> pd.DataFrame:
    """The bias of highest BOA over all pixels beside log((1 - p) / p), with p the share of
    the class. curves has the columns of docs/results/bias-curves.csv."""
    rows = {}
    for (name, model), curve in curves.groupby(["class", "model"], sort=False):
        share = shares[name]
        recall, precision = curve["recall"] / 100, curve["precision"] / 100
        false = share * recall * (1 - precision) / (precision * (1 - share))
        rows[name, model] = {
            "expected": float(sweep.expected_bias(share)),
            "best": curve["bias"].loc[(recall - false).idxmax()],
        }
    return pd.DataFrame(rows).T.rename_axis(["class", "model"])


def boa_worth(precision: float, better: float, recall: float, share: float) -> float:
    """Points of BOA over all pixels that going from one precision to a better one is
    worth at a fixed recall, for a class with this share. All in %, but share."""
    def false(p: float) -> float:
        return share * recall * (100 - p) / (p * (1 - share))

    return (false(precision) - false(better)) / 2
