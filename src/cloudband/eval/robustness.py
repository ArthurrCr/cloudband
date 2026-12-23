"""How far a comparison depends on the seeds and on the metric.

Three questions, all answered from the saved per-patch counts:

- seed_flips: with one seed per model, how often does the winner differ from the one the
  mean over all the seeds gives? Every pair (one seed of A, one seed of B) is enumerated.
- metric_agreement: do two metrics rank the models alike (Kendall's tau)?
- paired_contrast: a difference between models, or a difference of differences, per ROI,
  with an interval that resamples ROIs only and one that also resamples the seeds. The
  paired comparisons of eval/phase2 average the seeds first, so their interval describes
  other places and the same trained models; the second one here also covers retraining.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, wilcoxon

from cloudband.eval.phase2 import (
    class_metrics_per_seed,
    median_table,
    seed_table,
    unit_boa,
)

METRICS = ("median BOA", "pooled BOA", "F1", "IoU", "F1 per patch", "% missed")
LOWER_IS_BETTER = ("% missed",)


def metrics_per_seed(counts_by_seed: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """Every metric (%) of each model, experiment and seed."""

    def by_seed(table: pd.DataFrame) -> pd.Series:
        seeds = table[[c for c in table.columns if c.startswith("seed ")]]
        seeds = seeds.rename(columns=lambda c: int(c.removeprefix("seed ")))
        stacked = seeds.stack()
        stacked.index.names = ["model", "experiment", "seed"]
        return stacked * 100

    classes = class_metrics_per_seed(counts_by_seed)
    return classes.assign(
        **{
            "median BOA": by_seed(median_table(counts_by_seed)),
            "pooled BOA": by_seed(seed_table(counts_by_seed)),
        }
    )


def seed_flips(
    per_seed: pd.DataFrame, pairs: Sequence[tuple[str, str]], metric: str
) -> pd.DataFrame:
    """A minus B of each pair, over every choice of one seed per model.

    "% flipped" is the share of the choices whose sign is not that of the difference
    between the means; a tie counts as flipped. The two models must be trained apart:
    an ensemble against its own member shares seeds, and the pairs are then not
    exchangeable.
    """
    rows = []
    for experiment in per_seed.index.unique("experiment"):
        values = per_seed[metric].xs(experiment, level="experiment")
        for a, b in pairs:
            differences = np.subtract.outer(values.loc[a].to_numpy(), values.loc[b].to_numpy())
            mean = differences.mean()
            rows.append({
                "experiment": experiment,
                "pair": f"{a} - {b}",
                "mean diff": mean,
                "min": differences.min(),
                "max": differences.max(),
                "% flipped": 100 * float((np.sign(differences) != np.sign(mean)).mean()),
            })
    return pd.DataFrame(rows).set_index(["experiment", "pair"])


def metric_agreement(
    per_seed: pd.DataFrame,
    models: Sequence[str],
    experiment: str,
    metrics: Sequence[str] = METRICS,
) -> pd.DataFrame:
    """Kendall's tau between the rankings of the models by each pair of metrics.

    The rankings are of the means over the seeds, oriented so that higher is better:
    1 is the same order, -1 the opposite one, 0 no relation. With eight models tau is
    coarse: it describes these models and is no test.
    """
    means = per_seed.groupby(level=["model", "experiment"]).mean()
    table = means.xs(experiment, level="experiment").loc[list(models), list(metrics)].copy()
    for name in set(LOWER_IS_BETTER) & set(metrics):
        table[name] = -table[name]
    return table.corr(method=lambda x, y: kendalltau(x, y).statistic)


def paired_contrast(
    counts_by_seed: Mapping[int, pd.DataFrame],
    terms: Mapping[str, int],
    experiment: str,
    draws: int = 10_000,
    seed: int = 0,
) -> pd.Series:
    """A signed sum of models' BOA per ROI, in points.

    {"ocm": 1, "swin": -1} is OCM minus Swin. {"ocm ft": 1, "swin ft": -1, "ocm": -1,
    "swin": 1} is how much the loss changes that difference: the interaction, tested
    itself instead of read from two separate comparisons.
    """
    per_model = {}
    for model in terms:
        seeds = [unit_boa(f, "roi").loc[model][experiment] for f in counts_by_seed.values()]
        per_model[model] = pd.concat(seeds, axis=1).to_numpy().T * 100
    defined = ~np.any([np.isnan(v).any(axis=0) for v in per_model.values()], axis=0)
    per_model = {model: v[:, defined] for model, v in per_model.items()}
    rois = int(defined.sum())

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(rois, np.full(rois, 1 / rois), size=draws) / rois
    difference = sum(sign * per_model[model].mean(axis=0) for model, sign in terms.items())
    with_seeds = np.zeros(draws)
    for model, sign in terms.items():
        values = per_model[model]
        count = len(values)
        picks = rng.multinomial(count, np.full(count, 1 / count), size=draws) / count
        with_seeds += sign * ((weights @ values.T) * picks).sum(axis=1)
    roi_low, roi_high = np.percentile(weights @ difference, [2.5, 97.5])
    low, high = np.percentile(with_seeds, [2.5, 97.5])
    return pd.Series({
        "n": rois,
        "mean diff": difference.mean(),
        "median diff": np.median(difference),
        "% of ROIs above 0": 100 * float((difference > 0).mean()),
        "ROI ci95 low": roi_low,
        "ROI ci95 high": roi_high,
        "ROI+seed ci95 low": low,
        "ROI+seed ci95 high": high,
        "p": 1.0 if (difference == 0).all() else float(wilcoxon(difference).pvalue),
    })
