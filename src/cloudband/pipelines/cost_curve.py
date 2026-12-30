"""Which bias on the shadow score is worth it, for each price of a contaminated pixel.

The final mask makes two errors: it removes clear pixels and it leaves cloud or shadow in.
Let k be the clear pixels one accepts to lose to remove one more contaminated pixel. The
cost of a mask is then

    k * (contaminated pixels left in) + (clear pixels removed),

in clear pixels per 100 annotated ones. Every bias of the shadow sweep has both counts, so
its cost at any k needs no inference. This is the cost curve of Drummond and Holte (2006,
"Cost curves: an improved method for visualizing classifier performance", Machine Learning
65), drawn over biases and not over classifiers.

A balanced accuracy has a price of its own: over all pixels, choosing by the BOA of a class
with share p is choosing at k = (1 - p) / p (Smits, 2010, "A note on Youden's J and its cost
ratio", BMC Medical Research Methodology 10:89). With calibrated probabilities the bias of
lowest cost is log(k), which ties a bias to the price that would justify it.

As in final_mask, each bias is chosen on the CloudSEN12+ validation split and read on the
test, and on KappaSet.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from cloudband.eval import operating_point as sweep
from cloudband.eval.phase2 import holm
from cloudband.pipelines.boa_price import PublishedSweeps
from cloudband.pipelines.final_mask import _by_unit, cases, chosen
from cloudband.pipelines.kappaset import External
from cloudband.pipelines.operating_point import Sweeps
from cloudband.pipelines.significance import INTERVAL_DRAWS, LEVEL

PRICES = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0)
# Fine enough that two neighbours differ by less than a step of the biases (0.1).
FINE_PRICES = np.round(np.geomspace(0.25, 100, 121), 4)
CHUNK = 500  # draws at a time, to keep the memory low
AS_TRAINED, OF_THE_BOA, OF_THE_PRICE = "as trained", "best shadow BOA", "lowest cost"
PAIRS = ((OF_THE_BOA, AS_TRAINED), (OF_THE_PRICE, AS_TRAINED), (OF_THE_PRICE, OF_THE_BOA))


def mask_errors(counts: np.ndarray) -> np.ndarray:
    """[..., (clear removed, contaminated left in)] from [..., annotated, predicted]."""
    contaminated = [sweep.CLOUD, sweep.SHADOW]
    removed = counts[..., sweep.CLEAR, contaminated].sum(axis=-1, dtype=np.int64)
    left = counts[..., contaminated, sweep.CLEAR].sum(axis=-1, dtype=np.int64)
    return np.stack([removed, left], axis=-1)


def cost(errors: np.ndarray, price: float | np.ndarray) -> np.ndarray:
    """Cost in clear pixels, from the two errors in the last axis."""
    return errors[..., 0] + price * errors[..., 1]


def cheapest(errors: np.ndarray, prices: Sequence[float]) -> np.ndarray:
    """Position of the bias of lowest cost at each price, from [bias, 2]; among equals, the
    one closest to the arg max."""
    order = np.argsort(np.abs(sweep.BIASES), kind="stable")
    costs = cost(errors[order], np.asarray(prices, dtype=float)[:, None])
    return order[costs.argmin(axis=1)]


def implied_price(share: float) -> float:
    """The price at which choosing by the BOA of a class with this share is choosing by cost."""
    return (1 - share) / share


def _by_roi(counts: np.ndarray, codes: np.ndarray, units: int) -> tuple[np.ndarray, np.ndarray]:
    """The two errors summed by unit, [unit, bias, 2], and the annotated pixels of each."""
    errors = np.zeros((units, counts.shape[1], 2))
    np.add.at(errors, codes, mask_errors(counts))
    pixels = np.bincount(codes, counts[:, 0].sum(axis=(-2, -1), dtype=np.int64), minlength=units)
    return errors, pixels


class _Resampled:
    """One model on its test: the errors by unit of each seed, and the draws of units and of
    seeds shared by every price and by every pair of biases."""

    def __init__(self, test: Sequence[np.ndarray], units: Sequence[str], draws: int, seed: int):
        codes, count = _by_unit(units)
        found = [_by_roi(c, codes, count) for c in test]
        self.errors = np.stack([errors for errors, _ in found])
        self.pixels = found[0][1]
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, count, (draws, count))
        self.weights = np.stack([np.bincount(p, minlength=count) for p in picks]).astype(float)
        self.seeds = rng.integers(0, len(test), (draws, len(test)))
        self.signs = rng.choice((-1.0, 1.0), (draws, count))

    def at(self, positions: Sequence[int]) -> np.ndarray:
        """[seed, unit, 2] with each seed at its own bias."""
        return np.stack([e[:, p] for e, p in zip(self.errors, positions, strict=True)])

    def drawn(self, by_unit: np.ndarray) -> np.ndarray:
        """[draw, ...] of a sum over units, mean of the seeds, from [seed, unit, ...]."""
        summed = np.einsum("br,kr...->bk...", self.weights, by_unit)
        index = self.seeds.reshape(*self.seeds.shape, *[1] * (summed.ndim - 2))
        return np.take_along_axis(summed, index, axis=1).mean(axis=1)

    def difference(self, a: np.ndarray, b: np.ndarray, price: float) -> dict[str, float]:
        """Cost of a minus cost of b per 100 pixels, both from at, with its interval and the
        p-value of swapping the two inside each unit."""
        by_unit = cost(a - b, price)
        per_draw = 100 * self.drawn(by_unit) / (self.weights @ self.pixels)
        low, high = np.percentile(per_draw, [2.5, 97.5])
        mean = by_unit.mean(axis=0)
        beyond = np.abs(self.signs @ mean) >= abs(mean.sum()) - 1e-9
        return {
            "diff": 100 * mean.sum() / self.pixels.sum(), "ci95 low": low, "ci95 high": high,
            "p": (1 + beyond.sum()) / (1 + len(beyond)),
        }


def _positions(validation: Sequence[np.ndarray], price: float) -> dict[str, list[int]]:
    zero = int(np.flatnonzero(sweep.BIASES == 0)[0])
    return {
        AS_TRAINED: [zero] * len(validation),
        OF_THE_BOA: chosen(validation),
        OF_THE_PRICE: [
            int(cheapest(mask_errors(v).sum(axis=0), [price])[0]) for v in validation
        ],
    }


def table_cost(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    external: External | None = None,
    prices: Sequence[float] = PRICES,
    draws: int = INTERVAL_DRAWS,
) -> pd.DataFrame:
    """Cost of three biases at each price and what changing one for another saves."""
    rows = {}
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        read = _Resampled(test, units, draws, seed=0)
        for price in prices:
            positions = _positions(validation, price)
            errors = {name: read.at(p) for name, p in positions.items()}
            levels = {
                f"cost, {name}": 100 * cost(e, price).sum(axis=1).mean() / read.pixels.sum()
                for name, e in errors.items()
            }
            for a, b in PAIRS:
                rows[setting, model, price, f"{a} - {b}"] = {
                    "bias": float(np.mean(sweep.BIASES[positions[a]])),
                    "log price": float(np.log(price)),
                    **levels,
                    **read.difference(errors[a], errors[b], price),
                }
    table = pd.DataFrame(rows).T.rename_axis(["setting", "model", "price", "comparison"])
    table["p holm"] = holm(table["p"])
    away = (table["ci95 low"] > 0) | (table["ci95 high"] < 0)
    table["supported"] = away & (table["p holm"] < LEVEL)
    return table


def _crossing(errors: np.ndarray, bias: float) -> np.ndarray:
    """The lowest price whose cheapest bias reaches this one, from [..., bias, 2]; nan when
    none of FINE_PRICES does."""
    if errors.ndim > 2 and len(errors) > CHUNK:
        parts = np.array_split(errors, -(-len(errors) // CHUNK))
        return np.concatenate([_crossing(part, bias) for part in parts])
    costs = errors[..., 0, None] + errors[..., 1, None] * FINE_PRICES
    reached = sweep.BIASES[costs.argmin(axis=-2)] >= bias - 1e-9
    return np.where(reached.any(axis=-1), FINE_PRICES[reached.argmax(axis=-1)], np.nan)


def table_prices(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    external: External | None = None,
    draws: int = INTERVAL_DRAWS,
) -> pd.DataFrame:
    """The prices that matter for the bias of best shadow BOA, read on the test:

    - "better than as trained": above it that bias costs less than none;
    - "the best one": the price that would lead to that bias, or more, by cost;
    - "implied by the shadow column" and "by the valid/invalid column": (1 - p) / p.
    """
    rows = {}
    for setting, model, validation, test, units in cases(cloudsen12, published, external):
        read = _Resampled(test, units, draws, seed=0)
        positions = _positions(validation, 1.0)
        change = read.at(positions[OF_THE_BOA]) - read.at(positions[AS_TRAINED])
        drawn = read.drawn(change)
        even = -change.sum(axis=1).mean(axis=0)
        ratios = -drawn[:, 0] / drawn[:, 1]
        bias = float(np.mean(sweep.BIASES[positions[OF_THE_BOA]]))
        rows[setting, model, "better than as trained"] = {
            "price": -even[0] / even[1], **_interval(ratios), "bias": bias,
        }
        # one curve of cost for the network, the mean of its seeds, as for the bias
        rows[setting, model, "the best one"] = {
            "price": float(_crossing(read.errors.sum(axis=1).mean(axis=0), bias)),
            **_interval(_crossing(read.drawn(read.errors), bias)), "bias": bias,
        }
        annotated = test[0][:, 0].sum(axis=(0, 2), dtype=np.int64)
        share = annotated / annotated.sum()
        for column, value in (
            ("implied by the shadow column", share[sweep.SHADOW]),
            ("implied by the valid/invalid column", 1 - share[sweep.CLEAR]),
        ):
            rows[setting, model, column] = {"price": implied_price(float(value))}
    return pd.DataFrame(rows).T.rename_axis(["setting", "model", "which"])


def _interval(values: np.ndarray) -> dict[str, float]:
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return {"ci95 low": low, "ci95 high": high}


def table_best_bias(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    external: External | None = None,
    prices: Sequence[float] = tuple(FINE_PRICES),
) -> pd.DataFrame:
    """Along the price, for the figure: the bias of lowest cost on the validation (mean of
    the seeds) and, on the test, the cost of each bias in % above the lowest one there."""
    rows = []
    for setting, model, validation, test, _ in cases(cloudsen12, published, external):
        on_validation = [mask_errors(v).sum(axis=0) for v in validation]
        on_test = np.stack([mask_errors(t).sum(axis=0) for t in test]).astype(float)
        by_price = np.stack([cheapest(e, prices) for e in on_validation])
        fixed = _positions(validation, 1.0)
        for i, price in enumerate(prices):
            costs = cost(on_test, price)
            lowest = costs.min(axis=1).mean()

            def above(positions, costs=costs, lowest=lowest):
                value = np.mean([c[p] for c, p in zip(costs, positions, strict=True)])
                return 100 * (value / lowest - 1)

            rows.append({
                "setting": setting, "model": model, "price": price,
                "bias of lowest cost": float(sweep.BIASES[by_price[:, i]].mean()),
                AS_TRAINED: above(fixed[AS_TRAINED]), OF_THE_BOA: above(fixed[OF_THE_BOA]),
                OF_THE_PRICE: above(by_price[:, i]),
            })
    return pd.DataFrame(rows).set_index(["setting", "model", "price"])


def table_added_shadow(
    cloudsen12: Sweeps, published: PublishedSweeps, external: External | None = None
) -> pd.DataFrame:
    """What the pixels that the bias of best shadow BOA turns into shadow were, in % of them,
    and the two exchange rates: false shadow per true one, which the shadow column reads, and
    clear pixels removed per contaminated one, which the mask reads.

    A pixel called cloud before was already out of the mask, so turning it into shadow
    changes the shadow column only."""
    clear, cloud, shadow = sweep.CLEAR, sweep.CLOUD, sweep.SHADOW
    zero = int(np.flatnonzero(sweep.BIASES == 0)[0])
    rows = {}
    for setting, model, validation, test, _ in cases(cloudsen12, published, external):
        found = []
        for confusion, position in zip(test, chosen(validation), strict=True):
            summed = confusion.sum(axis=0, dtype=np.int64)
            d = (summed[position] - summed[zero]).astype(float)
            new = d[:, shadow].sum()
            recovered = -d[[cloud, shadow], clear].sum()
            found.append({
                "clear, kept before": -100 * d[clear, clear] / new,
                "cloud or shadow, left in before": 100 * recovered / new,
                "already removed as cloud": -100 * d[:, cloud].sum() / new,
                "false shadow per true one": d[[clear, cloud], shadow].sum() / d[shadow, shadow],
                "clear removed per contaminated one": -d[clear, clear] / recovered,
            })
        rows[setting, model] = pd.DataFrame(found).mean()
    return pd.DataFrame(rows).T.rename_axis(["setting", "model"])
