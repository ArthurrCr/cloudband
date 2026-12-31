"""Choosing the limit of the mask on the images of the user, tried on KappaSet.

E28 in docs/experimentos.md, with the rule and the predictions written before any run.
trade_off takes the bias from the validation split of CloudSEN12+, and on KappaSet the mask
then loses more than the limit. Here the bias is chosen on one part of KappaSet and read on
another, over many random halves:

- the halves are made of grid squares of Sentinel-2, so that no place is on both sides;
- the bias that comes from CloudSEN12+ is read on the same halves;
- the choice is made again with fewer squares, to see how many labelled images it takes.

Everything comes from counts saved before; no model is run.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from cloudband.eval import operating_point as sweep
from cloudband.pipelines import kappaset
from cloudband.pipelines.kappaset import External
from cloudband.pipelines.l1c13_eval import LABELS, TRAINED
from cloudband.pipelines.label_edges import _interval, _over_seeds, _patch_boa
from cloudband.pipelines.operating_point import Sweeps
from cloudband.pipelines.trade_off import (
    MAIN_LIMIT,
    ZERO,
    limit_name,
    medians,
    patch_scores,
    positions,
)

SPLITS = 1000
SQUARES = (10, 25, 50, 100, 200)
LOSSES = (0.5, 1.0)  # points of median BOA of the mask
ALONG = np.flatnonzero(sweep.BIASES >= 0)  # position 0 is no bias
HERE, THERE = "chosen on KappaSet", "chosen on CloudSEN12+"
MEDIAN, MEAN, PIXELS = "median of the tiles", "mean of the tiles", "all pixels"


def squares(products: Sequence[str]) -> np.ndarray:
    """The grid square of every tile, from the name of its product."""
    return np.array([product.split("_")[0] for product in products])


def halves(units: Sequence[str], splits: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The place that each unit takes in a random order, [split, tile], and how many units
    make the first half. The first n places are a random sample of n units."""
    codes, names = pd.factorize(np.asarray(units))
    rng = np.random.default_rng(seed)
    places = np.stack([rng.permutation(len(names)) for _ in range(splits)])
    return places[:, codes], len(names) // 2


def curves(scores: dict[str, np.ndarray], weights: np.ndarray) -> dict[str, np.ndarray]:
    """The median of the two scores in every split, [split, bias along]."""
    return {
        name: np.stack([medians(boa[:, b], weights) for b in ALONG], axis=1)
        for name, boa in scores.items()
    }


def choose(found: dict[str, np.ndarray], limit: float = MAIN_LIMIT) -> np.ndarray:
    """Position along of the bias of highest shadow score that the limit allows."""
    allowed = found["mask"] >= found["mask"][:, :1] - limit - 1e-9
    return np.where(allowed, found["shadow"], -np.inf).argmax(axis=1)


def other_ways(counts: np.ndarray, boa: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """The mask score as the mean of the tiles and with all pixels, [split, bias along]."""
    defined = ~np.isnan(boa[:, ZERO])
    inside = weights[:, defined]
    binary = sweep.binary_counts(counts, "clear")
    pixels = np.stack([
        weights @ binary[name][:, ALONG].astype(np.float64) for name in ("tp", "tn", "fp", "fn")
    ], axis=-1)
    return {
        MEAN: inside @ boa[defined][:, ALONG] / inside.sum(axis=1, keepdims=True),
        PIXELS: _patch_boa(pixels),
    }


def _change(curve: np.ndarray, at: np.ndarray) -> np.ndarray:
    return np.take_along_axis(curve, at[:, None], axis=1)[:, 0] - curve[:, 0]


def _with_mean(values: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Each seed with the mean of its splits in front, which _interval reports."""
    return [np.concatenate([[v.mean()], v]) for v in values]


def tables(
    cloudsen12: Sweeps, external: External, splits: int = SPLITS, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The change of the scores on the half that did not choose, for the bias chosen here
    and for the one from CloudSEN12+; and how often the mask loses too much, by the number
    of squares that chose. A choice there is one seed in one split."""
    places, half = halves(squares(external.products), splits, seed)
    reading = (places >= half).astype(np.float32)
    seeds = kappaset.seeds()
    changes, failures = {}, {}
    for model in TRAINED:
        name = LABELS[model]
        came = positions([cloudsen12["", s, "validation"].of(model) for s in seeds])
        came = [max(int(p) - ZERO, 0) for p in came[limit_name(MAIN_LIMIT)]]  # none is below 0
        drawn: dict[tuple[str, str, str], list[np.ndarray]] = {}
        choices: dict[int, list[tuple[np.ndarray, ...]]] = {}
        for number, s in enumerate(seeds):
            counts = external.of(model, "", s)
            scores = patch_scores(counts)
            read = curves(scores, reading)
            ways = {MEDIAN: read["mask"], **other_ways(counts, scores["mask"], reading)}
            for size in (*(n for n in SQUARES if n < half), half):
                at = choose(curves(scores, (places < size).astype(np.float32)))
                choices.setdefault(size, []).append(
                    (sweep.BIASES[ALONG][at], *(_change(read[k], at) for k in ("shadow", "mask")))
                )
            for source, where in ((HERE, at), (THERE, np.full(splits, came[number]))):
                values = {("bias", ""): sweep.BIASES[ALONG][where]}
                values["shadow", MEDIAN] = _change(read["shadow"], where)
                values |= {("mask", way): _change(c, where) for way, c in ways.items()}
                for (score, way), v in values.items():
                    drawn.setdefault((source, score, way), []).append(v)
        for (source, score, way), values in drawn.items():
            table = _interval(_over_seeds(_with_mean(values), seed))
            changes[name, source, score, way] = {"mean" if k == "diff" else k: v
                                                 for k, v in table.items()}
        for size, found in choices.items():
            bias, shadow, mask = (np.stack(v) for v in zip(*found, strict=True))
            failures[name, size] = {
                "bias": bias.mean(), "bias low": np.percentile(bias, 2.5),
                "bias high": np.percentile(bias, 97.5),
                "shadow": shadow.mean(), "mask": mask.mean(),
                **{f"mask loses over {x:g} (%)": 100 * (mask < -x).mean() for x in LOSSES},
                "shadow does not gain (%)": 100 * (shadow <= 0).mean(),
            }
    return (
        pd.DataFrame(changes).T.rename_axis(["model", "bias from", "score", "way"]),
        pd.DataFrame(failures).T.rename_axis(["model", "squares that choose"]),
    )
