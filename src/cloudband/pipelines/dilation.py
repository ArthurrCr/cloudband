"""Does the bias do what widening the mask does?

E27 in docs/experimentos.md, which holds the rule and the predictions written before the
run. Widening a mask of cloud and shadow by some pixels is the usual way to let less
contamination through. Here it is set against the bias on the shadow score, at the same
clear pixels lost and at the same price of a contaminated pixel, and the bias is read again
on masks that were already widened.

A pixel is out of the widened mask, that is, still called clear, when every pixel within
the radius is called clear. The pixels called cloud or shadow only grow with the bias, so
each pixel has one threshold, the lowest one within the radius, and one pass over a patch
gives the counts at every bias.

The widened mask has no classes: the counts keep the annotated class of each pixel and only
whether it was called clear, with the rest under shadow. The networks and the patches are
those of label_edges, which also resumes a session that ended. Radius 0 is the mask as it
is and must repeat the counts saved before.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval import operating_point as sweep
from cloudband.eval.phase2 import holm
from cloudband.pipelines import label_edges, significance
from cloudband.pipelines.boa_price import PublishedSweeps
from cloudband.pipelines.cost_curve import (
    _by_roi,
    _Resampled,
    cheapest,
    cost,
    mask_errors,
)
from cloudband.pipelines.final_mask import _by_unit, cases, chosen, invalid_at
from cloudband.pipelines.label_edges import (
    EdgeSweeps,
    _interval,
    _over_seeds,
    _patch_boa,
)
from cloudband.pipelines.operating_point import Sweeps
from cloudband.pipelines.phase2_eval import library_label

RADII = (0, 1, 2, 3, 4, 6, 12)  # pixels of 10 m
MAIN_RADIUS = 2
PIXEL = 10  # m
PRICES = (1.0, 2.0, 3.0)
ENDING = "dilated"
BIAS, WIDER, BOTH = "bias", "dilation", "bias and dilation"
PAIRS = ((BIAS, WIDER), (BOTH, WIDER))
SUM = ((BOTH, BIAS),)
ZERO = int(np.flatnonzero(sweep.BIASES == 0)[0])

pending = partial(label_edges.pending, ending=ENDING)
load_sweeps = partial(label_edges.load_sweeps, ending=ENDING, widths=RADII)


# ---- the widened mask ------------------------------------------------------------------


def threshold(log_probabilities: torch.Tensor) -> torch.Tensor:
    """The bias above which each pixel stops being clear, from its (4, H, W) scores; minus
    infinity where cloud already wins."""
    others = log_probabilities.clone()
    others[list(sweep.OUTPUTS["shadow"])] = -torch.inf
    best, winner = others.max(dim=0)
    cloud = torch.isin(winner, torch.tensor(sweep.OUTPUTS["cloud"], device=winner.device))
    margin = best - log_probabilities[list(sweep.OUTPUTS["shadow"])].amax(dim=0)
    return margin.masked_fill(cloud, -torch.inf)


def widened(values: torch.Tensor, radius: int) -> torch.Tensor:
    """The lowest of values within radius pixels, from centre to centre. What lies outside
    the patch is not known and changes nothing."""
    if radius == 0:
        return values
    lowest, rows = torch.full_like(values, torch.inf), {}
    height = len(values)
    for step in range(-radius, radius + 1):
        half = math.isqrt(radius**2 - step**2)
        if half not in rows:
            rows[half] = -torch.nn.functional.max_pool1d(
                -values[:, None], 2 * half + 1, stride=1, padding=half
            )[:, 0]
        into = slice(max(0, -step), min(height, height - step))
        out_of = slice(max(0, step), min(height, height + step))
        lowest[into] = torch.minimum(lowest[into], rows[half][out_of])
    return lowest


def count_mask(
    limits: torch.Tensor, annotated: torch.Tensor, biases: torch.Tensor
) -> np.ndarray:
    """counts[bias, annotated, called] of a mask, from the threshold of each pixel."""
    first = torch.searchsorted(biases, limits.contiguous(), right=True)
    keep, steps = annotated >= 0, len(biases) + 1
    histogram = torch.bincount(
        annotated[keep] * steps + first[keep], minlength=sweep.CLASSES * steps
    ).reshape(sweep.CLASSES, steps).cpu().numpy()
    called = histogram.cumsum(axis=1)[:, :-1]
    counts = np.zeros((len(biases), sweep.CLASSES, sweep.CLASSES), dtype=np.int32)
    counts[:, :, sweep.SHADOW] = called.T
    counts[:, :, sweep.CLEAR] = (histogram.sum(axis=1, keepdims=True) - called).T
    return counts


def sweep_radii(
    samples: Iterable[Sample],
    score: Callable[[np.ndarray], Mapping[str, torch.Tensor]],
    names: Sequence[str],
    device: str = "cpu",
    radii: Sequence[int] = RADII,
) -> sweep.Sweep:
    """The mask of every model at every bias and radius, one row of counts per model and
    radius. Each model runs once per patch."""
    grid = torch.as_tensor(sweep.BIASES, dtype=torch.float32, device=device)
    scenes, rois, counts = [], [], []
    for sample in samples:
        annotated = torch.from_numpy(sweep.annotated_classes(sample.annotation)).to(device)
        scores = score(sample.image)
        limits = [threshold(scores[name]) for name in names]
        counts.append(np.stack([
            count_mask(widened(limit, r), annotated, grid) for limit in limits for r in radii
        ]))
        scenes.append(sample.identifier)
        rois.append(sample.roi_id)
    if not counts:
        raise ValueError("no samples were scored")
    return sweep.Sweep(
        tuple(label_edges._at_width(n, r) for n in names for r in radii), tuple(scenes),
        tuple(rois), sweep.BIASES, np.stack(counts, axis=1),
    )


run = partial(label_edges.run, ending=ENDING, make=sweep_radii)


def check_against_saved(
    dilated: EdgeSweeps, cloudsen12: Sweeps, published: PublishedSweeps, tolerance: float = 1e-3
) -> pd.DataFrame:
    """Radius 0 against the sweeps of E13 and E16: the largest share of a patch called clear
    in one and not in the other, over every bias. An error means that other weights, bands
    or patches were read."""
    trained, versions = dilated[0]
    pairs = {f"13 bands, seed {seed}, {split}": (found, cloudsen12["", seed, split])
             for (_, seed, split), found in trained.items()}
    pairs |= {f"{library_label(version)}, {split}": (found, published[version, split])
              for (version, split), found in versions.items()}
    rows = {}
    for name, (found, before) in pairs.items():
        if found.scenes != before.scenes:
            raise AssertionError(f"{name}: the patches are not those of the saved sweep")
        gaps = []
        for model in found.models:
            ours, theirs = found.of(model), before.of(model)
            pixels = theirs[:, 0].sum(axis=(1, 2)).clip(min=1)
            change = np.abs(ours[..., sweep.CLEAR] - theirs[..., sweep.CLEAR])
            gaps.append(float((change.max(axis=(1, 2)) / pixels).max()))
        rows[name] = {"largest gap (share of a patch)": max(gaps)}
    table = pd.DataFrame(rows).T
    if (table["largest gap (share of a patch)"] > tolerance).any():
        raise AssertionError(f"radius 0 differs from the saved sweeps:\n{table}")
    return table


# ---- the bias against the dilation -----------------------------------------------------


def _models(dilated: EdgeSweeps) -> dict[str, dict]:
    """{model: {"units", "validation", "test"}}, with the counts of each split as
    {radius: [seed]}."""
    found: dict[str, dict] = {}
    for radius in RADII:
        for _, model, validation, test, units in cases(*dilated[radius]):
            one = found.setdefault(model, {"units": units, "validation": {}, "test": {}})
            one["validation"][radius], one["test"][radius] = validation, test
    return found


def _by_radius(test: Mapping[int, Sequence[np.ndarray]], units: Sequence[str]) -> np.ndarray:
    """[seed, unit, radius, bias, 2], the clear pixels removed and the contamination left."""
    codes, count = _by_unit(units)
    seeds = range(len(test[0]))
    return np.stack([
        np.stack([_by_roi(test[r][s], codes, count)[0] for r in RADII], axis=1) for s in seeds
    ])


def recipes(errors: np.ndarray, price: float) -> dict[str, tuple[int, int]]:
    """(radius, bias) positions of lowest cost with only the bias, only the dilation and
    both, from [radius, bias, 2]; among equals, the smallest radius."""
    alone = int(cheapest(errors[0], [price])[0])
    of_radius = [int(cheapest(e, [price])[0]) for e in errors]
    costs = [cost(e[b], price) for e, b in zip(errors, of_radius, strict=True)]
    radius = int(np.argmin(costs))
    return {
        BIAS: (0, alone),
        WIDER: (int(cost(errors[:, ZERO], price).argmin()), ZERO),
        BOTH: (radius, of_radius[radius]),
    }


def table_cost(
    dilated: EdgeSweeps,
    prices: Sequence[float] = PRICES,
    draws: int | None = None,
    pairs: Sequence[tuple[str, str]] = PAIRS,
) -> pd.DataFrame:
    """Cost, in clear pixels per 100 annotated ones, of the three recipes chosen on the
    validation at each price, and what changing one for another saves on the test. The
    p-values are adjusted over the rows of the call; pairs=SUM asks what the dilation adds
    to the bias, which is not in the rule of E27."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for model, one in _models(dilated).items():
        read = _Resampled(one["test"][0], one["units"], draws, seed=0)
        on_test = _by_radius(one["test"], one["units"])
        on_validation = [
            np.stack([
                mask_errors(one["validation"][r][s]).sum(axis=0) for r in RADII
            ]) for s in range(len(on_test))
        ]
        for price in prices:
            found = [recipes(errors, price) for errors in on_validation]
            errors = {
                name: np.stack([
                    e[:, f[name][0], f[name][1]] for e, f in zip(on_test, found, strict=True)
                ]) for name in (BIAS, WIDER, BOTH)
            }
            levels = {
                f"cost, {name}": 100 * cost(e, price).sum(axis=1).mean() / read.pixels.sum()
                for name, e in errors.items()
            }
            picked = {
                f"{kind}, {name}": float(np.mean([scale[f[name][axis]] for f in found]))
                for name in (BIAS, WIDER, BOTH)
                for axis, (kind, scale) in enumerate(
                    (("metres", PIXEL * np.asarray(RADII)), ("bias", sweep.BIASES))
                )
                if not (name == BIAS and axis == 0) and not (name == WIDER and axis == 1)
            }
            for a, b in pairs:
                rows[model, price, f"{a} - {b}"] = {
                    **levels, **picked, **read.difference(errors[a], errors[b], price),
                }
    table = pd.DataFrame(rows).T.rename_axis(["model", "price", "comparison"])
    return _supported(table, holm(table["p"]))


def table_path(cloudsen12: Sweeps, published: PublishedSweeps) -> pd.DataFrame:
    """Clear pixels removed and contamination left, in % of each, along the bias from 0 and
    with no dilation, on the test; mean of the seeds."""
    rows = {}
    for _, model, _, test, _ in cases(cloudsen12, published):
        annotated = test[0][:, ZERO].sum(axis=(0, 2), dtype=np.int64)
        total = annotated[sweep.CLEAR], annotated[sweep.CLEAR + 1 :].sum()
        found = np.mean([mask_errors(counts).sum(axis=0) for counts in test], axis=0)
        for position in range(ZERO, len(sweep.BIASES)):
            removed, left = 100 * found[position] / total
            rows[model, float(sweep.BIASES[position])] = {
                "clear removed (%)": removed, "contamination left (%)": left,
            }
    return pd.DataFrame(rows).T.rename_axis(["model", "bias"])


def _supported(table: pd.DataFrame, adjusted) -> pd.DataFrame:
    table["p holm"] = adjusted
    apart = (table["ci95 low"] > 0) | (table["ci95 high"] < 0)
    table["supported"] = apart & (table["p holm"] < significance.LEVEL)
    return table


def _left_at(removed: np.ndarray, path: np.ndarray) -> np.ndarray:
    """The contamination left where the path of a bias, [draw, bias, 2], removes this many
    clear pixels, between its two nearest biases; nan past the last one."""
    out = np.full(len(removed), np.nan)
    for draw, (wanted, along) in enumerate(zip(removed, path, strict=True)):
        if along[0, 0] <= wanted <= along[-1, 0]:
            out[draw] = np.interp(wanted, along[:, 0], along[:, 1])
    return out


def table_same_clear(dilated: EdgeSweeps, draws: int | None = None) -> pd.DataFrame:
    """For each radius with no bias, the contamination left in, in % of it, beside what the
    bias leaves when it removes the same clear pixels. The match is made again in every draw
    of regions and seeds. "draws out of reach" is the share (%) in which no bias of the
    sweep removes that much."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for model, one in _models(dilated).items():
        read = _Resampled(one["test"][0], one["units"], draws, seed=0)
        errors = _by_radius(one["test"], one["units"])
        codes, count = _by_unit(one["units"])
        annotated = one["test"][0][0][:, 0].sum(axis=-1, dtype=np.int64)
        contaminated = np.bincount(
            codes, annotated[:, sweep.CLEAR + 1 :].sum(axis=1), minlength=count
        )
        clear = annotated[:, sweep.CLEAR].sum()
        drawn = np.concatenate([
            errors.sum(axis=1).mean(axis=0)[None], read.drawn(errors)
        ])
        total = np.concatenate([[contaminated.sum()], read.weights @ contaminated])
        still, path = drawn[:, 0, ZERO], drawn[:, 0, ZERO:]
        for at, radius in enumerate(RADII[1:], start=1):
            wider = drawn[:, at, ZERO]
            of_bias = _left_at(wider[:, 0], path)
            change = 100 * (of_bias - wider[:, 1]) / total
            low, high = np.nanpercentile(change[1:], [2.5, 97.5]) if (
                np.isfinite(change[1:]).any()
            ) else (np.nan, np.nan)
            rows[model, radius] = {
                "metres": radius * PIXEL,
                "clear removed, no change (%)": 100 * still[0, 0] / clear,
                "clear removed (%)": 100 * wider[0, 0] / clear,
                "contamination left, no change (%)": 100 * still[0, 1] / total[0],
                "contamination left, dilation (%)": 100 * wider[0, 1] / total[0],
                "contamination left, bias (%)": 100 * of_bias[0] / total[0],
                "diff": change[0], "ci95 low": low, "ci95 high": high,
                "draws out of reach (%)": 100 * np.isnan(change[1:]).mean(),
                "clear lost per contaminated recovered, dilation":
                    (wider[0, 0] - still[0, 0]) / (still[0, 1] - wider[0, 1]),
            }
    return pd.DataFrame(rows).T.rename_axis(["model", "radius"])


def table_mask_score(
    dilated: EdgeSweeps,
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """The median BOA of the mask at each radius, without the bias of best shadow score and
    with it, and the change that the bias makes. That bias is chosen on the validation from
    the sweeps with every class, as in E22."""
    draws = draws or significance.INTERVAL_DRAWS
    position = {
        model: chosen(validation)
        for _, model, validation, _, _ in cases(cloudsen12, published)
    }
    rows = {}
    for model, one in _models(dilated).items():
        weights = label_edges._roi_weights(one["units"], draws, seed)
        for radius, test in one["test"].items():
            counts = [invalid_at(test, p) for p in ([ZERO] * len(test), position[model])]
            before, after = (
                _over_seeds([sweep.weighted_medians(b, weights) for b in _patch_boa(c)], seed)
                for c in counts
            )
            rows[model, radius] = {
                "metres": radius * PIXEL, "without": before[0], "with": after[0],
                **_interval(after - before),
                "p": sweep.swap_test(counts[1], counts[0], one["units"])["median BOA"],
            }
    table = pd.DataFrame(rows).T.rename_axis(["model", "radius"])
    tested = table.index.get_level_values("radius") > 0
    return _supported(table, pd.Series(holm(table["p"][tested]), table.index[tested]))


# ---- figures ---------------------------------------------------------------------------


def _forest(rows: Mapping[str, tuple[pd.DataFrame, str, str]], models: Sequence[str]) -> tuple:
    figure, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    ax.axvline(0, color="0.6", lw=0.8, zorder=0)
    shifts = np.linspace(0.2, -0.2, len(rows)) if len(rows) > 1 else [0.0]
    for (label, (table, marker, color)), shift in zip(rows.items(), shifts, strict=True):
        found = table.loc[list(models)].astype(float)
        ax.errorbar(
            found["diff"], -np.arange(len(models)) + shift,
            xerr=[found["diff"] - found["ci95 low"], found["ci95 high"] - found["diff"]],
            fmt=marker, color=color, mec="white", mew=0.5, ms=6, elinewidth=1.2, label=label,
        )
    ax.set_yticks(-np.arange(len(models)), models)
    ax.tick_params(axis="y", length=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    if len(rows) > 1:
        figure.legend(loc="outside lower center", ncols=len(rows), frameon=False)
    plt.close(figure)
    return figure, ax


SHADES = (("o", "#9a9a9a"), ("s", "#1c5cab"), ("D", "#0b2f5e"))


def figure_same_clear(table: pd.DataFrame, radius: int = MAIN_RADIUS) -> Figure:
    """The contamination that the bias leaves minus what the dilation leaves, with the same
    clear pixels lost. Left of 0, the bias is better. The bars are 95% intervals."""
    found = table.xs(radius, level="radius")
    figure, ax = _forest({"": (found, *SHADES[1])}, list(found.index))
    ax.set_xlabel("Contamination left, bias minus dilation (% of the contamination)")
    ax.set_title(f"Same clear pixels lost as with {radius * PIXEL} m of dilation",
                 loc="left", fontsize=10)
    return figure


def figure_cost(table: pd.DataFrame, comparison: tuple[str, str] = PAIRS[0]) -> Figure:
    """The difference in cost of two recipes at each price. Left of 0, the first is better."""
    found = table.xs(" - ".join(comparison), level="comparison")
    prices = list(dict.fromkeys(found.index.get_level_values("price")))
    figure, ax = _forest(
        {f"Price {price:g}": (found.xs(price, level="price"), *shade)
         for price, shade in zip(prices, SHADES, strict=False)},
        list(dict.fromkeys(found.index.get_level_values("model"))),
    )
    ax.set_xlabel(f"Cost, {comparison[0]} minus {comparison[1]} (clear pixels per 100)")
    return figure


def figure_mask_score(table: pd.DataFrame, radii: Sequence[int] = (0, 2, 12)) -> Figure:
    """What the bias changes in the median BOA of masks widened by some radii."""
    figure, ax = _forest(
        {f"{r * PIXEL} m of dilation": (table.xs(r, level="radius"), *shade)
         for r, shade in zip(radii, SHADES, strict=False)},
        list(dict.fromkeys(table.index.get_level_values("model"))),
    )
    ax.set_xlabel("Change in the median BOA of the mask with the bias (points)")
    return figure


def save_tables(results_dir: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    for name, table in tables.items():
        table.to_csv(results_dir / f"phase2-v2-dilation-{name}.csv")
