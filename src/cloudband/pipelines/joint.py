"""Is the shadow score the right place for the constant, when only the mask matters?

E32 in docs/experimentos.md, which holds the rule and the predictions written before the
run. The other experiments add a constant to the log-probability of shadow. A user who only
wants the mask of cloud and shadow would sooner move the limit between clear and the rest.
Two ways of doing so are set against the constant on shadow and against dilation:

- EVERY adds the constant to the three contaminated classes (thick cloud, thin cloud and
  shadow), which is the same as taking it from clear;
- SUM adds it to the log of the sum of their probabilities, the best rule for a mask when
  the probabilities are calibrated: with a price of k clear pixels per contaminated one,
  its best constant is then log(k).

In both, a pixel that leaves clear becomes the most likely of the contaminated classes, so
the counts keep the three classes and the shadow score can be read too. The networks and the
patches are those of label_edges, which also resumes a session that ended. The second half
does the same on KappaSet, where the dilation and OmniCloudMask 1.0 and 2.0 had not been
measured.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cloudband.datasets.cloudsen12 import NODATA_VALUE, Sample
from cloudband.datasets.kappaset import Tile
from cloudband.eval import operating_point as sweep
from cloudband.eval.phase2 import holm
from cloudband.pipelines import boa_price, dilation, kappaset, label_edges, significance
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
    _roi_weights,
)
from cloudband.pipelines.operating_point import Log, Sweeps
from cloudband.pipelines.phase2_eval import library_label, published_name

SHADOW, EVERY, SUM = 0, 1, 2
WAYS = {SHADOW: "shadow", EVERY: "every contaminated class", SUM: "sum of the probabilities"}
JOINT = (EVERY, SUM)
WIDER = "dilation"
ENDING = "joint"
PRICES = (1.0, 2.0, 3.0)
LOG_PRICES = (2.0, 3.0, 5.0, 10.0)
MARGIN = 0.5  # % of the contamination; a difference inside it does not matter (E32)
ZERO = dilation.ZERO
CONTAMINATED = [*sweep.OUTPUTS["cloud"], *sweep.OUTPUTS["shadow"]]

pending = partial(label_edges.pending, ending=ENDING)
load_sweeps = partial(label_edges.load_sweeps, ending=ENDING, widths=JOINT)


# ---- the two joint constants ------------------------------------------------------------


def sweep_mask(
    log_probabilities: torch.Tensor, annotated: torch.Tensor, biases: torch.Tensor, way: int
) -> np.ndarray:
    """counts[bias, annotated, predicted] of one patch, from its (4, H, W) scores, with the
    bias on every contaminated class or on the sum of them."""
    contaminated = log_probabilities[CONTAMINATED]
    best, winner = contaminated.max(dim=0)
    is_shadow = winner == len(sweep.OUTPUTS["cloud"])
    against = best if way == EVERY else torch.logsumexp(contaminated, dim=0)
    clear = torch.ones(len(log_probabilities), dtype=torch.bool)
    clear[CONTAMINATED] = False
    margin = log_probabilities[clear.to(log_probabilities.device)].amax(dim=0) - against
    first = torch.searchsorted(biases, margin.contiguous(), right=True)

    steps, keep = len(biases) + 1, annotated >= 0
    key = (annotated[keep] * 2 + is_shadow[keep].long()) * steps + first[keep]
    histogram = torch.bincount(key, minlength=sweep.CLASSES * 2 * steps)
    histogram = histogram.reshape(sweep.CLASSES, 2, steps).cpu().numpy()
    turned = histogram.cumsum(axis=2)[:, :, :-1]
    counts = np.empty((len(biases), sweep.CLASSES, sweep.CLASSES), dtype=np.int32)
    counts[:, :, sweep.CLEAR] = (histogram.sum(axis=(1, 2))[:, None] - turned.sum(axis=1)).T
    counts[:, :, sweep.CLOUD] = turned[:, 0].T
    counts[:, :, sweep.SHADOW] = turned[:, 1].T
    return counts


def _of_way(scores: torch.Tensor, annotated: torch.Tensor, grid: torch.Tensor, way: int):
    if way == SHADOW:
        return sweep.sweep_patch(scores, annotated, grid)
    return sweep_mask(scores, annotated, grid, way)


def sweep_ways(
    samples: Iterable[Sample],
    score: Callable[[np.ndarray], Mapping[str, torch.Tensor]],
    names: Sequence[str],
    device: str = "cpu",
    ways: Sequence[int] = JOINT,
) -> sweep.Sweep:
    """Every model at every bias in each way, one row of counts per model and way. Each model
    runs once per patch."""
    grid = torch.as_tensor(sweep.BIASES, dtype=torch.float32, device=device)
    scenes, rois, counts = [], [], []
    for sample in samples:
        annotated = torch.from_numpy(sweep.annotated_classes(sample.annotation)).to(device)
        scores = score(sample.image)
        counts.append(np.stack([
            _of_way(scores[name], annotated, grid, way) for name in names for way in ways
        ]))
        scenes.append(sample.identifier)
        rois.append(sample.roi_id)
    if not counts:
        raise ValueError("no samples were scored")
    return sweep.Sweep(
        tuple(label_edges._at_width(n, w) for n in names for w in ways), tuple(scenes),
        tuple(rois), sweep.BIASES, np.stack(counts, axis=1),
    )


run = partial(label_edges.run, ending=ENDING, make=sweep_ways)


def check_against_saved(
    joint: EdgeSweeps, cloudsen12: Sweeps, published: PublishedSweeps, tolerance: float = 1e-3
) -> pd.DataFrame:
    """With no bias, the mask of EVERY is the ordinary arg max: the largest share of a patch
    called clear in one and not in the other. An error means that other weights, bands or
    patches were read."""
    trained, versions = joint[EVERY]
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
            ours, theirs = found.of(model)[:, ZERO], before.of(model)[:, ZERO]
            pixels = theirs.sum(axis=(1, 2)).clip(min=1)
            change = np.abs(ours[..., sweep.CLEAR] - theirs[..., sweep.CLEAR]).max(axis=1)
            gaps.append(float((change / pixels).max()))
        rows[name] = {"largest gap (share of a patch)": max(gaps)}
    table = pd.DataFrame(rows).T
    if (table["largest gap (share of a patch)"] > tolerance).any():
        raise AssertionError(f"the masks differ from the saved sweeps:\n{table}")
    return table


# ---- the models of either data set --------------------------------------------------------


class Model:
    """One model: its units, and the counts of each seed in each way, on the validation split
    of CloudSEN12+ and on the test. widened holds the counts with no bias at each radius,
    [seed] of [patch, radius, annotated, predicted], and radii its scale in pixels."""

    def __init__(self, units, validation, test, widened=None, wider_validation=None):
        self.units, self.validation, self.test = tuple(units), validation, test
        self.widened, self.wider_validation = widened, wider_validation
        self.at_best = chosen(validation[SHADOW])


def models(
    joint: EdgeSweeps, cloudsen12: Sweeps, published: PublishedSweeps,
    dilated: EdgeSweeps | None = None,
) -> dict[str, Model]:
    """The eight models of the CloudSEN12+ test."""
    split = {"validation": {}, "test": {}}
    units = {}
    for way, held in ((SHADOW, (cloudsen12, published)), *((w, joint[w]) for w in JOINT)):
        for _, model, validation, test, one in cases(*held):
            split["validation"].setdefault(model, {})[way] = validation
            split["test"].setdefault(model, {})[way] = test
            units[model] = one
    wide = {} if dilated is None else dilation._models(dilated)
    return {
        model: Model(
            units[model], split["validation"][model], split["test"][model],
            *(_at_no_bias(wide[model][name]) if model in wide else None
              for name in ("test", "validation")),
        ) for model in units
    }


def _at_no_bias(of_radius: Mapping[int, Sequence[np.ndarray]]) -> list[np.ndarray]:
    """[seed] of [patch, radius, annotated, predicted], from {radius: [seed]}."""
    seeds = range(len(of_radius[0]))
    return [np.stack([of_radius[r][s][:, ZERO] for r in dilation.RADII], axis=1) for s in seeds]


# ---- the same clear pixels lost -------------------------------------------------------------


def table_same_clear(found: Mapping[str, Model], draws: int | None = None) -> pd.DataFrame:
    """The contamination that each way of masking more leaves in, in % of it, when it removes
    the clear pixels that the shadow constant of best shadow score removes; "diff" is that
    minus what the shadow constant leaves. The match is made again in every draw."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for name, model in found.items():
        read = _Resampled(model.test[SHADOW], model.units, draws, seed=0)
        codes, count = _by_unit(model.units)

        def both(by_unit, read=read):
            return np.concatenate([by_unit.sum(axis=1).mean(axis=0)[None], read.drawn(by_unit)])

        annotated = model.test[SHADOW][0][:, ZERO].sum(axis=-1, dtype=np.int64)
        of_unit = np.bincount(
            codes, annotated[:, sweep.CLEAR + 1 :].sum(axis=1), minlength=count
        )
        total = np.concatenate([[of_unit.sum()], read.weights @ of_unit])
        start = both(read.at(model.at_best))
        paths = {
            WAYS[way]: np.stack([_by_roi(c, codes, count)[0] for c in model.test[way]])
            for way in JOINT
        }
        if model.widened is not None:
            paths[WIDER] = np.stack([_by_roi(c, codes, count)[0] for c in model.widened])
        for way, path in paths.items():
            left = dilation._left_at(start[:, 0], both(path))
            change = 100 * (left - start[:, 1]) / total
            low, high = (np.nanpercentile(change[1:], [2.5, 97.5])
                         if np.isfinite(change[1:]).any() else (np.nan, np.nan))
            rows[name, way] = {
                "clear removed (%)": 100 * start[0, 0] / annotated[:, sweep.CLEAR].sum(),
                "contamination left, shadow constant (%)": 100 * start[0, 1] / total[0],
                "contamination left (%)": 100 * left[0] / total[0],
                "diff": change[0], "ci95 low": low, "ci95 high": high,
                "equivalent": -MARGIN < low and high < MARGIN,
                "draws out of reach (%)": 100 * np.isnan(change[1:]).mean(),
            }
    return pd.DataFrame(rows).T.rename_axis(["model", "way"])


# ---- cost ----------------------------------------------------------------------------------

PAIRS = ((WAYS[SUM], WAYS[SHADOW]), (WAYS[SUM], WIDER), (WAYS[SUM], WAYS[EVERY]))
TESTED = PAIRS[:2]


def table_cost(
    found: Mapping[str, Model], prices: Sequence[float] = PRICES, draws: int | None = None
) -> pd.DataFrame:
    """Cost, in clear pixels per 100 annotated ones, of each way of masking more, chosen on
    the validation at each price, and what one saves over another on the test. The p-values
    are adjusted over the comparisons of TESTED, the ones in the rule of E32."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for name, model in found.items():
        read = _Resampled(model.test[SHADOW], model.units, draws, seed=0)
        codes, count = _by_unit(model.units)
        held = {WAYS[w]: (model.validation[w], model.test[w]) for w in WAYS}
        if model.widened is not None and model.wider_validation is not None:
            held[WIDER] = (model.wider_validation, model.widened)
        on_test = {
            way: np.stack([_by_roi(c, codes, count)[0] for c in test])
            for way, (_, test) in held.items()
        }
        on_validation = {
            way: [mask_errors(v).sum(axis=0) for v in validation]
            for way, (validation, _) in held.items()
        }
        for price in prices:
            at, picked = {}, {}
            for way, errors in on_validation.items():
                if way == WIDER:
                    positions = [int(cost(e, price).argmin()) for e in errors]
                    scale = dilation.PIXEL * np.asarray(dilation.RADII)
                    label = "metres, dilation"
                else:
                    positions = [int(cheapest(e, [price])[0]) for e in errors]
                    scale, label = sweep.BIASES, f"bias, {way}"
                at[way] = np.stack([
                    e[:, p] for e, p in zip(on_test[way], positions, strict=True)
                ])
                picked[label] = float(np.mean(scale[positions]))
            levels = {
                f"cost, {way}": 100 * cost(e, price).sum(axis=1).mean() / read.pixels.sum()
                for way, e in at.items()
            }
            for a, b in PAIRS:
                if a in at and b in at:
                    rows[name, price, f"{a} - {b}"] = {
                        **levels, **picked, **read.difference(at[a], at[b], price),
                    }
    table = pd.DataFrame(rows).T.rename_axis(["model", "price", "comparison"])
    tested = table.index.get_level_values("comparison").isin([f"{a} - {b}" for a, b in TESTED])
    return dilation._supported(table, pd.Series(holm(table["p"][tested]), table.index[tested]))


# ---- calibration ----------------------------------------------------------------------------


def table_log_price(
    found: Mapping[str, Model], prices: Sequence[float] = LOG_PRICES
) -> pd.DataFrame:
    """The constant of lowest cost at each price, on the validation and on the test, mean of
    the seeds, and its distance to the log of the price. Only for the sum is that log what
    calibrated probabilities would ask for."""
    rows = {}
    for name, model in found.items():
        for way, label in WAYS.items():
            for price in prices:
                best = {
                    split: float(np.mean([
                        sweep.BIASES[cheapest(mask_errors(c).sum(axis=0), [price])[0]]
                        for c in counts[way]
                    ])) for split, counts in (("validation", model.validation),
                                              ("test", model.test))
                }
                rows[name, label, price] = {
                    **best, "log of the price": np.log(price),
                    "validation - log": best["validation"] - np.log(price),
                    "test - log": best["test"] - np.log(price),
                }
    return pd.DataFrame(rows).T.rename_axis(["model", "way", "price"])


# ---- the two scores ---------------------------------------------------------------------------

READ = {"shadow": sweep.shadow_at, "mask": invalid_at}


def same_clear_positions(model: Model, way: int) -> list[int]:
    """The bias of each seed whose mask removes, on the validation, the clear pixels nearest
    to those that the shadow constant of best shadow score removes there."""
    out = []
    for shadow, other, at in zip(
        model.validation[SHADOW], model.validation[way], model.at_best, strict=True
    ):
        wanted = mask_errors(shadow[:, at]).sum(axis=0)[0]
        removed = mask_errors(other).sum(axis=0)[:, 0]
        out.append(int(np.abs(removed - wanted).argmin()))
    return out


def _change(moved: np.ndarray, still: np.ndarray, weights: np.ndarray, seed: int) -> dict:
    after, before = (
        _over_seeds([sweep.weighted_medians(b, weights) for b in _patch_boa(c)], seed)
        for c in (moved, still)
    )
    return {"without": before[0], "with": after[0], **_interval(after - before)}


def table_scores(
    found: Mapping[str, Model], draws: int | None = None, seed: int = 0
) -> pd.DataFrame:
    """The change of the shadow and of the mask score, against the model with no bias, with
    the shadow constant and with each joint constant that removes as many clear pixels on the
    validation; and with the joint constants minus the shadow one."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for name, model in found.items():
        weights = _roi_weights(model.units, draws, seed)
        still = [ZERO] * len(model.at_best)
        for score, read in READ.items():
            before = read(model.test[SHADOW], still)
            shadow = read(model.test[SHADOW], model.at_best)
            rows[name, score, WAYS[SHADOW], "no constant"] = {
                "bias": float(np.mean(sweep.BIASES[model.at_best])),
                **_change(shadow, before, weights, seed),
            }
            for way in JOINT:
                at = same_clear_positions(model, way)
                moved = read(model.test[way], at)
                bias = float(np.mean(sweep.BIASES[at]))
                for label, other in (("no constant", before), ("shadow constant", shadow)):
                    rows[name, score, WAYS[way], label] = {
                        "bias": bias, **_change(moved, other, weights, seed),
                    }
    return pd.DataFrame(rows).T.rename_axis(["model", "score", "way", "against"])


# ---- KappaSet --------------------------------------------------------------------------------

FOLDER = "kappaset_masks"  # beside results/, so that no other notebook downloads it
BIASED, RADII_FOLDER = "biased", "widened"
VERSIONS = (1.0, 2.0)  # 3.0 and 4.0 were trained on KappaSet


def networks() -> tuple[str, ...]:
    """The cross-entropy networks and ensembles of kappaset.py, and the two versions."""
    own = [kappaset.member_name(m, "", s) for s in kappaset.seeds() for m in kappaset.TRAINED]
    return (*own, *(published_name(v) for v in VERSIONS))


def checkpoint_paths(store) -> list[Path]:
    return [
        store.checkpoint_path(name) for seed in kappaset.seeds()
        for name in kappaset.l1c13_eval.checkpoint_names(seed, label_edges.EXPERIMENT).values()
    ]


def load_scores(
    store, device: str,
    published: Callable[[float, str], Callable] = boa_price._published_scores,
) -> Callable[[np.ndarray], dict[str, torch.Tensor]]:
    """From a tile to the log-probabilities of every model of networks()."""
    members = {
        kappaset.member_name(model, "", seed): network for seed in kappaset.seeds()
        for model, network in kappaset.l1c13_eval.load_members(
            store, seed, device, label_edges.EXPERIMENT
        ).items()
    }
    ensembles = {n: parts for n, parts in kappaset.ensembles().items() if n in networks()}
    own = sweep.member_scores(members, ensembles, device)
    versions = [published(version, device) for version in VERSIONS]

    def score(image: np.ndarray) -> dict[str, torch.Tensor]:
        scores = own(image)
        # the library leaves out of its normalisation the pixels with 0 in every band, and
        # read_tile marks those without data with another number
        marked = np.where((image == NODATA_VALUE).all(axis=0), 0, image)
        for version in versions:
            scores |= version(marked)
        return scores

    return score


def sweep_tiles(
    samples: Sequence[Sample], score: Callable, names: Sequence[str], device: str
) -> tuple[sweep.Sweep, sweep.Sweep]:
    """The counts of every model in the three ways at every bias, and with no bias at every
    radius of the dilation (in pixels, in the place of the biases)."""
    grid = torch.as_tensor(sweep.BIASES, dtype=torch.float32, device=device)
    biased, wider = [], []
    for sample in samples:
        annotated = torch.from_numpy(sweep.annotated_classes(sample.annotation)).to(device)
        scores = score(sample.image)
        biased.append(np.stack([
            _of_way(scores[n], annotated, grid, way) for n in names for way in WAYS
        ]))
        limits = [dilation.threshold(scores[n]) for n in names]
        wider.append(np.stack([
            np.stack([
                dilation.count_mask(dilation.widened(limit, r), annotated, grid[ZERO : ZERO + 1])[0]
                for r in dilation.RADII
            ]) for limit in limits
        ]))
    scenes = tuple(s.identifier for s in samples)
    rois = tuple(s.roi_id for s in samples)
    return (
        sweep.Sweep(tuple(label_edges._at_width(n, w) for n in names for w in WAYS), scenes,
                    rois, sweep.BIASES, np.stack(biased, axis=1)),
        sweep.Sweep(tuple(names), scenes, rois, np.asarray(dilation.RADII, dtype=float),
                    np.stack(wider, axis=1)),
    )


def shards_left(tiles: Sequence[Tile], directory: Path) -> dict[int, Sequence[Tile]]:
    return {
        position: shard for position, shard in enumerate(kappaset._shards(tiles))
        if not all(kappaset.shard_path(Path(directory) / kind, position).exists()
                   for kind in (BIASED, RADII_FOLDER))
    }


def score_kappaset(
    tiles: Sequence[Tile],
    directory: Path,
    read: Callable[[Sequence[Tile]], list[Sample]],
    load: Callable[[], Callable[[np.ndarray], Mapping[str, torch.Tensor]]],
    device: str,
    saved: Callable[[list[Path]], None] = lambda paths: None,
    log: Log = print,
) -> None:
    """Every shard not yet saved, one file with the biases and one with the radii. The
    networks load only if there is one."""
    left, total = shards_left(tiles, directory), len(kappaset._shards(tiles))
    log(f"{total - len(left)} of {total} shards already scored")
    if not left:
        return
    score, names = load(), networks()
    for position, samples in kappaset._read_ahead(left, read):
        both = sweep_tiles(samples, score, names, device)
        if position == next(iter(left)):
            of_shadow = [i for i in range(len(both[0].models)) if i % len(WAYS) == SHADOW]
            kappaset._check_first(sweep.Sweep(
                tuple(both[0].models[i] for i in of_shadow), both[0].scenes, both[0].rois,
                both[0].biases, both[0].counts[of_shadow],
            ))
        paths = [kappaset.shard_path(Path(directory) / kind, position)
                 for kind in (BIASED, RADII_FOLDER)]
        for found, path in zip(both, paths, strict=True):
            found.save(path)
        saved(paths)
        log(f"shard {position + 1} of {total} scored and saved")


def kappaset_models(
    tiles: Sequence[Tile], directory: Path, development: set[str],
    cloudsen12: Sweeps, published: PublishedSweeps, joint: EdgeSweeps,
    dilated: EdgeSweeps | None = None,
) -> dict[str, Model]:
    """The six models read on KappaSet, with the validation split of CloudSEN12+."""
    biased = kappaset.load(tiles, Path(directory) / BIASED, development).counts
    wider = kappaset.load(tiles, Path(directory) / RADII_FOLDER, development).counts
    out = {}
    for label, model in models(joint, cloudsen12, published, dilated).items():
        names = _names_on_kappaset(label)
        if names is None:
            continue
        out[label] = Model(
            biased.rois, model.validation,
            {way: [biased.of(label_edges._at_width(n, way)) for n in names] for way in WAYS},
            [wider.of(n) for n in names], model.wider_validation,
        )
    return out


def _names_on_kappaset(label: str) -> list[str] | None:
    for version in VERSIONS:
        if label == library_label(version):
            return [published_name(version)]
    for model in kappaset.TRAINED:
        if label == kappaset.LABELS[model]:
            return [kappaset.member_name(model, "", seed) for seed in kappaset.seeds()]
    return None


def table_kappaset_scores(
    found: Mapping[str, Model], limit: float = 0.5, draws: int | None = None, seed: int = 0
) -> pd.DataFrame:
    """The change of the two scores with the two shadow constants of the article, chosen on
    the validation split of CloudSEN12+. The p-values are adjusted over the rows."""
    from cloudband.pipelines import trade_off

    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for name, model in found.items():
        weights = _roi_weights(model.units, draws, seed)
        still = [ZERO] * len(model.at_best)
        at = trade_off.positions(model.validation[SHADOW])
        for constant in (trade_off.limit_name(limit), trade_off.BEST_SHADOW):
            for score, read in READ.items():
                moved, before = read(model.test[SHADOW], at[constant]), read(
                    model.test[SHADOW], still
                )
                rows[constant, name, score] = {
                    "bias": float(np.mean(sweep.BIASES[at[constant]])),
                    **_change(moved, before, weights, seed),
                    "p": sweep.swap_test(moved, before, model.units)["median BOA"],
                }
    table = pd.DataFrame(rows).T.rename_axis(["constant", "model", "score"])
    return dilation._supported(table, holm(table["p"]))


# ---- figures ------------------------------------------------------------------------------------


def figure_same_clear(table: pd.DataFrame) -> Figure:
    """The contamination that each way leaves minus what the shadow constant leaves, with the
    same clear pixels lost. Left of 0, the way is better than the shadow constant."""
    names = [w for w in (WAYS[SUM], WAYS[EVERY], WIDER) if w in table.index.unique("way")]
    figure, ax = dilation._forest(
        {name.capitalize(): (table.xs(name, level="way"), *shade)
         for name, shade in zip(names, reversed(dilation.SHADES), strict=False)},
        list(dict.fromkeys(table.index.get_level_values("model"))),
    )
    ax.set_xlabel("Contamination left, minus that of the shadow constant (% of it)")
    ax.set_title("Same clear pixels lost as with the shadow constant", loc="left", fontsize=10)
    return figure


def figure_log_price(table: pd.DataFrame) -> Figure:
    """The constant of lowest cost against the log of the price, for the shadow and for the
    sum of the probabilities. On the dashed line the probabilities are calibrated, for the
    sum only."""
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True, layout="constrained")
    for ax, way in zip(axes, (WAYS[SHADOW], WAYS[SUM]), strict=True):
        found = table.xs(way, level="way").astype(float)
        for _, line in found.groupby(level="model", sort=False):
            ax.plot(line["log of the price"], line["validation"], color="#1c5cab", lw=1.1,
                    alpha=0.7)
        span = [found["log of the price"].min(), found["log of the price"].max()]
        ax.plot(span, span, color="0.4", ls="--", lw=1)
        ax.set_title(way.capitalize(), loc="left", fontsize=10)
        ax.set_xlabel("Log of the price")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("Constant of lowest cost")
    plt.close(figure)
    return figure


def save_tables(results_dir: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    for name, table in tables.items():
        table.to_csv(Path(results_dir) / f"phase2-v2-joint-{name}.csv")
