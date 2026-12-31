"""Does the contradiction between the two scores live on the edges of the annotation?

E25 in docs/experimentos.md, which holds the rule and the predictions written before the
run. In the three scenes of E24 the bias that raises the shadow score and lowers the one of
the mask mostly widens edges, and the edge is where the annotation is least certain. So
both scores are read again without the pixels near an annotated edge.

An edge is where two annotated classes meet (clear, cloud, shadow). A pixel is left out at
a width of w when a pixel annotated as another class lies within w pixels of it, so a band
of w is dropped on each side. The predictions are the same ones: only the pixels that are
scored change. Dropping them also makes some patches lose their shadow or their clear sky,
and these have no score, so the change on all the pixels is read on the same patches.

The counts of E22 have no positions, so the 5 seeds of the 13-band cross-entropy networks
and OmniCloudMask 1.0 to 4.0 are run once more on the validation and test patches of
CloudSEN12+. Each seed and version is saved when it is done, and a session that ends goes
on from what is missing. Width 0 drops nothing and must repeat the counts saved before.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval import operating_point as sweep
from cloudband.eval.phase2 import holm
from cloudband.pipelines import boa_price, l1c13_eval, significance
from cloudband.pipelines.boa_price import PublishedSweeps
from cloudband.pipelines.final_mask import cases, chosen, invalid_at
from cloudband.pipelines.l1c13_eval import EXPERIMENT
from cloudband.pipelines.operating_point import SPLITS, Log, Sweeps, sweep_path
from cloudband.pipelines.phase2_eval import (
    ENSEMBLES,
    PUBLISHED_VERSIONS,
    library_label,
    published_name,
)
from cloudband.train.cache import LocalCache

WIDTHS = (0, 1, 2, 5)  # pixels of 10 m
MAIN_WIDTH = 2
PIXEL = 10  # m
SAME, AGAIN = "chosen on all pixels", "chosen without the edges"
READ = {"shadow": sweep.shadow_at, "mask": invalid_at}
SCORE_NAMES = {"shadow": "shadow", "mask": "mask of cloud and shadow"}
WITHOUT, SAME_PATCHES = "without the edges", "all pixels, same patches"
EXPLAINED = "all pixels minus without the edges"

EdgeSweeps = dict[int, tuple[Sweeps, PublishedSweeps]]


# ---- the pixels left out ---------------------------------------------------------------


def near_edge(annotated: torch.Tensor, width: int) -> torch.Tensor:
    """The annotated pixels with one of another annotated class within width pixels, from
    centre to centre. Pixels with no annotation make no edge."""
    if width == 0:
        return torch.zeros_like(annotated, dtype=torch.bool)
    steps = torch.arange(-width, width + 1, device=annotated.device)
    disc = (steps[:, None] ** 2 + steps**2 <= width**2).float()
    others = torch.stack([
        (annotated >= 0) & (annotated != one) for one in range(sweep.CLASSES)
    ]).float()
    reached = torch.nn.functional.conv2d(
        others[None], disc.expand(sweep.CLASSES, 1, -1, -1), padding=width, groups=sweep.CLASSES
    )[0] > 0.5
    of_its_class = reached.gather(0, annotated.clamp(min=0)[None])[0]
    return of_its_class & (annotated >= 0)


def _at_width(name: str, width: int) -> str:
    return f"{name}, {width} px"


def sweep_widths(
    samples: Iterable[Sample],
    score: Callable[[np.ndarray], Mapping[str, torch.Tensor]],
    names: Sequence[str],
    device: str = "cpu",
    widths: Sequence[int] = WIDTHS,
) -> sweep.Sweep:
    """The shadow sweep of every model without the pixels near an edge, one row of counts
    per model and width. Each model runs once per patch."""
    grid = torch.as_tensor(sweep.BIASES, dtype=torch.float32, device=device)
    scenes, rois, counts = [], [], []
    for sample in samples:
        annotated = torch.from_numpy(sweep.annotated_classes(sample.annotation)).to(device)
        scored = [annotated.masked_fill(near_edge(annotated, w), -1) for w in widths]
        scores = score(sample.image)
        counts.append(np.stack([
            sweep.sweep_patch(scores[n], kept, grid) for n in names for kept in scored
        ]))
        scenes.append(sample.identifier)
        rois.append(sample.roi_id)
    if not counts:
        raise ValueError("no samples were scored")
    return sweep.Sweep(
        tuple(_at_width(n, w) for n in names for w in widths), tuple(scenes), tuple(rois),
        sweep.BIASES, np.stack(counts, axis=1),
    )


def split_widths(found: sweep.Sweep, widths: Sequence[int] = WIDTHS) -> dict[int, sweep.Sweep]:
    """One sweep per width, with the models under their own names."""
    out = {}
    for width in widths:
        ending = _at_width("", width)
        at = [i for i, name in enumerate(found.models) if name.endswith(ending)]
        out[width] = sweep.Sweep(
            tuple(found.models[i].removesuffix(ending) for i in at),
            found.scenes, found.rois, found.biases, found.counts[at],
        )
    return out


# ---- inference -------------------------------------------------------------------------


def paths(
    results_dir: Path, ending: str = "edges", splits: Sequence[str] = SPLITS
) -> dict[tuple[str, float, str], Path]:
    """Where each seed and each published version is saved."""

    def named(path: Path) -> Path:
        return path.with_name(f"{path.stem}-{ending}.npz")

    trained = {
        ("seed", seed, split): named(sweep_path(results_dir, EXPERIMENT, seed, split))
        for seed in boa_price.seeds() for split in splits
    }
    published = {
        ("version", version, split): named(boa_price.published_path(results_dir, version, split))
        for version in PUBLISHED_VERSIONS for split in splits
    }
    return published | trained


def pending(
    results_dir: Path, ending: str = "edges", splits: Sequence[str] = SPLITS
) -> list[Path]:
    """The sweeps still to be made. With none, neither the patches nor the GPU are needed."""
    return [path for path in paths(results_dir, ending, splits).values() if not path.exists()]


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(
    cache: LocalCache | None,
    tables: Mapping[str, pd.DataFrame] | None,
    store,
    results_dir: Path,
    device: str,
    fetch: Callable[[list[Path]], None] = lambda paths: None,
    saved: Callable[[list[Path]], None] = lambda paths: None,
    load: Callable[[int], Mapping[str, torch.nn.Module]] | None = None,
    scores: Callable[[float, str], Callable] = boa_price._published_scores,
    log: Log = print,
    ending: str = "edges",
    make: Callable[..., sweep.Sweep] = sweep_widths,
    splits: Sequence[str] = SPLITS,
) -> None:
    """Makes the sweeps that are missing. fetch receives the checkpoints of a seed before
    they are read, and saved each file just written, to send it to the shared folder. make
    turns the patches into a sweep, saved under a name with this ending."""
    load = load or (lambda seed: l1c13_eval.load_members(store, seed, device, EXPERIMENT))
    everything = paths(results_dir, ending, splits)
    for kind, one in dict.fromkeys((kind, one) for kind, one, _ in everything):
        missing = {
            split: everything[kind, one, split] for split in splits
            if not everything[kind, one, split].exists()
        }
        if not missing:
            continue
        if kind == "version":
            names, score = (published_name(one),), scores(one, device)
        else:
            wanted = l1c13_eval.checkpoint_names(one, EXPERIMENT).values()
            fetch([store.checkpoint_path(name) for name in wanted])
            members = load(one)
            names = (*members, *ENSEMBLES)
            score = sweep.member_scores(members, ENSEMBLES, device)
            del members
        for split, path in missing.items():
            make(cache.samples(split, tables[split]), score, names, device).save(path)
            saved([path])
            log(f"{kind} {one}, {split}: swept and saved")
        del score
        _free()


def load_sweeps(
    results_dir: Path, ending: str = "edges", widths: Sequence[int] = WIDTHS
) -> EdgeSweeps:
    """What run has saved, as {width: (networks trained here, published versions)}."""
    missing = [path.name for path in pending(results_dir, ending)]
    if missing:
        raise FileNotFoundError(f"sweeps are left to make: {missing}")
    found: EdgeSweeps = {width: ({}, {}) for width in widths}
    for (kind, one, split), path in paths(results_dir, ending).items():
        for width, at_width in split_widths(sweep.Sweep.load(path), widths).items():
            trained, published = found[width]
            if kind == "seed":
                trained["", one, split] = at_width
            else:
                published[one, split] = at_width
    return found


def check_against_saved(
    edges: EdgeSweeps, cloudsen12: Sweeps, published: PublishedSweeps, tolerance: float = 1e-3
) -> pd.DataFrame:
    """Width 0 against the sweeps of E13 and E16: the largest share of a patch counted
    otherwise, over every bias, and whether the validation picks the same bias. An error
    means that other weights, bands or patches were read."""
    trained_here, versions = edges[0]
    pairs = {f"13 bands, seed {seed}, {split}": (found, cloudsen12["", seed, split])
             for (_, seed, split), found in trained_here.items()}
    pairs |= {f"{library_label(version)}, {split}": (found, published[version, split])
              for (version, split), found in versions.items()}
    rows = {}
    for name, (found, before) in pairs.items():
        if found.scenes != before.scenes:
            raise AssertionError(f"{name}: the patches are not those of the saved sweep")
        gaps, same = [], True
        for model in found.models:
            ours, theirs = found.of(model), before.of(model)
            pixels = theirs[:, 0].sum(axis=(1, 2)).clip(min=1)
            gaps.append(float((np.abs(ours - theirs).max(axis=(1, 2, 3)) / pixels).max()))
            same &= not name.endswith("validation") or chosen([ours]) == chosen([theirs])
        rows[name] = {"largest gap (share of a patch)": max(gaps), "same bias": same}
    table = pd.DataFrame(rows).T
    if (table["largest gap (share of a patch)"] > tolerance).any() or not table["same bias"].all():
        raise AssertionError(f"width 0 differs from the saved sweeps:\n{table}")
    return table


# ---- the two scores without the edges --------------------------------------------------


def _patch_boa(counts: np.ndarray) -> np.ndarray:
    """[seed, patch] from [seed, patch, (tp, tn, fp, fn)]."""
    return sweep._boa(dict(zip(("tp", "tn", "fp", "fn"), np.moveaxis(counts, -1, 0))))


def _roi_weights(units: Sequence[str], draws: int, seed: int) -> np.ndarray:
    """How often each patch enters each draw of ROIs; the first row is the data as they
    are."""
    codes, names = pd.factorize(np.asarray(units))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(names), (draws, len(names)))
    of_roi = np.stack([np.ones(len(names)), *(
        np.bincount(pick, minlength=len(names)) for pick in picks
    )])
    return of_roi[:, codes].astype(np.float32)


def _over_seeds(values: Sequence[np.ndarray], seed: int) -> np.ndarray:
    """Mean of the seeds, [seed][draw] to [draw], with the seeds drawn again in each draw but
    the first. The same seed gives the same draws, so that differences are paired."""
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(values), (len(values[0]), len(values)))
    drawn[0] = np.arange(len(values))
    return np.take_along_axis(np.stack(values), drawn.T, axis=0).mean(axis=0)


def _interval(draws: np.ndarray) -> dict[str, float]:
    low, high = np.percentile(draws[1:], [2.5, 97.5])
    return {"diff": draws[0], "ci95 low": low, "ci95 high": high}


def _positions(edges: EdgeSweeps, width: int, bias: str) -> dict[str, list[int]]:
    source = edges[0 if bias == SAME else width]
    return {model: chosen(validation) for _, model, validation, _, _ in cases(*source)}


def table_scores(
    edges: EdgeSweeps,
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """What the bias changes in the median BOA of shadow and of the mask, in points, for
    each width, model and way to choose the bias on the validation.

    "without the edges" is the test: with its p-value, adjusted with Holm over the two
    scores of the eight models of a width. "all pixels, same patches" is the change of E22
    on the patches that still have a score, and "all pixels minus without the edges" is the
    difference of the two changes: what the edges add. "without" and "with" are the median
    BOA before and after the bias. The intervals resample the ROIs and the seeds, the same
    ones for every row of a model.
    """
    draws = draws or significance.INTERVAL_DRAWS
    zero = int(np.flatnonzero(sweep.BIASES == 0)[0])
    every = {model: (test, units) for _, model, _, test, units in cases(*edges[0])}
    weights = _roi_weights(next(iter(every.values()))[1], draws, seed)
    rows, tested = {}, {}
    for width in WIDTHS:
        for bias in (SAME, AGAIN) if width else (SAME,):
            positions = _positions(edges, width, bias)
            for _, model, _, test, units in cases(*edges[width]):
                still = [zero] * len(test)
                for score, read in READ.items():
                    moved_counts, still_counts = (
                        read(test, at) for at in (positions[model], still)
                    )
                    boa = {WITHOUT: (_patch_boa(still_counts), _patch_boa(moved_counts))}
                    kept = ~np.isnan(boa[WITHOUT][0][0])
                    if width:
                        boa[SAME_PATCHES] = tuple(
                            np.where(kept, _patch_boa(read(every[model][0], at)), np.nan)
                            for at in (still, positions[model])
                        )
                    drawn = {}
                    for name, both in boa.items():
                        before, after = (
                            _over_seeds([sweep.weighted_medians(b, weights) for b in one], seed)
                            for one in both
                        )
                        drawn[name] = after - before
                        rows[width, bias, model, SCORE_NAMES[score], name] = {
                            "patches": int(kept.sum()), "without": before[0], "with": after[0],
                            **_interval(drawn[name]),
                        }
                    if width:
                        rows[width, bias, model, SCORE_NAMES[score], EXPLAINED] = {
                            "patches": int(kept.sum()),
                            **_interval(drawn[SAME_PATCHES] - drawn[WITHOUT]),
                        }
                    tested[width, bias, model, SCORE_NAMES[score], WITHOUT] = sweep.swap_test(
                        moved_counts, still_counts, units
                    )["median BOA"]
    index = ["width", "bias", "model", "score", "pixels"]
    table = pd.DataFrame(rows).T.rename_axis(index)
    p = pd.Series(tested).rename_axis(index)
    table["p"] = p
    table["p holm"] = p.groupby(level=["width", "bias"]).transform(holm)
    apart = (table["ci95 low"] > 0) | (table["ci95 high"] < 0)
    supported = apart & (table["p holm"] < significance.LEVEL)
    table["supported"] = supported.astype(object).where(table["p"].notna())
    return table


def table_verdict(scores: pd.DataFrame) -> pd.DataFrame:
    """In how many of the eight models the shadow score still rises, the one of the mask
    still falls and the two still contradict each other, for each width and bias; and how
    many of each are supported."""
    found = scores.xs(WITHOUT, level="pixels")
    diff, supported = (
        found[name].unstack("score") for name in ("diff", "supported")
    )
    shadow, mask = SCORE_NAMES["shadow"], SCORE_NAMES["mask"]
    up, down = diff[shadow] > 0, diff[mask] < 0
    sure_up, sure_down = up & supported[shadow].eq(True), down & supported[mask].eq(True)
    table = pd.DataFrame({
        "shadow up": up, "supported up": sure_up, "mask down": down, "supported down": sure_down,
        "contradiction": up & down, "supported contradiction": sure_up & sure_down,
    })
    return table.groupby(level=["width", "bias"], sort=False).sum()


# ---- where the bias acts ---------------------------------------------------------------


def _amounts(test: Sequence[np.ndarray], positions: Sequence[int]) -> dict[str, np.ndarray]:
    """[seed, patch] pixels: those the bias takes from clear, by what they are, and all."""
    zero = int(np.flatnonzero(sweep.BIASES == 0)[0])
    found = {name: [] for name in ("clear lost", "contaminated recovered", "clear", "contaminated")}
    for counts, position in zip(test, positions, strict=True):
        change = (counts[:, zero, :, sweep.CLEAR] - counts[:, position, :, sweep.CLEAR]).astype(float)
        annotated = counts[:, zero].sum(axis=-1).astype(float)
        found["clear lost"].append(change[:, sweep.CLEAR])
        found["contaminated recovered"].append(change[:, sweep.CLEAR + 1 :].sum(axis=1))
        found["clear"].append(annotated[:, sweep.CLEAR])
        found["contaminated"].append(annotated[:, sweep.CLEAR + 1 :].sum(axis=1))
    return {name: np.stack(values) for name, values in found.items()}


def table_where(
    edges: EdgeSweeps, draws: int | None = None, seed: int = 0
) -> pd.DataFrame:
    """Share (%) of the pixels that lies within each width of an annotated edge: of the
    clear ones that the bias makes the mask remove, of the cloud and shadow that it
    recovers, and of all of each. Pixels of the whole test, mean of the seeds, with the bias
    chosen on all pixels."""
    draws = draws or significance.INTERVAL_DRAWS
    positions = _positions(edges, 0, SAME)
    everywhere = {}
    for _, model, _, test, units in cases(*edges[0]):
        everywhere[model] = _amounts(test, positions[model])
    weights = _roi_weights(units, draws, seed)
    rows = {}
    for width in WIDTHS[1:]:
        for _, model, _, test, _ in cases(*edges[width]):
            left = _amounts(test, positions[model])
            for name, whole in everywhere[model].items():
                share = _over_seeds([
                    100 * (weights @ (w - k)) / (weights @ w)
                    for w, k in zip(whole, left[name], strict=True)
                ], seed)
                rows[width, model, name] = {"metres": width * PIXEL, **_interval(share)}
    table = pd.DataFrame(rows).T.rename_axis(["width", "model", "quantity"])
    return table.rename(columns={"diff": "near an edge (%)"})


# ---- the figure ------------------------------------------------------------------------

STYLES = {
    SAME_PATCHES: ("o", "#9a9a9a", "All pixels, same patches"),
    WITHOUT: ("s", "#1c5cab", "Without the edges"),
}


def figure_change(scores: pd.DataFrame, score: str, width: int = MAIN_WIDTH) -> Figure:
    """What the bias changes in one of the two scores, model by model, with every pixel and
    without those near an edge. The bars are 95% intervals."""
    found = scores.xs((width, SAME, SCORE_NAMES[score]), level=("width", "bias", "score"))
    models = list(dict.fromkeys(found.index.get_level_values("model")))
    figure, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    ax.axvline(0, color="0.6", lw=0.8, zorder=0)
    for (pixels, (marker, color, label)), shift in zip(STYLES.items(), (0.15, -0.15), strict=True):
        rows = found.xs(pixels, level="pixels").loc[models]
        ax.errorbar(
            rows["diff"].astype(float), -np.arange(len(models)) + shift,
            xerr=[(rows["diff"] - rows["ci95 low"]).astype(float),
                  (rows["ci95 high"] - rows["diff"]).astype(float)],
            fmt=marker, color=color, mec="white", mew=0.5, ms=6, elinewidth=1.2, label=label,
        )
    ax.set_yticks(-np.arange(len(models)), models)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Change in the median BOA of the {SCORE_NAMES[score]} (points)")
    ax.set_title(f"Edges dropped: {width * PIXEL} m on each side", loc="left", fontsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    plt.close(figure)
    return figure
