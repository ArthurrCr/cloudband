"""Operating point of the 13-band models, with cross entropy and with Focal Tversky.

Question P2b of the article plan (docs/artigos/artigo-1-avaliacao-cloudsen12.md): does a
bias on the shadow score, chosen on the validation split, take a cross-entropy model to
the recall and precision of the Focal Tversky one? eval/operating_point.py explains the
sweep. No training: the 30 checkpoints of l1c13 and l1c13-ft are run once on the L1C
validation and test patches, and each seed's counts are saved as soon as it is done, so a
session that ends goes on from the next seed.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cloudband.eval import operating_point as sweep
from cloudband.pipelines import l1c13_eval
from cloudband.pipelines.l1c13_eval import (
    EXPERIMENT,
    FT_SUFFIX,
    LABELS,
    LOSS_EXPERIMENT,
    TRAINED,
)
from cloudband.pipelines.phase2_eval import ENSEMBLES, check_fast_reader
from cloudband.train.cache import LocalCache, bytes_per_sample
from cloudband.train.experiments import Experiment
from cloudband.train.protocol import PROTOCOL_REVISION

SPLITS = ("validation", "test")
LOSSES = {"": EXPERIMENT, FT_SUFFIX: LOSS_EXPERIMENT}
LOSS_COLORS = {"": "#1c5cab", FT_SUFFIX: "#a8431b"}
LOSS_NAMES = {"": "cross entropy", FT_SUFFIX: "Focal Tversky"}
SELECTED_BY = ("median BOA", "F1")

Log = Callable[[str], None]
Sweeps = dict[tuple[str, int, str], sweep.Sweep]


def load_tables() -> dict[str, pd.DataFrame]:
    """The L1C validation and test splits, after checking the split sizes."""
    from cloudband.datasets import cloudsen12 as dataset

    table = dataset.load_remote(dataset.REMOTE_L1C)
    differences = dataset.verify_split_sizes(table)
    if differences:
        raise ValueError(f"split sizes differ from the documented ones: {differences}")
    return {split: dataset.select(table, split=split) for split in SPLITS}


def build_cache(
    directory: Path, tables: Mapping[str, pd.DataFrame], workers: int = 32, log: Log = print
) -> LocalCache:
    """Every band of both splits, in the cache of the 13-band evaluation."""
    from cloudband.datasets.cloudsen12 import CROP_REVISION
    from cloudband.datasets.fast_read import FastReader

    reader = FastReader(bands=EXPERIMENT.reader_bands)
    checked = check_fast_reader(reader, tables, EXPERIMENT.reader_bands)
    log(f"fast reader matches GDAL on {checked} samples, {EXPERIMENT.band_count} bands")
    cache = LocalCache(Path(directory) / f"{EXPERIMENT.name}-crop{CROP_REVISION}")
    for split, table in tables.items():
        cache.build(
            split, table, read_sample=reader, workers=workers, bands_selected=True,
            sample_bytes=bytes_per_sample(EXPERIMENT.band_count),
        )
    return cache


def sweep_path(results_dir: Path, chosen: Experiment, seed: int, split: str) -> Path:
    from cloudband.datasets.cloudsen12 import CROP_REVISION

    name = f"{PROTOCOL_REVISION}-crop{CROP_REVISION}-{split}-{chosen.name}-seed{seed}.npz"
    return Path(results_dir) / "operating_point" / name


def run(
    cache: LocalCache,
    tables: Mapping[str, pd.DataFrame],
    store,
    results_dir: Path,
    device: str,
    fetch: Callable[[list[Path]], None] = lambda paths: None,
    saved: Callable[[list[Path]], None] = lambda paths: None,
    load: Callable[[int, Experiment], Mapping[str, torch.nn.Module]] | None = None,
    log: Log = print,
    experiments: Mapping[str, Experiment] = LOSSES,
) -> Sweeps:
    """The sweep of every seed, loss and split, keyed (loss suffix, seed, split).

    fetch receives the checkpoints a seed needs, before they are read; saved receives the
    files just written, to send them to the shared folder. A seed already saved is read
    back and needs neither. experiments holds the experiment of each loss suffix.
    """
    load = load or (lambda seed, chosen: l1c13_eval.load_members(store, seed, device, chosen))
    sweeps: Sweeps = {}
    for suffix, chosen in experiments.items():
        for seed in chosen.protocols()[0].seeds:
            paths = {split: sweep_path(results_dir, chosen, seed, split) for split in SPLITS}
            missing = [split for split, path in paths.items() if not path.exists()]
            if missing:
                names = l1c13_eval.checkpoint_names(seed, chosen).values()
                fetch([store.checkpoint_path(name) for name in names])
                members = load(seed, chosen)
                for split in missing:
                    samples = cache.samples(split, tables[split])
                    sweep.sweep_models(samples, members, ENSEMBLES, device).save(paths[split])
                saved([paths[split] for split in missing])
                del members
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                log(f"{chosen.name} seed {seed}: {' and '.join(missing)} swept and saved")
            for split, path in paths.items():
                sweeps[suffix, seed, split] = sweep.Sweep.load(path)
    return sweeps


def check_against_counts(sweeps: Sweeps, results_dir: Path, tolerance: float = 1e-4) -> float:
    """Largest share of a patch whose class differs between the sweep at bias 0 and the
    saved test counts of the evaluation. The two must agree, or the sweep read other
    checkpoints or other patches. GPU arithmetic may move a few tied pixels."""
    worst = 0.0
    for suffix, chosen in LOSSES.items():
        for seed in chosen.protocols()[0].seeds:
            path = l1c13_eval.seed_counts_path(results_dir, seed, chosen)
            counts = l1c13_eval.evaluation.load_counts(path)
            found = sweeps[suffix, seed, "test"]
            for model in found.models:
                rows = counts[counts["model"] == model]
                worst = max(worst, sweep.largest_gap(found, model, rows, "shadow"))
    if worst > tolerance:
        raise AssertionError(f"the sweep at bias 0 differs from the saved counts by {worst:.2%}")
    return worst


def _pairs(sweeps: Sweeps, model: str, suffix: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(validation, test) counts of each seed of one model and loss that sweeps holds."""
    seeds = sorted({seed for loss, seed, _ in sweeps if loss == suffix})
    return [
        tuple(sweeps[suffix, seed, split].of(model) for split in SPLITS) for seed in seeds
    ]


def _biases(sweeps: Sweeps) -> np.ndarray:
    return next(iter(sweeps.values())).biases


def table_matched_recall(sweeps: Sweeps) -> pd.DataFrame:
    """Cross entropy moved to the shadow recall of Focal Tversky, per network, on the test.

    Mean over the seeds, in %. Compare "cross entropy, moved" with "Focal Tversky": equal
    precision at equal recall means that the loss only moved the operating point.
    """
    names = {"base": "cross entropy", "base, moved": "cross entropy, moved",
             "target": "Focal Tversky"}
    tables = {}
    for model in TRAINED:
        table = sweep.matched_recall(
            _pairs(sweeps, model, ""), _pairs(sweeps, model, FT_SUFFIX), _biases(sweeps)
        )
        tables[LABELS[model]] = table.groupby(level="model").mean().rename(index=names)
    return pd.concat(tables, names=["network"])


def table_best_bias(sweeps: Sweeps) -> pd.DataFrame:
    """Every model at the bias that is best on the validation, read on the test (%).

    Once for each metric it can be chosen by, next to the model as trained. Ranking models
    each at its own best point compares the networks and not their thresholds.
    """
    biases, rows = _biases(sweeps), []
    for suffix in LOSSES:
        for model in TRAINED:
            for seed, (validation, test) in enumerate(_pairs(sweeps, model, suffix)):
                on_validation = sweep.curve(validation, biases)
                on_test = sweep.curve(test, biases)
                points = {"as trained": 0.0}
                points |= {f"best {m}": sweep.best_bias(on_validation, m) for m in SELECTED_BY}
                for point, bias in points.items():
                    rows.append({
                        "point": point, "model": LABELS[model + suffix], "seed": seed,
                        "bias": bias, **on_test.loc[bias],
                    })
    table = pd.DataFrame(rows)
    keys = ["point", "model"]
    return table.groupby(keys, sort=False).mean(numeric_only=True).drop(columns="seed")


COMMON_RECALL = 80.0


def _placed(
    sweeps: Sweeps, model: str, suffix: str, recall: float | str | None = None
) -> np.ndarray:
    """The test shadow counts of one model, per seed and patch, at a chosen point.

    recall: None leaves the model as trained; a number moves every seed to that recall on
    the validation; "Focal Tversky" moves it to the recall that the same seed of the same
    network has there when trained with that loss.
    """
    biases = _biases(sweeps)
    zero = int(np.flatnonzero(biases == 0)[0])
    pairs = _pairs(sweeps, model, suffix)
    others = _pairs(sweeps, model, FT_SUFFIX)
    positions = []
    for (validation, _), (other, _) in zip(pairs, others, strict=True):
        if recall is None:
            positions.append(zero)
            continue
        wanted = recall
        if recall == "Focal Tversky":
            wanted = sweep.curve(other, biases).loc[0.0, "recall"]
        bias = sweep.bias_for_recall(sweep.curve(validation, biases), wanted)
        positions.append(int(np.flatnonzero(biases == bias)[0]))
    return sweep.shadow_at([test for _, test in pairs], positions)


def _rois(sweeps: Sweeps) -> tuple[str, ...]:
    return next(s for (_, _, split), s in sweeps.items() if split == "test").rois


def table_loss_at_equal_recall(sweeps: Sweeps) -> pd.DataFrame:
    """Focal Tversky minus cross entropy, as trained and at the same shadow recall.

    What is left at equal recall is what the loss changed besides the operating point.
    """
    tables = {}
    for model in TRAINED:
        target = _placed(sweeps, model, FT_SUFFIX)
        for name, recall in (("as trained", None), ("equal recall", "Focal Tversky")):
            base = _placed(sweeps, model, "", recall)
            tables[LABELS[model], name] = sweep.contrast(
                [(1, target), (-1, base)], _rois(sweeps)
            )
    return pd.concat(tables, names=["network", "cross entropy"])


def table_architecture_at_equal_recall(
    sweeps: Sweeps, recall: float = COMMON_RECALL
) -> pd.DataFrame:
    """OCM minus Swin with each loss, and how much the loss changes it, both ways.

    A Focal Tversky model moves little under the bias, since its scores are almost all 0
    or 1, so its recall may stay short of the wanted one: read the recall row first.
    """
    tables = {}
    for name, wanted in (("as trained", None), (f"recall {recall:g}%", recall)):
        placed = {
            (model, suffix): _placed(sweeps, model, suffix, wanted)
            for model in ("ocm", "swin")
            for suffix in LOSSES
        }
        differences = {
            suffix: [(1, placed["ocm", suffix]), (-1, placed["swin", suffix])]
            for suffix in LOSSES
        }
        for suffix, terms in differences.items():
            tables[name, LOSS_NAMES[suffix]] = sweep.contrast(terms, _rois(sweeps))
        change = differences[FT_SUFFIX] + [(-sign, c) for sign, c in differences[""]]
        tables[name, "change with the loss"] = sweep.contrast(change, _rois(sweeps))
    return pd.concat(tables, names=["point", "OCM - Swin"])


def draw_curves(
    curves: Mapping[tuple[str, str], pd.DataFrame],
    recall_limits: tuple[float, float],
    precision_limits: tuple[float, float],
) -> Figure:
    """Shadow precision against recall along the bias, one panel per network, both losses.

    curves holds eval/operating_point.curve by (model, loss suffix); the marker is the
    model as trained.
    """
    figure, axes = plt.subplots(1, len(TRAINED), figsize=(17, 4.6), sharex=True, sharey=True)
    for ax, model in zip(axes, TRAINED, strict=True):
        for suffix, marker, style in (("", "o", "-"), (FT_SUFFIX, "s", "--")):
            curve = curves[model, suffix]
            ax.plot(curve["recall"], curve["precision"], style, color=LOSS_COLORS[suffix],
                    label=LOSS_NAMES[suffix])
            ax.plot(*curve.loc[0.0, ["recall", "precision"]], marker, ms=8,
                    color=LOSS_COLORS[suffix], mec="white")
        ax.set_title(LABELS[model], fontsize=10, loc="left")
        ax.set_xlabel("shadow recall (%)")
        ax.set_xlim(*recall_limits)
        ax.set_ylim(*precision_limits)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("shadow precision (%)")
    axes[0].legend(frameon=False, loc="lower left")
    figure.tight_layout()
    plt.close(figure)
    return figure


def figure_curves(sweeps: Sweeps) -> Figure:
    """draw_curves of the CloudSEN12+ test split, mean over the seeds at each bias."""
    biases, curves = _biases(sweeps), {}
    for model in TRAINED:
        for suffix in LOSSES:
            found = [sweep.curve(test, biases) for _, test in _pairs(sweeps, model, suffix)]
            curves[model, suffix] = sum(found) / len(found)
    return draw_curves(curves, recall_limits=(50, 100), precision_limits=(40, 100))


def draw_bias(
    curves: Mapping[str, pd.DataFrame],
    styles: Mapping[str, tuple[str, str]],
    experiment: str = "shadow",
) -> Figure:
    """Median BOA, F1 and precision (%) against the bias, one panel per metric and one line
    per curve; styles gives the color and the dash of each."""
    metrics = ("median BOA", "F1", "precision")
    figure, axes = plt.subplots(1, len(metrics), figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, metric in zip(axes, metrics, strict=True):
        for name, curve in curves.items():
            color, dash = styles[name]
            ax.plot(curve.index, curve[metric], linestyle=dash, color=color, label=name)
        ax.axvline(0, color="0.8", lw=0.8, zorder=0)
        ax.set_title(f"{experiment.capitalize()} {metric}", fontsize=10, loc="left")
        ax.set_xlabel(f"bias added to the {experiment} score")
        ax.set_ylim(0, 100)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("%")
    axes[0].legend(frameon=False, loc="lower left")
    figure.tight_layout()
    plt.close(figure)
    return figure
