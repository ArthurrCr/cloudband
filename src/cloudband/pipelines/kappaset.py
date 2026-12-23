"""External validation of the 13-band models on KappaSet, no training.

Item 1 of the article plan (docs/artigos/artigo-1-avaliacao-cloudsen12.md). On another
data set, with other annotators:

1. Does a constant bias on the shadow score still raise the median BOA while precision
   and F1 fall?
2. Does the bias chosen on the CloudSEN12+ validation split serve here?
3. What is left of OCM minus Swin, and of Focal Tversky minus cross entropy, at equal
   shadow recall?

The 30 checkpoints of l1c13 and l1c13-ft run once on every sub-tile and keep the counts of
eval/operating_point.py at every bias. The archive is read in shards straight from Zenodo
and each shard's counts are saved as soon as it is scored, so a session that ends goes on
from the next shard. Sub-tiles of products that CloudSEN12+ has in its training or
validation split are left out of the tables. OmniCloudMask 3.0 and 4.0 are not compared
here: they were trained on KappaSet.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cloudband.acquisition.remote_zip import Entry, Fetch, list_entries
from cloudband.datasets import kappaset
from cloudband.datasets.cloudsen12 import SCENE_COLUMN, Sample
from cloudband.datasets.kappaset import Tile
from cloudband.eval import operating_point as sweep
from cloudband.eval.experiments import EXPERIMENTS
from cloudband.pipelines import l1c13_eval, operating_point
from cloudband.pipelines.l1c13_eval import FT_SUFFIX, LABELS, TRAINED
from cloudband.pipelines.operating_point import COMMON_RECALL, LOSS_NAMES, LOSSES, Log, Sweeps

FOLDER = "kappaset"           # beside results/, so that no other notebook downloads it
SHARD_TILES = 128
REQUEST_TILES = 32
MINIMUM_CLOUD_BOA = 70.0
DEVELOPMENT_SPLITS = ("train", "validation")


# ---- the list of sub-tiles ---------------------------------------------------------


def listing(directory: Path, fetch: Fetch, size: int) -> list[Tile]:
    """The sub-tiles of the archive; the list is saved, since shards are cut from it."""
    path = Path(directory) / "listing.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame([vars(entry) for entry in list_entries(fetch, size)])
        partial = path.with_name(path.name + ".partial")
        table.to_csv(partial, index=False)
        partial.replace(path)
    return kappaset.tiles_of([Entry(**row) for row in pd.read_csv(path).to_dict("records")])


def development_products(table: pd.DataFrame) -> set[str]:
    """Products of the CloudSEN12+ patches that trained the models or chose their settings."""
    from cloudband.datasets import cloudsen12 as dataset

    chosen = [dataset.select(table, split=split) for split in DEVELOPMENT_SPLITS]
    return kappaset.cloudsen12_products(pd.concat(chosen)[SCENE_COLUMN])


def table_listing(tiles: Sequence[Tile], development: set[str]) -> pd.Series:
    """What the archive holds against what its page says, and the overlap with training."""
    products = {tile.product for tile in tiles}
    identified = {tile.product for tile in tiles if tile.identified}
    shared = products & development
    squares = {product.split("_")[0] for product in development}
    return pd.Series({
        "sub-tiles": len(tiles),
        "sub-tiles on the dataset page": kappaset.EXPECTED_TILES,
        "products": len(products),
        "products on the dataset page": kappaset.EXPECTED_PRODUCTS,
        "products named in the files": len(identified),
        "products also in CloudSEN12+ train or validation": len(shared),
        "sub-tiles of those products, left out": sum(t.product in shared for t in tiles),
        "products in a grid square of CloudSEN12+ train or validation": sum(
            product.split("_")[0] in squares for product in identified
        ),
    }, name="KappaSet")


# ---- scoring -----------------------------------------------------------------------


def member_name(model: str, suffix: str, seed: int) -> str:
    return f"{model}{suffix} seed{seed}"


def seeds() -> tuple[int, ...]:
    return tuple(next(iter(LOSSES.values())).protocols()[0].seeds)


def checkpoint_paths(store) -> list[Path]:
    """The 30 checkpoints."""
    return [
        store.checkpoint_path(name)
        for chosen in LOSSES.values()
        for seed in seeds()
        for name in l1c13_eval.checkpoint_names(seed, chosen).values()
    ]


def load_all(store, device: str) -> dict[str, torch.nn.Module]:
    """Every trained network of both losses and all seeds, keyed by member_name."""
    return {
        member_name(model, suffix, seed): network
        for suffix, chosen in LOSSES.items()
        for seed in seeds()
        for model, network in l1c13_eval.load_members(store, seed, device, chosen).items()
    }


def ensembles() -> dict[str, tuple[str, ...]]:
    """The OCM ensemble of each loss and seed."""
    return {
        member_name("ocm", suffix, seed): (
            member_name("regnety", suffix, seed), member_name("convnext", suffix, seed),
        )
        for suffix in LOSSES
        for seed in seeds()
    }


def shard_path(directory: Path, position: int) -> Path:
    return Path(directory) / "sweeps" / f"shard-{position:03d}.npz"


def _shards(tiles: Sequence[Tile]) -> list[Sequence[Tile]]:
    return [tiles[i : i + SHARD_TILES] for i in range(0, len(tiles), SHARD_TILES)]


def _read_ahead(
    shards: Mapping[int, Sequence[Tile]], read: Callable[[Sequence[Tile]], list[Sample]]
) -> Iterator[tuple[int, list[Sample]]]:
    """Each shard's samples, in order, with the next shard downloading meanwhile."""
    def submit(pool, tiles):
        blocks = [tiles[i : i + REQUEST_TILES] for i in range(0, len(tiles), REQUEST_TILES)]
        return [pool.submit(read, block) for block in blocks]

    positions = list(shards)
    with ThreadPoolExecutor(SHARD_TILES // REQUEST_TILES) as pool:
        waiting = submit(pool, shards[positions[0]])
        for index, position in enumerate(positions):
            current, waiting = waiting, None
            if index + 1 < len(positions):
                waiting = submit(pool, shards[positions[index + 1]])
            samples = [sample for block in current for sample in block.result()]
            del current
            yield position, samples


def _check_first(found: sweep.Sweep) -> None:
    """Stop when the models fail to see even clouds: bands or labels were read wrong."""
    zero = int(np.flatnonzero(found.biases == 0)[0])
    values = []
    for name in found.models:
        pooled = found.of(name)[:, zero].sum(axis=0, dtype=np.int64)
        values.append(float(sweep._boa(sweep.binary_counts(pooled, "cloud"))))
    middle = float(np.median(values))
    if not middle >= MINIMUM_CLOUD_BOA:
        raise RuntimeError(
            f"cloud BOA of the first shard is {middle:.1f}% (median of {len(values)} models), "
            f"under {MINIMUM_CLOUD_BOA:.0f}%: check the band order, the scale and the label "
            "codes before scoring the rest"
        )


def score(
    tiles: Sequence[Tile],
    directory: Path,
    read: Callable[[Sequence[Tile]], list[Sample]],
    load: Callable[[], Mapping[str, torch.nn.Module]],
    device: str,
    saved: Callable[[list[Path]], None] = lambda paths: None,
    log: Log = print,
) -> None:
    """Sweep every shard not yet saved. The networks load only if there is one."""
    shards = _shards(tiles)
    left = {
        position: shard for position, shard in enumerate(shards)
        if not shard_path(directory, position).exists()
    }
    log(f"{len(shards) - len(left)} of {len(shards)} shards already scored")
    if not left:
        return
    members = load()
    for position, samples in _read_ahead(left, read):
        found = sweep.sweep_models(samples, members, ensembles(), device)
        if position == next(iter(left)):
            _check_first(found)
        path = shard_path(directory, position)
        found.save(path)
        saved([path])
        log(f"shard {position + 1} of {len(shards)} scored and saved")


# ---- reading the counts back ---------------------------------------------------------


@dataclass(frozen=True)
class External:
    """The counts of every model on the sub-tiles that enter the tables."""

    counts: sweep.Sweep

    def of(self, model: str, suffix: str, seed: int) -> np.ndarray:
        """counts[sub-tile, bias, annotated, predicted]."""
        return self.counts.of(member_name(model, suffix, seed))

    @property
    def products(self) -> tuple[str, ...]:
        return self.counts.rois

    @property
    def biases(self) -> np.ndarray:
        return self.counts.biases


def load(tiles: Sequence[Tile], directory: Path, development: set[str]) -> External:
    """Every shard in one table, without the products CloudSEN12+ developed on."""
    kept = sum(tile.product not in development for tile in tiles)
    counts, scenes, products, start = None, [], [], 0
    for position, shard in enumerate(_shards(tiles)):
        found = sweep.Sweep.load(shard_path(directory, position))
        if found.scenes != tuple(tile.path for tile in shard):
            raise ValueError(f"{shard_path(directory, position)} holds other sub-tiles")
        if counts is None:
            models, biases = found.models, found.biases
            counts = np.empty((len(models), kept, *found.counts.shape[2:]), dtype=np.int32)
        if found.models != models:
            raise ValueError(f"{shard_path(directory, position)} holds other models")
        use = [i for i, tile in enumerate(shard) if tile.product not in development]
        counts[:, start : start + len(use)] = found.counts[:, use]
        start += len(use)
        scenes += [shard[i].path for i in use]
        products += [shard[i].product for i in use]
    return External(sweep.Sweep(models, tuple(scenes), tuple(products), biases, counts))


def cloudsen12_sweeps(results_dir: Path) -> Sweeps:
    """The saved sweeps of the CloudSEN12+ validation and test splits."""
    paths = {
        (suffix, seed, split): operating_point.sweep_path(results_dir, chosen, seed, split)
        for suffix, chosen in LOSSES.items()
        for seed in seeds()
        for split in operating_point.SPLITS
    }
    missing = [path.name for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"run operating_point_l1c13_molab.py first; missing {missing}")
    return {key: sweep.Sweep.load(path) for key, path in paths.items()}


# ---- tables --------------------------------------------------------------------------


def table_classes(external: External) -> pd.DataFrame:
    """Share of the scored pixels, and the sub-tiles that hold each class."""
    per_tile = external.counts.counts[0, :, 0].sum(axis=-1, dtype=np.int64)
    return pd.DataFrame({
        "% of pixels": 100 * per_tile.sum(axis=0) / per_tile.sum(),
        "sub-tiles with the class": (per_tile > 0).sum(axis=0),
    }, index=pd.Index(EXPERIMENTS, name="class"))


def _zero(external: External) -> int:
    return int(np.flatnonzero(external.biases == 0)[0])


def table_as_trained(external: External) -> pd.DataFrame:
    """Every model without a bias, per class: mean and standard deviation over the seeds (%)."""
    zero, rows = _zero(external), []
    for experiment in ("shadow", "cloud"):
        for suffix in LOSSES:
            for model in TRAINED:
                for seed in seeds():
                    counts = external.of(model, suffix, seed)[:, zero : zero + 1]
                    values = sweep.curve(counts, np.array([0.0]), experiment).loc[0.0]
                    rows.append({"class": experiment, "loss": LOSS_NAMES[suffix],
                                 "network": LABELS[model], **values})
    table = pd.DataFrame(rows).groupby(["class", "loss", "network"], sort=False)
    return table.agg(["mean", "std"])


def _chosen_biases(cloudsen12: Sweeps, model: str, suffix: str, seed: int) -> dict[str, float]:
    """The biases picked on the CloudSEN12+ validation split."""
    validation = cloudsen12[suffix, seed, "validation"]
    curve = sweep.curve(validation.of(model), validation.biases)
    return {
        "as trained": 0.0,
        **{f"best {metric} on CloudSEN12+": sweep.best_bias(curve, metric)
           for metric in operating_point.SELECTED_BY},
    }


def table_bias_transfer(external: External, cloudsen12: Sweeps) -> pd.DataFrame:
    """Shadow on KappaSet at the biases chosen on the CloudSEN12+ validation (%).

    The last two rows of each model give the best that any bias reaches here, chosen on
    KappaSet itself: a ceiling to compare with, not a result a user could have had.
    """
    rows = []
    for suffix in LOSSES:
        for model in TRAINED:
            for seed in seeds():
                here = sweep.curve(external.of(model, suffix, seed), external.biases)
                points = _chosen_biases(cloudsen12, model, suffix, seed)
                points |= {f"best {metric} on KappaSet": sweep.best_bias(here, metric)
                           for metric in operating_point.SELECTED_BY}
                rows += [
                    {"model": LABELS[model + suffix], "point": point, "bias": bias,
                     **here.loc[bias]}
                    for point, bias in points.items()
                ]
    return pd.DataFrame(rows).groupby(["model", "point"], sort=False).mean()


def _placed(
    external: External, model: str, suffix: str, recall: float | str | None
) -> np.ndarray:
    """Shadow counts per seed and sub-tile: as trained (None), at a shadow recall on
    KappaSet (a number), or at the recall that the same network and seed has here with
    Focal Tversky (its name). Fixing the recall uses the labels of this set, to compare
    models at one point; it is not a way to choose a bias."""
    positions = []
    for seed in seeds():
        if recall is None:
            positions.append(_zero(external))
            continue
        wanted = recall
        if recall == LOSS_NAMES[FT_SUFFIX]:
            target = sweep.curve(external.of(model, FT_SUFFIX, seed), external.biases)
            wanted = target.loc[0.0, "recall"]
        here = sweep.curve(external.of(model, suffix, seed), external.biases)
        bias = sweep.bias_for_recall(here, wanted)
        positions.append(int(np.flatnonzero(external.biases == bias)[0]))
    return sweep.shadow_at([external.of(model, suffix, s) for s in seeds()], positions)


def _contrast(external: External, terms) -> pd.DataFrame:
    table = sweep.contrast(terms, external.products)
    return table.rename(index={"BOA per ROI": "BOA per product"})


def table_loss_at_equal_recall(external: External) -> pd.DataFrame:
    """Focal Tversky minus cross entropy, in points, as trained and at equal recall."""
    tables = {}
    for model in TRAINED:
        target = _placed(external, model, FT_SUFFIX, None)
        for name, recall in (("as trained", None), ("equal recall", LOSS_NAMES[FT_SUFFIX])):
            base = _placed(external, model, "", recall)
            tables[LABELS[model], name] = _contrast(external, [(1, target), (-1, base)])
    return pd.concat(tables, names=["network", "cross entropy"])


def table_architecture_at_equal_recall(
    external: External, recall: float = COMMON_RECALL
) -> pd.DataFrame:
    """OCM minus Swin with each loss, and how much the loss changes it, in points."""
    tables = {}
    for name, wanted in (("as trained", None), (f"recall {recall:g}%", recall)):
        differences = {
            suffix: [(1, _placed(external, "ocm", suffix, wanted)),
                     (-1, _placed(external, "swin", suffix, wanted))]
            for suffix in LOSSES
        }
        for suffix, terms in differences.items():
            tables[name, LOSS_NAMES[suffix]] = _contrast(external, terms)
        change = differences[FT_SUFFIX] + [(-sign, c) for sign, c in differences[""]]
        tables[name, "change with the loss"] = _contrast(external, change)
    return pd.concat(tables, names=["point", "OCM - Swin"])


# ---- figures -------------------------------------------------------------------------


def _mean_curve(counts: Sequence[np.ndarray], biases: np.ndarray) -> pd.DataFrame:
    curves = [sweep.curve(c, biases) for c in counts]
    return sum(curves) / len(curves)


def figure_curves(external: External) -> Figure:
    """Shadow precision against recall along the bias on KappaSet, one panel per network."""
    curves = {
        (model, suffix): _mean_curve(
            [external.of(model, suffix, seed) for seed in seeds()], external.biases
        )
        for model in TRAINED for suffix in LOSSES
    }
    return operating_point.draw_curves(curves, recall_limits=(0, 100), precision_limits=(0, 100))


def figure_bias(external: External, cloudsen12: Sweeps, model: str = "ocm") -> Figure:
    """Median BOA, F1 and precision of the shadow against the bias, on both data sets.

    One cross-entropy model, mean over the seeds. If median BOA keeps rising where F1
    falls on both, rewarding too much shadow comes from the metric and not from one set.
    """
    curves = {
        "CloudSEN12+ test": _mean_curve(
            [cloudsen12["", seed, "test"].of(model) for seed in seeds()], external.biases
        ),
        "KappaSet": _mean_curve(
            [external.of(model, "", seed) for seed in seeds()], external.biases
        ),
    }
    styles = {"CloudSEN12+ test": ("#1c5cab", "-"), "KappaSet": ("#a8431b", "--")}
    metrics = ("median BOA", "F1", "precision")
    figure, axes = plt.subplots(1, len(metrics), figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, metric in zip(axes, metrics, strict=True):
        for name, curve in curves.items():
            color, style = styles[name]
            ax.plot(curve.index, curve[metric], style, color=color, label=name)
        ax.axvline(0, color="0.8", lw=0.8, zorder=0)
        ax.set_title(f"Shadow {metric}", fontsize=10, loc="left")
        ax.set_xlabel("bias added to the shadow score")
        ax.set_ylim(0, 100)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("%")
    axes[0].legend(frameon=False, loc="lower left")
    figure.tight_layout()
    plt.close(figure)
    return figure
