"""Do the conclusions of article 1 survive twice the training epochs?

Item 2 of the article plan (docs/artigos/artigo-1-avaliacao-cloudsen12.md). In every run
with Focal Tversky the best epoch fell at the end of the budget, so the models may be
undertrained. Six runs answer it: the two OCM networks and Swin + UPerNet, with each loss,
13 bands, seed 0, with 30 + 30 epochs in place of 15 + 15. Everything else is the run it is
compared with: data, augmentations, batch and the learning rate that the search of that
network and loss chose. The search is not made again, so the rate is the best one for the
short budget, not necessarily for the long one.

The schedule is stretched, not repeated: 60 epochs are one warm-up and one decay, as 30
were. This is therefore a new run and not the old one continued.

One seed shows whether a conclusion is fragile, and not how much the seeds vary: compare the
long run with the short run of the same seed, and both with the five seeds of the article.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cloudband.pipelines import l1c13_eval, operating_point
from cloudband.pipelines.l1c13_eval import LABELS
from cloudband.pipelines.operating_point import (
    LOSS_NAMES,
    LOSSES,
    SPLITS,
    Log,
    Sweeps,
    sweep_path,
)
from cloudband.train.experiments import Experiment
from cloudband.train.phase2 import train_if_missing
from cloudband.train.protocol import (
    FULL_FROZEN_EPOCHS,
    FULL_UNFROZEN_EPOCHS,
    TrainProtocol,
)
from cloudband.train.schedule import Network, phase2_networks

FACTOR = 2
SEED = 0
SUFFIX = "-x2"
SHORT, LONG, ARTICLE = "30 epochs, seed 0", "60 epochs, seed 0", "30 epochs, 5 seeds"
NETWORKS = ("regnety", "convnext", "swin")
# 70 minutes in all, past the hour after which an abandoned lock can be taken over.
BUSY_WAIT_SECONDS = 600
BUSY_WAITS = 7
SAME_PACKAGES = ("fastai", "torch")
BUDGET_COLORS = {SHORT: "#5f9ed1", LONG: "#a8431b"}


def doubled(chosen: Experiment) -> Experiment:
    """The experiment with twice the epochs and one seed, under names of its own."""

    def longer(build: Callable[[float], TrainProtocol]) -> Callable[[float], TrainProtocol]:
        def protocol(learning_rate: float) -> TrainProtocol:
            base = build(learning_rate)
            return replace(
                base,
                run_id=base.run_id.replace("-cs12-", f"{SUFFIX}-cs12-"),
                frozen_epochs=FACTOR * FULL_FROZEN_EPOCHS,
                unfrozen_epochs=FACTOR * FULL_UNFROZEN_EPOCHS,
                seeds=(SEED,),
            )

        return protocol

    return replace(
        chosen,
        name=f"{chosen.name}{SUFFIX}",
        description=f"{chosen.description}, twice the epochs",
        ocm=longer(chosen.ocm),
        swin=longer(chosen.swin),
    )


DOUBLED = {suffix: doubled(chosen) for suffix, chosen in LOSSES.items()}


# ---- what is left to do --------------------------------------------------------------


def restored_at_start(relative: str) -> bool:
    """Results of every run, and progress and checkpoints of the long runs only."""
    return l1c13_eval.restored_at_start(relative) or f"{SUFFIX}-cs12-" in relative


def run_names() -> list[str]:
    return [
        name
        for chosen in DOUBLED.values()
        for name in l1c13_eval.checkpoint_names(SEED, chosen).values()
    ]


def pending_runs(store) -> list[str]:
    return [name for name in run_names() if not store.is_done(name)]


def pending_sweeps(results_dir: Path) -> list[Path]:
    paths = [
        sweep_path(results_dir, chosen, SEED, split)
        for chosen in DOUBLED.values()
        for split in SPLITS
    ]
    return [path for path in paths if not path.exists()]


# ---- training ------------------------------------------------------------------------


def check_versions(store, installed: Mapping[str, str] | None = None) -> dict[str, str]:
    """Refuse a fastai or a torch other than the one that trained the short runs.

    The epochs must be the only difference between a long run and its short run, and each
    short run recorded its versions.
    """
    from cloudband.train.manifest import package_versions

    installed = package_versions() if installed is None else installed
    wanted: dict[str, str] = {}
    for chosen in LOSSES.values():
        for name in l1c13_eval.checkpoint_names(SEED, chosen).values():
            recorded = json.loads(store.manifest_path(name).read_text())["package_versions"]
            for package in SAME_PACKAGES:
                version = recorded[package].split("+")[0]
                if wanted.setdefault(package, version) != version:
                    raise RuntimeError(f"the short runs used more than one {package}: {name}")
    found = {package: installed.get(package, "none").split("+")[0] for package in SAME_PACKAGES}
    if found != wanted:
        raise RuntimeError(
            f"this session has {found} and the runs to compare with used {wanted}. Close this "
            "copy of the notebook and open it again from its GitHub link: the notebook lists "
            "the right versions, and they are installed when the session starts."
        )
    return wanted


def build_training_cache(
    work_dir: Path, tables: Mapping[str, pd.DataFrame], workers: int = 32, log: Log = print
):
    """Every band of the training and validation patches on the session disk.

    Compressed when plain files would not leave room for the test patches too.
    """
    from cloudband.datasets.cloudsen12 import EXPECTED_SPLIT_SIZES
    from cloudband.datasets.fast_read import FastReader
    from cloudband.pipelines.phase2_eval import check_fast_reader
    from cloudband.train.cache import LocalCache, measured_sample_bytes

    chosen = LOSSES[""]
    directory = Path(work_dir) / chosen.cache_dir_name
    directory.mkdir(parents=True, exist_ok=True)
    reader = FastReader(bands=chosen.reader_bands)
    checked = check_fast_reader(reader, tables, chosen.reader_bands)
    log(f"fast reader matches GDAL on {checked} samples, {chosen.band_count} bands")
    train, validation = tables["train"], tables["validation"]
    probe = [reader(train, i) for i in (0, len(train) // 2, len(train) - 1)]
    plain, small = (
        measured_sample_bytes(probe, bands_selected=True, compress=c) for c in (False, True)
    )
    count, done = len(train) + len(validation), sum(1 for _ in directory.rglob("*.npz"))
    evaluated = len(validation) + EXPECTED_SPLIT_SIZES["test"]
    free = shutil.disk_usage(directory).free
    compress = free < 1.05 * (max(count - done, 0) + evaluated) * plain
    log(
        f"{count} patches, {done} already copied, {free / 1e9:.0f} GB free: "
        f"{'compressed' if compress else 'plain'} files"
    )
    cache = LocalCache(directory)
    for split, table in (("train", train), ("validation", validation)):
        cache.build(
            split, table, read_sample=reader, workers=workers, bands_selected=True,
            sample_bytes=small if compress else plain, compress=compress,
        )
    return cache


def build_loaders(store, cache, tables: Mapping[str, pd.DataFrame], num_workers: int = 3):
    """The OCM and Swin dataloaders, with the micro-batch that the short runs used."""
    from cloudband.models.ocm import PAPER_BACKBONES, build_unet
    from cloudband.models.swin_upernet import build_swin_upernet
    from cloudband.train.data import build_dataloaders
    from cloudband.train.smoke import probe_micro_batch_size

    check_versions(store)
    chosen = LOSSES[""]
    sizes = store.load_setting(chosen.micro_batch_setting)
    if sizes is None:
        raise FileNotFoundError(
            f"the setting {chosen.micro_batch_setting} is not in the shared folder: it comes "
            "from train_l1c13_molab.py"
        )
    ocm_protocol, swin_protocol = chosen.protocols()
    bands = chosen.band_count
    for backbone in PAPER_BACKBONES:
        probe_micro_batch_size(
            lambda backbone=backbone: build_unet(backbone, in_chans=bands),
            ocm_protocol, (sizes["ocm"],),
        )
    probe_micro_batch_size(
        lambda: build_swin_upernet(in_chans=bands), swin_protocol, (sizes["swin"],)
    )

    def loaders(size: int, protocol: TrainProtocol):
        return build_dataloaders(
            train_table=tables["train"],
            valid_table=tables["validation"],
            micro_batch_size=size,
            num_workers=num_workers,
            read_sample=cache.reader("train", tables["train"]),
            valid_read_sample=cache.reader("validation", tables["validation"]),
            bands_selected=True,
            augmentation=protocol.augmentation if protocol.augment else None,
        )

    return loaders(sizes["ocm"], ocm_protocol), loaders(sizes["swin"], swin_protocol)


def networks(ocm_dls, swin_dls, pretrained: bool = True) -> list[tuple[Network, Network]]:
    """(short, long) of each network, cross entropy first: the short one has the search."""
    pairs = []
    for suffix, chosen in LOSSES.items():
        short = phase2_networks(*chosen.protocols(), ocm_dls, swin_dls, pretrained)
        long = phase2_networks(*DOUBLED[suffix].protocols(), ocm_dls, swin_dls, pretrained)
        pairs += zip(short, long, strict=True)
    return pairs


def train(
    pairs: list[tuple[Network, Network]],
    store,
    break_locks: bool = False,
    log: Log = print,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, str]:
    """Train every long run that is missing, at the learning rate of its short run.

    Each epoch is saved, so a session that ends loses at most one. A run that another
    session holds is "busy": it is left for a later pass. The lock of a session that is gone
    expires within the hour, so with only busy runs left this waits a little longer than that
    and tries again, and then leaves them to the session that is training them.
    """
    from cloudband.train.loop import checkpoint_name

    outcome: dict[str, str] = {}
    waited = 0
    while True:
        trained = False
        for short, long in pairs:
            search = store.load_search(short.search_protocol)
            if search is None:
                raise FileNotFoundError(
                    f"no learning-rate search saved for {short.search_protocol.run_id}"
                )
            protocol = replace(long.base_protocol, learning_rate=search.winner().learning_rate)
            name = checkpoint_name(protocol, SEED, long.suffix)
            if outcome.get(name, "busy") != "busy":
                continue
            log(f"{name}: learning rate {protocol.learning_rate:g}")
            outcome[name] = train_if_missing(
                long.dls, protocol, search, SEED, long.builder, store,
                checkpoint_suffix=long.suffix, break_locks=break_locks,
            )
            trained |= outcome[name] == "trained"
            log(f"   {outcome[name]}")
        waited = 0 if trained else waited + 1
        if "busy" not in outcome.values() or waited > BUSY_WAITS:
            return outcome
        if not trained:
            log(f"only runs held by another session are left; looking again in "
                f"{BUSY_WAIT_SECONDS // 60} min")
            sleep(BUSY_WAIT_SECONDS)


# ---- validation loss -----------------------------------------------------------------


def _config(store, chosen: Experiment, network: str) -> dict:
    name = l1c13_eval.checkpoint_names(SEED, chosen)[network]
    return json.loads(store.manifest_path(name).read_text())["config"]


def _kept_epoch(config: dict) -> int:
    """The epoch of the saved checkpoint, from 1: the best of the second phase (D20.6)."""
    losses, first = config["valid_loss_history"], config["frozen_epochs"]
    return min(range(first, len(losses)), key=losses.__getitem__) + 1


def table_convergence(store) -> pd.DataFrame:
    """Seed 0 with each budget: the epoch kept, its validation loss, and whether it is one
    of the last three. The loss is the one trained with, so read it within a loss."""
    rows = []
    for suffix in LOSSES:
        for network in NETWORKS:
            for budget, chosen in ((SHORT, LOSSES[suffix]), (LONG, DOUBLED[suffix])):
                config = _config(store, chosen, network)
                epochs, kept = len(config["valid_loss_history"]), _kept_epoch(config)
                rows.append({
                    "loss": LOSS_NAMES[suffix], "network": LABELS[network], "budget": budget,
                    "learning rate": config["learning_rate"], "epochs": epochs,
                    "epoch kept": kept,
                    "validation loss": config["valid_loss_history"][kept - 1],
                    "kept in the last 3": kept > epochs - 3,
                })
    return pd.DataFrame(rows).set_index(["loss", "network", "budget"])


def figure_convergence(store) -> Figure:
    """Validation loss by epoch of the short and the long run, seed 0; the dot is the epoch
    kept. One row per loss, and the first five epochs may leave the panel."""
    figure, axes = plt.subplots(
        len(LOSSES), len(NETWORKS), figsize=(13, 6.4), sharex=True, sharey="row"
    )
    for row, suffix in zip(axes, LOSSES, strict=True):
        shown = []
        for ax, network in zip(row, NETWORKS, strict=True):
            for budget, chosen in ((SHORT, LOSSES[suffix]), (LONG, DOUBLED[suffix])):
                config = _config(store, chosen, network)
                losses, kept = config["valid_loss_history"], _kept_epoch(config)
                shown += losses[5:]
                ax.plot(range(1, len(losses) + 1), losses, color=BUDGET_COLORS[budget],
                        lw=1.5, ls="-" if budget == LONG else "--", label=budget)
                ax.plot(kept, losses[kept - 1], "o", ms=7, color=BUDGET_COLORS[budget],
                        mec="white")
            ax.set_title(f"{LABELS[network]}, {LOSS_NAMES[suffix]}", fontsize=10, loc="left")
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
        margin = 0.06 * (max(shown) - min(shown))
        row[0].set_ylim(min(shown) - margin, max(shown) + margin)
        row[0].set_ylabel("validation loss")
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    axes[0][0].legend(frameon=False)
    figure.tight_layout()
    plt.close(figure)
    return figure


# ---- the conclusions, with each budget -----------------------------------------------


def by_budget(article: Sweeps, long: Sweeps) -> dict[str, Sweeps]:
    """The sweeps of seed 0 with each budget, and the five seeds of the article."""
    short = {key: value for key, value in article.items() if key[1] == SEED}
    return {SHORT: short, LONG: long, ARTICLE: article}


def _each(
    budgets: Mapping[str, Sweeps], table: Callable[[Sweeps], pd.DataFrame]
) -> pd.DataFrame:
    return pd.concat({name: table(sweeps) for name, sweeps in budgets.items()}, names=["budget"])


def table_bias(budgets: Mapping[str, Sweeps]) -> pd.DataFrame:
    """Shadow as trained and what the bias of best median BOA adds to it, on the test."""

    def gain(sweeps: Sweeps) -> pd.DataFrame:
        table = operating_point.table_best_bias(sweeps)
        trained = table.xs("as trained", level="point")
        moved = table.xs("best median BOA", level="point")
        columns = ["recall", "precision", "F1", "median BOA"]
        change = (moved - trained)[columns].add_prefix("change in ")
        return trained[columns].join(moved["bias"]).join(change)

    return _each(budgets, gain).swaplevel().sort_index(level="model", sort_remaining=False)


def table_loss(budgets: Mapping[str, Sweeps]) -> pd.DataFrame:
    """Focal Tversky minus cross entropy, as trained and at equal recall, by budget."""
    return _each(budgets, operating_point.table_loss_at_equal_recall)


def table_architecture(budgets: Mapping[str, Sweeps]) -> pd.DataFrame:
    """OCM minus Swin, as trained and at 80% of recall, by budget."""
    return _each(budgets, operating_point.table_architecture_at_equal_recall)


def table_verdict(loss: pd.DataFrame, architecture: pd.DataFrame, bias: pd.DataFrame) -> pd.DataFrame:
    """The numbers the article leans on, one row per conclusion and one column per budget.

    They are read from the three tables above. With one seed the interval resamples the
    ROIs only.
    """

    def cell(row: pd.Series) -> str:
        return f"{row['diff']:+.2f} [{row['ci95 low']:.2f}; {row['ci95 high']:.2f}]"

    ocm = LABELS["ocm"]
    rows = {}
    for budget in (SHORT, LONG, ARTICLE):
        moved = bias.loc[(ocm, budget)]
        rows[budget] = {
            "OCM, cross entropy: median BOA gained with the bias":
                f"{moved['change in median BOA']:+.2f}",
            "OCM, cross entropy: precision lost with the bias":
                f"{moved['change in precision']:+.2f}",
            "OCM - Swin, same recall: BOA per ROI":
                cell(architecture.loc[(budget, "recall 80%", LOSS_NAMES[""], "BOA per ROI")]),
            "OCM - Swin, same recall: precision":
                cell(architecture.loc[(budget, "recall 80%", LOSS_NAMES[""], "precision")]),
            "Focal Tversky - cross entropy (OCM), same recall: precision":
                cell(loss.loc[(budget, ocm, "equal recall", "precision")]),
            "Focal Tversky - cross entropy (OCM), same recall: median BOA":
                cell(loss.loc[(budget, ocm, "equal recall", "median BOA")]),
        }
    return pd.DataFrame(rows).rename_axis("conclusion")
