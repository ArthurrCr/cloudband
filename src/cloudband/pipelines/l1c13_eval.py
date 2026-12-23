"""Test evaluation of the 13-band experiment, as its evaluation notebook runs it.

The 13-band models (experiment l1c13, DIVERGENCES D18) are scored on the L1C test
split, the only level that has all 13 bands. Their confusion counts are saved next to
those of the R-G-NIR models and of the published OmniCloudMask versions, which were
scored by the phase 2 evaluation and are only read here. Every table and figure comes
from the counts, so a second run reads them instead of scoring again.

Two comparisons, read differently:

- OCM against Swin, both at 13 bands: the controlled comparison of the experiment,
  same patches, same protocol, same first-layer adaptation.
- 13 bands against R-G-NIR, per architecture: informative only (LIMITATIONS L2). The
  R-G-NIR models also trained on L2A, with the old crop (L1), and without the
  adapted first layer, so the difference is not the effect of the bands alone.

In the counts, the 13-band models keep the phase 2 names (regnety, convnext, ocm,
swin), so the phase 2 report applies unchanged; the R-G-NIR models are renamed with
the suffix " rgn".

The loss experiment (l1c13-ft, DIVERGENCES D21), the same three networks trained with
the Focal Tversky loss, joins once all its seeds are trained, renamed with the suffix
" ft". Its comparisons with the cross-entropy models of the same network are the effect
of the loss alone: same input, protocol and seeds, learning rate searched for each.
"""

from __future__ import annotations

import gc
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from cloudband.eval import phase2 as evaluation
from cloudband.eval import plots, robustness
from cloudband.eval.plots import EXPERIMENT_ORDER
from cloudband.pipelines import phase0
from cloudband.pipelines.phase2_eval import (
    ENSEMBLES,
    PUBLISHED,
    PUBLISHED_VERSIONS,
    SHARE_CLASSES,
    VERSUS_SWIN,
    _in_points,
    _library_versions,
    check_fast_reader,
    counts_path,
    library_label,
    published_name,
)
from cloudband.train.cache import LocalCache, bytes_per_sample
from cloudband.train.experiments import Experiment, experiment
from cloudband.train.loop import checkpoint_name
from cloudband.train.protocol import PROTOCOL_REVISION

EXPERIMENT = experiment("l1c13")
LOSS_EXPERIMENT = experiment("l1c13-ft")
SPLIT = "test"  # the L1C test split
TRAINED = ("regnety", "convnext", "ocm", "swin")
RGN_SUFFIX = " rgn"
RGN = tuple(f"{model}{RGN_SUFFIX}" for model in TRAINED)
FT_SUFFIX = " ft"
FT = tuple(f"{model}{FT_SUFFIX}" for model in TRAINED)

LABELS = {
    "regnety": "regnety 13 bands",
    "convnext": "convnext 13 bands",
    "ocm": "OCM 13 bands (ensemble)",
    "swin": "Swin-T + UPerNet 13 bands",
    "regnety rgn": "regnety R-G-NIR",
    "convnext rgn": "convnext R-G-NIR",
    "ocm rgn": "OCM R-G-NIR (ensemble)",
    "swin rgn": "Swin-T + UPerNet R-G-NIR",
    "regnety ft": "regnety 13 bands, Focal Tversky",
    "convnext ft": "convnext 13 bands, Focal Tversky",
    "ocm ft": "OCM 13 bands (ensemble), Focal Tversky",
    "swin ft": "Swin-T + UPerNet 13 bands, Focal Tversky",
    **{published_name(v): library_label(v) for v in PUBLISHED_VERSIONS},
}
# Same families as phase 2 (OCM blue, Swin orange); R-G-NIR is the lighter step and
# Focal Tversky the darker one.
COLORS = {
    "regnety": "#5598e7",
    "convnext": "#5598e7",
    "ocm": "#1c5cab",
    "swin": plots.SWIN_COLOR,
    "regnety rgn": "#a9cbf4",
    "convnext rgn": "#a9cbf4",
    "ocm rgn": "#86b6ef",
    "swin rgn": "#f5a582",
    "regnety ft": "#2c62a8",
    "convnext ft": "#2c62a8",
    "ocm ft": "#0b3366",
    "swin ft": "#a8431b",
    # the grays of the phase 2 figures, light to dark from 1.0 to 4.0
    **{name: plots.PUBLISHED_RAMP[i] for i, name in enumerate(PUBLISHED)},
}
# Bars of the share figures: the four published versions, then each architecture at
# R-G-NIR and at 13 bands, side by side.
SHARE_MODELS = (*PUBLISHED, "ocm rgn", "ocm", "swin rgn", "swin")
SHARE_MODELS_WITH_FT = (*SHARE_MODELS, "ocm ft", "swin ft")

BANDS_VS_RGN = (
    "OCM 13 bands vs OCM R-G-NIR, per ROI",
    "Swin 13 bands vs Swin R-G-NIR, per ROI",
)
# The loss experiment: each network with Focal Tversky minus the same network with cross
# entropy, then OCM minus Swin when both train with Focal Tversky.
LOSS_VS = (
    ("OCM Focal Tversky vs OCM cross entropy, per ROI", "ocm ft", "ocm"),
    ("regnety Focal Tversky vs regnety cross entropy, per ROI", "regnety ft", "regnety"),
    ("convnext Focal Tversky vs convnext cross entropy, per ROI", "convnext ft", "convnext"),
    ("Swin Focal Tversky vs Swin cross entropy, per ROI", "swin ft", "swin"),
    ("OCM vs Swin with Focal Tversky, per ROI", "ocm ft", "swin ft"),
)

Log = Callable[[str], None]


# ---- trained runs ---------------------------------------------------------------


def _backbones() -> tuple[str, str]:
    from cloudband.models.ocm import PAPER_BACKBONES

    regnety, convnext = PAPER_BACKBONES
    return regnety, convnext


def checkpoint_names(seed: int, chosen: Experiment = EXPERIMENT) -> dict[str, str]:
    """The checkpoint of each 13-band network of one seed."""
    ocm_protocol, swin_protocol = chosen.protocols()
    regnety, convnext = _backbones()
    return {
        "regnety": checkpoint_name(ocm_protocol, seed, regnety),
        "convnext": checkpoint_name(ocm_protocol, seed, convnext),
        "swin": checkpoint_name(swin_protocol, seed),
    }


def seeds_ready(store, chosen: Experiment = EXPERIMENT) -> list[int]:
    """Seeds whose three 13-band networks have all finished training."""
    ocm_protocol, _ = chosen.protocols()
    return [
        seed
        for seed in ocm_protocol.seeds
        if all(store.is_done(name) for name in checkpoint_names(seed, chosen).values())
    ]


def load_members(
    store, seed: int, device: str, chosen: Experiment = EXPERIMENT
) -> dict[str, torch.nn.Module]:
    """The two OCM backbones and Swin of one seed, built for 13 input bands."""
    from cloudband.models.ocm import build_unet
    from cloudband.models.swin_upernet import build_swin_upernet
    from cloudband.train.store import load_model_from_checkpoint

    regnety, convnext = _backbones()
    bands = chosen.band_count
    builders = {
        "regnety": lambda: build_unet(regnety, pretrained=False, in_chans=bands),
        "convnext": lambda: build_unet(convnext, pretrained=False, in_chans=bands),
        "swin": lambda: build_swin_upernet(pretrained=False, in_chans=bands),
    }
    return {
        model: load_model_from_checkpoint(builders[model], store.checkpoint_path(name), device)
        for model, name in checkpoint_names(seed, chosen).items()
    }


def seed_counts_path(results_dir: Path, seed: int, chosen: Experiment = EXPERIMENT) -> Path:
    return counts_path(results_dir, SPLIT, f"{chosen.name}-seed{seed}")


def _scored_or_ready(
    store, results_dir: Path, chosen: Experiment = EXPERIMENT
) -> list[int]:
    """Seeds whose counts are saved, or whose three networks have finished training."""
    ocm_protocol, _ = chosen.protocols()
    trained = set(seeds_ready(store, chosen))
    return [
        seed
        for seed in ocm_protocol.seeds
        if seed_counts_path(results_dir, seed, chosen).exists() or seed in trained
    ]


# ---- what the evaluation needs from the shared folder ---------------------------


def restored_at_start(relative: str) -> bool:
    """The files of the shared folder downloaded when the evaluation starts.

    results/ without progress/: counts, manifests and reports, all small. The epoch
    states of progress/ are not used, and of checkpoints/ only those still to be scored
    are downloaded afterwards (checkpoints_to_fetch), instead of every run ever trained.
    """
    return relative.startswith("results/") and not relative.startswith("results/progress/")


def checkpoints_to_fetch(store, results_dir: Path) -> list[Path]:
    """The checkpoints of the finished seeds whose counts are not saved, of both the
    cross-entropy and the Focal Tversky experiment.

    A run is finished when its manifest is in results/, which restored_at_start brings.
    """

    def finished(name: str) -> bool:
        return store.manifest_path(name).exists()

    names = []
    for chosen in (EXPERIMENT, LOSS_EXPERIMENT):
        ocm_protocol, _ = chosen.protocols()
        for seed in ocm_protocol.seeds:
            members = list(checkpoint_names(seed, chosen).values())
            if not seed_counts_path(results_dir, seed, chosen).exists() and all(
                map(finished, members)
            ):
                names += members
    return [store.checkpoint_path(name) for name in names]


# ---- test data ------------------------------------------------------------------


def load_test_table() -> pd.DataFrame:
    """The L1C test split, after checking the split sizes."""
    from cloudband.datasets import cloudsen12 as dataset

    return phase0.load_test_split(dataset.REMOTE_L1C)


def build_test_cache(
    directory: Path, table: pd.DataFrame, workers: int = 32, log: Log = print
) -> LocalCache:
    """Every band of every L1C test patch, after checking the reader against GDAL."""
    from cloudband.datasets.cloudsen12 import CROP_REVISION
    from cloudband.datasets.fast_read import FastReader

    reader = FastReader(bands=EXPERIMENT.reader_bands)
    checked = check_fast_reader(reader, {SPLIT: table}, EXPERIMENT.reader_bands)
    log(f"fast reader matches GDAL on {checked} samples, {EXPERIMENT.band_count} bands")
    cache = LocalCache(Path(directory) / f"{EXPERIMENT.name}-crop{CROP_REVISION}")
    cache.build(
        SPLIT, table, read_sample=reader, workers=workers, bands_selected=True,
        sample_bytes=bytes_per_sample(EXPERIMENT.band_count),
    )
    return cache


# ---- counts ---------------------------------------------------------------------


def score_trained(
    cache: LocalCache,
    table: pd.DataFrame,
    store,
    results_dir: Path,
    device: str,
    load: Callable[[int], Mapping[str, torch.nn.Module]] | None = None,
    log: Log = print,
    chosen: Experiment = EXPERIMENT,
) -> dict[int, pd.DataFrame]:
    """Counts of every finished seed of an experiment on the L1C test; models load only
    if needed.

    A seed whose counts are saved is read back, with or without its checkpoints here.
    """
    load = load or (lambda seed: load_members(store, seed, device, chosen))
    ready = _scored_or_ready(store, results_dir, chosen)
    log(f"{chosen.name}: seeds finished for every network: {ready}")
    counts = {}
    for seed in ready:
        path = seed_counts_path(results_dir, seed, chosen)
        if path.exists():
            counts[seed] = evaluation.load_counts(path)
            continue
        members = load(seed)
        frame = evaluation.score_models(cache.samples(SPLIT, table), members, ENSEMBLES, device)
        evaluation.save_counts(frame, path)
        counts[seed] = frame
        log(f"{chosen.name} seed {seed}: scored and saved")
        del members
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return counts


def score_loss_experiment(
    cache: LocalCache,
    table: pd.DataFrame,
    store,
    results_dir: Path,
    device: str,
    load: Callable[[int], Mapping[str, torch.nn.Module]] | None = None,
    log: Log = print,
) -> dict[int, pd.DataFrame]:
    """Counts of the Focal Tversky models, renamed with " ft"; empty until every seed is done.

    Scored like the cross-entropy ones and saved with the same model names, so the saved
    counts of the two experiments have the same form.
    """
    counts = score_trained(
        cache, table, store, results_dir, device, load=load, log=log, chosen=LOSS_EXPERIMENT
    )
    seeds = LOSS_EXPERIMENT.protocols()[0].seeds
    if counts and len(counts) != len(seeds):
        log(f"{LOSS_EXPERIMENT.name} is left out until all {len(seeds)} seeds are done")
        return {}
    return {seed: frame.assign(model=frame["model"] + FT_SUFFIX) for seed, frame in counts.items()}


def load_rgn_counts(results_dir: Path, seeds: Sequence[int]) -> dict[int, pd.DataFrame]:
    """The phase 2 counts of the R-G-NIR models on the L1C test, renamed with " rgn"."""
    counts = {}
    for seed in seeds:
        path = counts_path(results_dir, SPLIT, f"seed{seed}")
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} is not in {results_dir}: it comes from the phase 2 evaluation "
                "(notebooks/00_baselines/score_ocm_cloudsen12.ipynb), run it first"
            )
        frame = evaluation.load_counts(path)
        counts[seed] = frame.assign(model=frame["model"] + RGN_SUFFIX)
    return counts


def published_counts_path(results_dir: Path, version: float) -> Path:
    """The saved counts of one published version, whatever package version scored them."""
    stem = counts_path(results_dir, SPLIT, "ocm-rgn-published-v").name.removesuffix(".csv")
    pattern = re.compile(re.escape(stem) + r"[0-9.]+-model" + re.escape(str(version)) + r"\.csv")
    found = sorted(p for p in Path(results_dir).iterdir() if pattern.fullmatch(p.name))
    if len(found) != 1:
        raise FileNotFoundError(
            f"expected one saved count file of published version {version} in {results_dir}, "
            f"found {[p.name for p in found]}; they come from the phase 2 evaluation"
        )
    return found[0]


def load_published(results_dir: Path) -> pd.DataFrame:
    """The phase 2 counts of every published version on the L1C test."""
    frames = [
        evaluation.load_counts(published_counts_path(results_dir, version)).assign(
            model=published_name(version)
        )
        for version in PUBLISHED_VERSIONS
    ]
    return pd.concat(frames, ignore_index=True)


def combine(
    counts: Mapping[int, pd.DataFrame],
    rgn: Mapping[int, pd.DataFrame],
    published: pd.DataFrame,
    ft: Mapping[int, pd.DataFrame] | None = None,
) -> dict[int, pd.DataFrame]:
    """Per seed: the 13-band models, the R-G-NIR models of the same seed number, the
    Focal Tversky models of the same seed number if given, and the published versions,
    all on exactly the same patches.

    Seeds of the experiments are independent draws; the comparisons average each model
    over its seeds before pairing patches or ROIs, so which seed meets which plays no
    part.
    """
    missing = sorted(set(counts) ^ set(rgn))
    if missing:
        raise ValueError(f"seeds {missing} are in one experiment and not in the other")
    if ft and set(ft) != set(counts):
        raise ValueError(
            f"Focal Tversky seeds {sorted(ft)} differ from the cross-entropy seeds "
            f"{sorted(counts)}"
        )
    joined = {}
    for seed, frame in counts.items():
        parts = [frame, rgn[seed]] + ([ft[seed]] if ft else [])
        for part in parts[1:]:
            if set(frame["scene"]) != set(part["scene"]):
                raise ValueError(f"seed {seed}: the counts of two models cover different patches")
        joined[seed] = pd.concat(parts, ignore_index=True)
    return evaluation.with_reference(joined, published)


# ---- report ---------------------------------------------------------------------


def build_report(combined: Mapping[int, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The phase 2 report of the 13-band models, plus 13 bands against R-G-NIR."""
    tables = evaluation.report(combined, published=PUBLISHED)
    for title, (model_a, model_b) in zip(BANDS_VS_RGN, (("ocm", "ocm rgn"), ("swin", "swin rgn"))):
        tables[title] = evaluation.paired_comparison(combined, model_a, model_b, "roi")
    if has_loss_experiment(combined):
        for title, model_a, model_b in LOSS_VS:
            tables[title] = evaluation.paired_comparison(combined, model_a, model_b, "roi")
    return tables


def has_loss_experiment(combined: Mapping[int, pd.DataFrame]) -> bool:
    """Whether the Focal Tversky models were scored and joined."""
    return any(FT[0] in set(frame["model"]) for frame in combined.values())


def save_report(report: Mapping[str, pd.DataFrame], results_dir: Path) -> list[Path]:
    paths = []
    for title, table in report.items():
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        path = (
            Path(results_dir)
            / f"phase2-{PROTOCOL_REVISION}-report-{SPLIT}-{EXPERIMENT.name}-{slug}.csv"
        )
        table.to_csv(path)
        paths.append(path)
    return paths


def table_all_models(report) -> pd.DataFrame:
    """Median BOA per patch (percent) of every model: the seeds, their mean and SD."""
    table = _in_points(report["median per patch, per seed"])
    order = [
        m for m in (*PUBLISHED, *RGN, *TRAINED, *FT) if m in table.index.get_level_values(0)
    ]
    return table.reindex(order, level=0).rename(index=LABELS, level=0)


def table_ocm_vs_swin(report) -> pd.DataFrame:
    """OCM and each backbone minus Swin, per ROI, all at 13 bands, in BOA points."""
    return _in_points(evaluation.stacked(report, VERSUS_SWIN))


def table_bands(report) -> pd.DataFrame:
    """13 bands minus R-G-NIR, per architecture, per ROI, in BOA points (informative)."""
    return _in_points(evaluation.stacked(report, BANDS_VS_RGN))


def table_loss(report) -> pd.DataFrame:
    """Focal Tversky minus cross entropy for each network, then OCM minus Swin with
    Focal Tversky, all at 13 bands, per ROI, in BOA points."""
    titles = [title for title, _, _ in LOSS_VS if title in report]
    if not titles:
        raise ValueError(
            "no Focal Tversky models in the report: the five seeds of l1c13-ft are not all scored"
        )
    return _in_points(evaluation.stacked(report, titles))


def table_vs_published(report) -> pd.DataFrame:
    """OCM and Swin at 13 bands minus each published version, per ROI, in BOA points."""
    titles = [
        f"{model} vs {name}, per ROI"
        for name in PUBLISHED
        for model in ("OCM", "Swin")
        if f"{model} vs {name}, per ROI" in report
    ]
    table = _in_points(evaluation.stacked(report, titles))
    return table.rename(
        index=lambda name: _library_versions(name.replace(" vs ", " 13 bands − ")),
        level=0,
    )


# ---- figures --------------------------------------------------------------------


def figure_all_models(report) -> Figure:
    """Where every model stands: published versions, R-G-NIR models, 13-band models."""
    table = report["median per patch, per seed"]
    present = set(table.index.get_level_values(0))
    groups = [
        [m for m in group if m in present]
        for group in (PUBLISHED, RGN, TRAINED, FT)
    ]
    return plots.plot_all_models(
        table, [g for g in groups if g], LABELS,
        "Median BOA per patch of every model, L1C test, R-G-NIR and 13 bands",
        colors=COLORS,
    )


def share_models(combined) -> tuple[str, ...]:
    """The models of the share figures: the Focal Tversky ones join when they were scored."""
    return SHARE_MODELS_WITH_FT if has_loss_experiment(combined) else SHARE_MODELS


def table_by_share(combined, models: Sequence[str] | None = None) -> pd.DataFrame:
    """Median BOA per patch (percent) of the chosen models in each range of class share."""
    models = models or share_models(combined)
    table = evaluation.boa_by_share(combined)
    wide = (table["mean"] * 100).unstack("model")[list(models)].rename(columns=LABELS)
    wide.insert(0, "patches", table["n"].groupby(level=["experiment", "bin"]).first())
    wide.index.names = ["experiment", "class share"]
    return wide


def figure_by_share(
    combined, experiment_name: str, models: Sequence[str] | None = None
) -> Figure:
    """BOA of the chosen models per range of the experiment's class share."""
    models = models or share_models(combined)
    table = evaluation.boa_by_share(combined).loc[experiment_name]
    return plots.plot_boa_by_share(
        table, list(models), LABELS,
        f"{experiment_name}: BOA by share of {SHARE_CLASSES[experiment_name]} pixels in the "
        "patch, L1C test, R-G-NIR and 13 bands",
        colors=COLORS,
    )


def table_tails(combined, models: Sequence[str] | None = None) -> pd.DataFrame:
    """Lower tail of the per-patch BOA (%) of the chosen models, per experiment.

    P50 is the median of the other tables; P25, P10 and P5 and the minimum show how
    badly the worst patches go, and "% < 90" and "% < 80" how often. Mean over seeds.
    """
    models = list(models or share_models(combined))
    return _models_in(evaluation.boa_tails(combined), models)


def figure_tails(
    combined, experiment_name: str, models: Sequence[str] | None = None
) -> Figure:
    """Cumulative distribution of the per-patch BOA of the chosen models, one experiment."""
    models = list(models or share_models(combined))
    per_patch = evaluation.patch_boa(combined)
    per_patch = per_patch[per_patch["experiment"] == experiment_name]
    return plots.plot_boa_distribution(
        per_patch, models, LABELS,
        f"{experiment_name}: distribution of the BOA per patch, L1C test, R-G-NIR and "
        "13 bands",
        colors=COLORS,
    )


# ---- metrics of the class itself, from the saved counts ----------------------------


def _models_in(table: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Rows of the chosen models, by experiment then model, with the report's labels."""
    table = table[table.index.get_level_values("model").isin(models)]
    order = pd.MultiIndex.from_product([EXPERIMENT_ORDER, models], names=["experiment", "model"])
    table = table.swaplevel().reindex(order).dropna(how="all")
    table["n"] = table["n"].astype(int)
    return table.rename(index=LABELS, level="model")


def table_class_metrics(combined, models: Sequence[str] | None = None) -> pd.DataFrame:
    """Recall, precision, F1 and IoU (%) of each experiment's class, mean over seeds.

    Recall is 100 minus the omission error and precision 100 minus the commission
    error, over the pixels of the whole split. "F1 per patch" and "IoU per patch" are
    medians over the patches where the BOA is defined; "% missed" is how many of those
    the model leaves without a single pixel of the class (a BOA of exactly 50 %).
    """
    models = list(models or share_models(combined))
    return _models_in(evaluation.class_metrics(combined), models)


def figure_precision_recall(combined, models: Sequence[str] | None = None) -> Figure:
    """Recall against precision of each experiment's class, every model and seed."""
    models = list(models or share_models(combined))
    return plots.plot_precision_recall(
        evaluation.class_metrics_per_seed(combined), models, LABELS,
        "Recall and precision of each class, L1C test, R-G-NIR and 13 bands", colors=COLORS,
    )


# Networks trained apart from each other: the ensemble is never paired with its members,
# which share its seeds.
SEED_PAIRS = (
    ("ocm", "swin"), ("regnety", "swin"), ("convnext", "swin"), ("regnety", "convnext"),
)


def table_seed_flips(combined, metric: str = "median BOA") -> pd.DataFrame:
    """How often one seed per model gives another winner than the five seeds, per loss."""
    pairs = list(SEED_PAIRS)
    if has_loss_experiment(combined):
        pairs += [(a + FT_SUFFIX, b + FT_SUFFIX) for a, b in SEED_PAIRS]
    return robustness.seed_flips(robustness.metrics_per_seed(combined), pairs, metric)


def table_metric_agreement(combined, experiment_name: str) -> pd.DataFrame:
    """Kendall's tau between the rankings of the 13-band networks by each pair of metrics."""
    models = [*TRAINED, *(FT if has_loss_experiment(combined) else ())]
    return robustness.metric_agreement(
        robustness.metrics_per_seed(combined), models, experiment_name
    )


def table_loss_by_architecture(combined) -> pd.DataFrame:
    """OCM minus Swin with each loss, and how much the loss changes it, per ROI.

    The last row is the test of "the ranking depends on the loss"; its interval with
    seeds also covers training the networks again.
    """
    contrasts = {
        "OCM - Swin, cross entropy": {"ocm": 1, "swin": -1},
        "OCM - Swin, Focal Tversky": {"ocm ft": 1, "swin ft": -1},
        "change with the loss": {"ocm ft": 1, "swin ft": -1, "ocm": -1, "swin": 1},
    }
    return pd.DataFrame({
        (name, experiment_name): robustness.paired_contrast(combined, terms, experiment_name)
        for name, terms in contrasts.items()
        for experiment_name in EXPERIMENT_ORDER
    }).T


def table_false_alarms(combined, models: Sequence[str] | None = None) -> pd.DataFrame:
    """How much of each class the models invent on the patches without it (%)."""
    models = list(models or share_models(combined))
    return _models_in(evaluation.false_alarms(combined), models)


# ---- gallery of the worst patches ----------------------------------------------------

# The 13-band models shown, each at its first seed: OCM (ensemble) and Swin, and the same
# two trained with Focal Tversky once that experiment is scored.
GALLERY_MODELS = ("ocm", "swin")
GALLERY_MODELS_WITH_FT = ("ocm", "swin", "ocm ft", "swin ft")
GALLERY_SIZE = 6
# B04, B03 and B02 in the 13-band stack (B01, B02, B03, B04, ...).
TRUE_COLOR_BANDS = (3, 2, 1)


def patch_scores(combined, models: Sequence[str], experiment_name: str) -> pd.DataFrame:
    """BOA per patch (%) of the chosen models in one experiment, mean over the seeds.

    Only the patches where the BOA is defined; one column per model.
    """
    per_patch = evaluation.patch_boa(combined)
    part = per_patch[(per_patch["experiment"] == experiment_name)
                     & per_patch["model"].isin(models)]
    table = part.groupby(["scene", "model"])["boa"].mean().unstack("model") * 100
    return table[[m for m in models if m in table.columns]]


def worst_patches(
    combined, model: str, experiment_name: str, count: int = GALLERY_SIZE
) -> list[str]:
    """The patches where one model's BOA (mean over seeds) is lowest, worst first."""
    scores = patch_scores(combined, [model], experiment_name)[model]
    return list(scores.sort_values(kind="stable").index[:count])


def gallery_models(combined) -> tuple[str, ...]:
    return GALLERY_MODELS_WITH_FT if has_loss_experiment(combined) else GALLERY_MODELS


def gallery_focus(combined) -> str:
    """The model whose worst patches the gallery shows: OCM with Focal Tversky once it
    is scored, otherwise OCM."""
    return "ocm ft" if has_loss_experiment(combined) else "ocm"


def hardest_patches(
    combined, experiment_name: str, models: Sequence[str] | None = None,
    count: int = GALLERY_SIZE,
) -> list[str]:
    """The patches where the chosen models do worst together (mean of their BOA)."""
    models = list(models or gallery_models(combined))
    scores = patch_scores(combined, models, experiment_name).mean(axis=1)
    return list(scores.sort_values(kind="stable").index[:count])


def gallery_checkpoints(store, combined) -> list[Path]:
    """Checkpoints of the gallery models: the first seed of each experiment shown."""
    names = list(checkpoint_names(EXPERIMENT.protocols()[0].seeds[0]).values())
    if has_loss_experiment(combined):
        first = LOSS_EXPERIMENT.protocols()[0].seeds[0]
        names += checkpoint_names(first, LOSS_EXPERIMENT).values()
    return [store.checkpoint_path(name) for name in names]


def gallery_predictors(store, device: str, combined) -> dict[str, Callable]:
    """A function from the raw 13-band stack to the class map, for each gallery model."""
    from cloudband.train.normalize import dynamic_z_score

    def member_predictor(members, parts):
        def predict(image):
            tensor = torch.from_numpy(dynamic_z_score(image.astype(np.float32)))
            tensor = tensor.unsqueeze(0).to(device)
            with torch.no_grad():
                mean = torch.stack([torch.softmax(members[p](tensor), dim=1) for p in parts])
                return mean.mean(0).argmax(dim=1).squeeze(0).cpu().numpy()
        return predict

    predictors = {}
    for chosen, suffix in ((EXPERIMENT, ""), (LOSS_EXPERIMENT, FT_SUFFIX)):
        if chosen is LOSS_EXPERIMENT and not has_loss_experiment(combined):
            continue
        members = load_members(store, chosen.protocols()[0].seeds[0], device, chosen)
        predictors["ocm" + suffix] = member_predictor(members, ENSEMBLES["ocm"])
        predictors["swin" + suffix] = member_predictor(members, ("swin",))
    return predictors


def gallery_samples(cache: LocalCache, table: pd.DataFrame, scenes: Sequence[str]) -> list:
    """The cached test samples of the chosen patches, in the order given."""
    wanted, found = set(scenes), {}
    for sample in cache.samples(SPLIT, table):
        if sample.identifier in wanted:
            found[sample.identifier] = sample
            if len(found) == len(wanted):
                break
    missing = [scene for scene in scenes if scene not in found]
    if missing:
        raise KeyError(f"patches not in the test cache: {missing}")
    return [found[scene] for scene in scenes]


def figure_gallery(
    cache: LocalCache, table: pd.DataFrame, combined, predictors: Mapping[str, Callable],
    experiment_name: str, scenes: Sequence[str], title: str,
) -> Figure:
    """The chosen patches, one per row: picture, annotation and each model's prediction.

    The BOA over each prediction is that seed's, for this experiment; the patches were
    chosen by the mean over the seeds, so the two can differ a little.
    """
    shares = evaluation.class_share(next(iter(combined.values())))
    rows = []
    for sample in gallery_samples(cache, table, scenes):
        predictions = {name: np.asarray(predict(sample.image)).squeeze()
                       for name, predict in predictors.items()}
        scores = {}
        for name, prediction in predictions.items():
            counts = evaluation.score_predictor([sample], lambda _image, p=prediction: p, name)
            counts = counts[counts["experiment"] == experiment_name]
            scores[name] = float(evaluation.boa(counts).iloc[0] * 100)
        share = shares.loc[(sample.identifier, experiment_name)]
        rows.append({
            "rgb": plots.true_color(sample.image, TRUE_COLOR_BANDS),
            "annotation": sample.annotation,
            "predictions": predictions,
            "scores": scores,
            "caption": f"{sample.identifier}\n{share:.1f}% {experiment_name}",
        })
    return plots.plot_gallery(
        rows, list(predictors), LABELS, title,
        "each model at its first seed (seed 0)  ·  BOA of the "
        f"{experiment_name} experiment for that prediction  ·  L1C test, 13 bands",
    )


def figure_name(name: str) -> str:
    """Name for phase2_eval.show, kept apart from the phase 2 figures."""
    return f"{EXPERIMENT.name}-{name}"
