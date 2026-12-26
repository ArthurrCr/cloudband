"""Why the median BOA rewards too much shadow, and whether published models show it too.

Item 1 of the article plan (docs/artigos/artigo-1-avaliacao-cloudsen12.md). No training:

a. OmniCloudMask 1.0 to 4.0, with the weights their authors distribute, get the sweep of
   eval/operating_point.py. Do the versions still differ in shadow at the same recall?
b. The 13-band cross-entropy models get a sweep of the cloud score. Cloud covers about
   half of a patch, so the explanation (a rare class makes a missed pixel dearer than a
   false one) predicts almost nothing to gain there: the control.
c. The bias that the share of the class asks for is compared with the best one, on both
   data sets, in groups of patches from the rarest to the most common share.
d. The KappaSet tables are made again without the products whose grid square CloudSEN12+
   also has in its training or validation split.

a and b need one inference on the validation and test patches of CloudSEN12+, saved per
version and per seed, so a session that ends goes on from what is missing. c and d only
read counts that operating_point_l1c13_molab.py and kappaset_l1c13_molab.py have saved.

Only cross entropy enters b and c: the expected bias holds for calibrated probabilities,
and the Focal Tversky scores are almost all 0 or 1.

OmniCloudMask 4.0, and possibly 3.0, trained on CloudSEN12 patches of other label types
that may lie near the ones scored here (DIVERGENCES D20).
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Collection, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cloudband.baselines import ocm
from cloudband.eval import operating_point as sweep
from cloudband.pipelines import l1c13_eval, phase0
from cloudband.pipelines.kappaset import External
from cloudband.pipelines.l1c13_eval import EXPERIMENT, LABELS, TRAINED
from cloudband.pipelines.operating_point import (
    COMMON_RECALL,
    SELECTED_BY,
    SPLITS,
    Log,
    Sweeps,
    draw_bias,
    sweep_path,
)
from cloudband.pipelines.phase2_eval import (
    ENSEMBLES,
    PUBLISHED_VERSIONS,
    library_label,
    published_name,
)
from cloudband.train.cache import LocalCache

# Newer minus older, each step and the whole way.
VERSION_PAIRS = ((2.0, 1.0), (3.0, 2.0), (4.0, 3.0), (4.0, 1.0))
VERSION_STYLES = {
    1.0: ("#9a9a9a", "-"), 2.0: ("#1c5cab", ":"), 3.0: ("#a8431b", "--"), 4.0: ("#1b1b1b", "-."),
}
NETWORK_MARKERS = {"regnety": "o", "convnext": "s", "ocm": "D", "swin": "^"}
NETWORK_COLORS = {
    "regnety": "#1c5cab", "convnext": "#5f9ed1", "ocm": "#1b1b1b", "swin": "#a8431b",
}

PublishedSweeps = dict[tuple[float, str], sweep.Sweep]
CloudSweeps = dict[tuple[int, str], sweep.Sweep]


# ---- what is saved -------------------------------------------------------------------


def seeds() -> tuple[int, ...]:
    return tuple(EXPERIMENT.protocols()[0].seeds)


def published_path(results_dir: Path, version: float, split: str) -> Path:
    base = sweep_path(results_dir, EXPERIMENT, 0, split)
    return base.with_name(
        base.name.replace(f"{EXPERIMENT.name}-seed0", published_name(version).replace(" ", "-"))
    )


def cloud_path(results_dir: Path, seed: int, split: str) -> Path:
    base = sweep_path(results_dir, EXPERIMENT, seed, split)
    return base.with_name(base.name.replace(f"-{EXPERIMENT.name}-", f"-{EXPERIMENT.name}-cloud-"))


def pending(results_dir: Path) -> list[Path]:
    """The sweeps still to be made. With none, neither the patches nor the GPU are needed."""
    paths = [published_path(results_dir, v, s) for v in PUBLISHED_VERSIONS for s in SPLITS]
    paths += [cloud_path(results_dir, seed, s) for seed in seeds() for s in SPLITS]
    return [path for path in paths if not path.exists()]


# ---- inference -----------------------------------------------------------------------


def _published_scores(version: float, device: str) -> Callable[[np.ndarray], dict]:
    config = phase0.published_config(version)

    def score(image: np.ndarray) -> dict[str, torch.Tensor]:
        scores = ocm.log_probabilities(image[list(phase0.RGN_INDICES)], config)
        return {published_name(version): torch.from_numpy(scores).to(device)}

    return score


def run_published(
    cache: LocalCache | None,
    tables: Mapping[str, pd.DataFrame] | None,
    results_dir: Path,
    device: str,
    saved: Callable[[list[Path]], None] = lambda paths: None,
    scores: Callable[[float, str], Callable[[np.ndarray], dict]] = _published_scores,
    log: Log = print,
) -> PublishedSweeps:
    """The shadow sweep of every published version and split; what is saved is read back.

    One version runs over all its patches before the next, so its weights load once.
    """
    sweeps: PublishedSweeps = {}
    for version in PUBLISHED_VERSIONS:
        for split in SPLITS:
            path = published_path(results_dir, version, split)
            if not path.exists():
                sweep.sweep_scores(
                    cache.samples(split, tables[split]), scores(version, device),
                    (published_name(version),), device,
                ).save(path)
                saved([path])
                log(f"{library_label(version)}, {split}: swept and saved")
            sweeps[version, split] = sweep.Sweep.load(path)
    return sweeps


def run_cloud(
    cache: LocalCache | None,
    tables: Mapping[str, pd.DataFrame] | None,
    store,
    results_dir: Path,
    device: str,
    fetch: Callable[[list[Path]], None] = lambda paths: None,
    saved: Callable[[list[Path]], None] = lambda paths: None,
    load: Callable[[int], Mapping[str, torch.nn.Module]] | None = None,
    log: Log = print,
) -> CloudSweeps:
    """The cloud sweep of every cross-entropy seed and split; what is saved is read back."""
    load = load or (lambda seed: l1c13_eval.load_members(store, seed, device, EXPERIMENT))
    sweeps: CloudSweeps = {}
    for seed in seeds():
        paths = {split: cloud_path(results_dir, seed, split) for split in SPLITS}
        missing = [split for split, path in paths.items() if not path.exists()]
        if missing:
            names = l1c13_eval.checkpoint_names(seed, EXPERIMENT).values()
            fetch([store.checkpoint_path(name) for name in names])
            members = load(seed)
            for split in missing:
                sweep.sweep_models(
                    cache.samples(split, tables[split]), members, ENSEMBLES, device,
                    experiment="cloud",
                ).save(paths[split])
                saved([paths[split]])
            del members
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log(f"cloud, seed {seed}: {' and '.join(missing)} swept and saved")
        sweeps |= {(seed, split): sweep.Sweep.load(path) for split, path in paths.items()}
    return sweeps


def check_against_counts(
    published: PublishedSweeps, cloud: CloudSweeps, results_dir: Path, tolerance: float = 1e-3
) -> pd.Series:
    """Largest share of a patch counted otherwise at bias 0 than in the evaluation's saved
    test counts, over the patches. Above the tolerance something else was run: other
    weights, bands or patches. Another GPU or library build moves only nearly tied pixels.
    """
    gaps = {}
    counts = l1c13_eval.load_published(results_dir)
    for version in PUBLISHED_VERSIONS:
        name = published_name(version)
        gaps[library_label(version)] = sweep.largest_gap(
            published[version, "test"], name, counts[counts["model"] == name], "shadow"
        )
    worst = 0.0
    for seed in seeds():
        found = cloud[seed, "test"]
        path = l1c13_eval.seed_counts_path(results_dir, seed, EXPERIMENT)
        counts = l1c13_eval.evaluation.load_counts(path)
        for model in found.models:
            rows = counts[counts["model"] == model]
            worst = max(worst, sweep.largest_gap(found, model, rows, "cloud"))
    gaps["13-band models, cloud"] = worst
    table = pd.Series(gaps, name="largest gap (share of a patch)")
    if (table > tolerance).any():
        raise AssertionError(f"the sweeps at bias 0 differ from the saved counts:\n{table}")
    return table


# ---- a. published versions -----------------------------------------------------------


def _published_curve(published: PublishedSweeps, version: float, split: str) -> pd.DataFrame:
    found = published[version, split]
    return sweep.curve(found.of(published_name(version)), found.biases)


def table_published(published: PublishedSweeps) -> pd.DataFrame:
    """Shadow on the test (%): each version as published, and at the bias that is best on
    the validation by median BOA and by F1."""
    rows = []
    for version in PUBLISHED_VERSIONS:
        validation = _published_curve(published, version, "validation")
        test = _published_curve(published, version, "test")
        points = {"as published": 0.0}
        points |= {f"best {m}": sweep.best_bias(validation, m) for m in SELECTED_BY}
        rows += [
            {"model": library_label(version), "point": point, "bias": bias, **test.loc[bias]}
            for point, bias in points.items()
        ]
    return pd.DataFrame(rows).set_index(["model", "point"])


def _published_at(
    published: PublishedSweeps, version: float, recall: float | None
) -> np.ndarray:
    test = published[version, "test"]
    bias = 0.0
    if recall is not None:
        validation = _published_curve(published, version, "validation")
        bias = sweep.bias_for_recall(validation, recall)
    position = int(np.flatnonzero(test.biases == bias)[0])
    return sweep.shadow_at([test.of(published_name(version))], [position])


def table_published_at_equal_recall(
    published: PublishedSweeps,
    recall: float = COMMON_RECALL,
    leave_out: Collection[str] = (),
) -> pd.DataFrame:
    """A version minus an older one in shadow, in points: as published, and with both moved
    to the same recall on the validation.

    The 95% interval resamples the ROIs only, since each version is one set of weights.
    Read the recall row first: it says how close the two are on the test. leave_out names
    test patches to drop; the biases stay the ones chosen on the validation.
    """
    test = published[PUBLISHED_VERSIONS[0], "test"]
    kept = np.flatnonzero(~np.isin(test.scenes, list(leave_out)))
    rois = [test.rois[index] for index in kept]
    tables = {}
    for name, wanted in (("as published", None), (f"recall {recall:g}%", recall)):
        for newer, older in VERSION_PAIRS:
            tables[name, f"{newer:.1f} - {older:.1f}"] = sweep.contrast(
                [(1, _published_at(published, newer, wanted)[:, kept]),
                 (-1, _published_at(published, older, wanted)[:, kept])],
                rois,
            )
    return pd.concat(tables, names=["point", "OmniCloudMask"])


def figure_published(published: PublishedSweeps) -> Figure:
    """Shadow median BOA, F1 and precision of each published version along the bias, test."""
    return draw_bias(
        {library_label(v): _published_curve(published, v, "test") for v in PUBLISHED_VERSIONS},
        {library_label(v): VERSION_STYLES[v] for v in PUBLISHED_VERSIONS},
    )


# ---- b. cloud as the control ---------------------------------------------------------


def _counts(
    experiment: str, cloudsen12: Sweeps, cloud: CloudSweeps, model: str, split: str
) -> list[np.ndarray]:
    """counts[patch, bias, ...] of each cross-entropy seed, from the sweep of the class."""
    if experiment == "cloud":
        return [cloud[seed, split].of(model) for seed in seeds()]
    return [cloudsen12["", seed, split].of(model) for seed in seeds()]


def table_control(cloudsen12: Sweeps, cloud: CloudSweeps) -> pd.DataFrame:
    """Shadow against cloud: the bias that the share of the class asks for, the one chosen
    on the validation by median BOA, and what it changes on the test, in points.

    Cross-entropy models, mean of the seeds. The explanation holds if cloud, expected near
    0, gains next to nothing where shadow gains points of BOA and loses precision.
    """
    biases, rows = sweep.BIASES, []
    for experiment in ("shadow", "cloud"):
        for model in TRAINED:
            pairs = zip(
                _counts(experiment, cloudsen12, cloud, model, "validation"),
                _counts(experiment, cloudsen12, cloud, model, "test"), strict=True,
            )
            for validation, test in pairs:
                bias = sweep.best_bias(sweep.curve(validation, biases, experiment), "median BOA")
                curve = sweep.curve(test, biases, experiment)
                share = sweep.shares(test, experiment)
                rows.append({
                    "class": experiment, "network": LABELS[model],
                    "class share (%)": 100 * np.nanmedian(share),
                    "expected bias": np.nanmedian(sweep.expected_bias(share)),
                    "chosen bias": bias,
                    **(curve.loc[bias] - curve.loc[0.0]).to_dict(),
                })
    return pd.DataFrame(rows).groupby(["class", "network"], sort=False).mean()


# ---- c. expected against best bias ---------------------------------------------------

SETTINGS = ("shadow, CloudSEN12+ test", "shadow, KappaSet", "cloud, CloudSEN12+ test")


def table_by_share(
    cloudsen12: Sweeps, cloud: CloudSweeps, external: External
) -> pd.DataFrame:
    """sweep.by_share of every cross-entropy network in the three settings.

    KappaSet has no cloud row: its archive was swept for shadow only.
    """
    tables = {}
    for model in TRAINED:
        sources = (
            ("shadow", _counts("shadow", cloudsen12, cloud, model, "test")),
            ("shadow", [external.of(model, "", seed) for seed in seeds()]),
            ("cloud", _counts("cloud", cloudsen12, cloud, model, "test")),
        )
        for setting, (experiment, counts) in zip(SETTINGS, sources, strict=True):
            tables[setting, LABELS[model]] = sweep.by_share(counts, sweep.BIASES, experiment)
    return pd.concat(tables, names=["setting", "network"]).sort_index(
        level="setting", key=lambda names: names.map(SETTINGS.index), sort_remaining=False,
        kind="stable",
    )


def figure_by_share(table: pd.DataFrame) -> Figure:
    """The best bias against the expected one, from table_by_share; the dashed line is where
    they are equal and the bars go from the lowest to the highest seed."""
    # a very rare class asks for a bias past the end of the sweep
    ends = [*sweep.BIASES[[0, -1]], *table["expected bias"]]
    limits = (float(min(ends)), float(max(ends)))
    figure, axes = plt.subplots(1, len(SETTINGS), figsize=(13, 4.6), sharex=True, sharey=True)
    for ax, setting in zip(axes, SETTINGS, strict=True):
        ax.plot(limits, limits, "--", color="0.6", lw=1, zorder=0, label="equal")
        for model in TRAINED:
            rows = table.xs((setting, LABELS[model]), level=("setting", "network"))
            spread = [rows["best bias"] - rows["lowest seed"],
                      rows["highest seed"] - rows["best bias"]]
            ax.errorbar(
                rows["expected bias"], rows["best bias"], yerr=np.abs(spread), fmt="none",
                ecolor=NETWORK_COLORS[model], elinewidth=0.8, alpha=0.6,
            )
            ax.plot(
                rows["expected bias"], rows["best bias"], NETWORK_MARKERS[model], ms=6,
                color=NETWORK_COLORS[model], mec="white", label=LABELS[model],
            )
        ax.set_title(setting[0].upper() + setting[1:], fontsize=10, loc="left")
        ax.set_xlabel("bias expected from the share of the class")
        margin = 0.2
        ax.set_xlim(limits[0] - margin, limits[1] + margin)
        ax.set_ylim(limits[0] - margin, limits[1] + margin)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("bias of highest median BOA")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    figure.tight_layout()
    plt.close(figure)
    return figure
