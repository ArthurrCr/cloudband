"""Real scenes for article 1: what the shadow bias changes in the picture.

The scenes are chosen by a rule written before any picture was seen (E24 in
docs/experimentos.md), from the counts saved by the shadow sweeps:

1. patches where both scores exist: shadow, clear and something besides each;
2. in each patch, the change of the BOA of shadow and of the mask (cloud and shadow as one
   class) at the bias of best shadow BOA, mean of the seeds and then of the eight models;
3. groups by the sign of the two changes, shown when they hold at least 5% of the patches;
4. of each group, the most typical patch: the smallest sum of distances to the medians of
   the two changes and of the shares of shadow and clear, each over the interquartile range.

The pictures need the network and the weights: collect reads the chosen patches, runs the
two models of the figure once and keeps their maps with and without the bias. Each map is
checked against the saved counts, so the figure shows the very predictions of the tables.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from cloudband.datasets.cloudsen12 import ID_COLUMN, Sample, read_sample
from cloudband.eval import operating_point as sweep
from cloudband.eval.experiments import EXPERIMENTS
from cloudband.eval.plots import true_color
from cloudband.pipelines import boa_price, l1c13_eval
from cloudband.pipelines.boa_price import PublishedSweeps
from cloudband.pipelines.final_mask import cases, chosen
from cloudband.pipelines.l1c13_eval import TRUE_COLOR_BANDS
from cloudband.pipelines.operating_point import SPLITS, Sweeps
from cloudband.pipelines.phase2_eval import (
    ENSEMBLES,
    PUBLISHED_VERSIONS,
    published_name,
)

GROUPS = {
    (1, -1): "shadow up, mask down",
    (1, 1): "both up",
    (-1, -1): "both down",
    (-1, 1): "shadow down, mask up",
}
NO_CHANGE = "no change in one of them"
SMALLEST_GROUP = 5.0  # % of the patches
TYPICAL = ("shadow change", "mask change", "shadow share", "clear share")
SEED = 0
VERSION = 4.0
OURS, PUBLISHED = "ocm", published_name(VERSION)
FIGURE_MODELS = {OURS: "OCM ensemble, seed 0", PUBLISHED: f"OmniCloudMask {VERSION}"}
TOLERANCE = 1e-3  # share of a patch, as in boa_price.check_against_counts


# ---- the choice ----------------------------------------------------------------------


def _patch_boa(confusion: np.ndarray, target: str) -> np.ndarray:
    """BOA of each patch, [..., patch]; the mask against clear has the BOA of clear."""
    return sweep._boa(sweep.binary_counts(confusion, "shadow" if target == "shadow" else "clear"))


def patch_changes(cloudsen12: Sweeps, published: PublishedSweeps) -> pd.DataFrame:
    """The two changes of each test patch, its shares and its group; patches without one of
    the two scores are left out."""
    zero = int(np.flatnonzero(sweep.BIASES == 0)[0])
    changes = {"shadow change": [], "mask change": []}
    for _, _, validation, test, _ in cases(cloudsen12, published):
        positions = chosen(validation)
        for name, target in (("shadow change", "shadow"), ("mask change", "mask")):
            changes[name].append(np.mean([
                _patch_boa(t[:, p], target) - _patch_boa(t[:, zero], target)
                for t, p in zip(test, positions, strict=True)
            ], axis=0))
    first = cloudsen12["", SEED, "test"]
    if any(found.scenes != first.scenes for (_, split), found in published.items()
           if split == "test"):
        raise ValueError("the sweeps of the published versions are of other patches")
    annotated = first.counts[0, :, zero].sum(axis=-1, dtype=np.int64)
    shares = 100 * annotated / annotated.sum(axis=1, keepdims=True)
    table = pd.DataFrame(
        {name: np.mean(values, axis=0) for name, values in changes.items()},
        index=pd.Index(first.scenes, name="scene"),
    )
    table.insert(0, "roi", first.rois)
    table["shadow share"], table["clear share"] = shares[:, sweep.SHADOW], shares[:, sweep.CLEAR]
    table = table.dropna()
    signs = np.sign(table[["shadow change", "mask change"]]).astype(int)
    table["group"] = [GROUPS.get(pair, NO_CHANGE) for pair in signs.itertuples(index=False)]
    return table


def ranked(changes: pd.DataFrame) -> pd.DataFrame:
    """The patches of each group shown, from the most typical one, with the group's share."""
    rows = []
    for group in GROUPS.values():
        found = changes[changes["group"] == group]
        share = 100 * len(found) / len(changes)
        if share < SMALLEST_GROUP:
            continue
        values = found[list(TYPICAL)]
        spread = values.quantile(0.75) - values.quantile(0.25)
        distance = ((values - values.median()).abs() / spread.where(spread > 0, 1.0)).sum(axis=1)
        order = found.assign(distance=distance, **{"group share": share})
        order = order.reset_index().sort_values(["distance", "scene"], kind="stable")
        order["rank"] = np.arange(1, len(order) + 1)
        rows.append(order)
    return pd.concat(rows, ignore_index=True)


def choose(order: pd.DataFrame, unreadable: Sequence[str] = ()) -> pd.DataFrame:
    """One patch per group, in the order of GROUPS. A patch gives way to the next one only
    when it cannot be read or when its region is already in the figure."""
    taken, rows = set(), []
    for group in dict.fromkeys(order["group"]):
        for row in order[order["group"] == group].to_dict("records"):
            if row["scene"] not in unreadable and row["roi"] not in taken:
                taken.add(row["roi"])
                rows.append(row)
                break
    return pd.DataFrame(rows)


def table_expected(
    cloudsen12: Sweeps, published: PublishedSweeps, picked: pd.DataFrame
) -> pd.DataFrame:
    """The saved counts of the figure's models in the chosen patches, as [annotated,
    predicted], without the bias and with it. collect must find the same ones."""
    zero = int(np.flatnonzero(sweep.BIASES == 0)[0])
    names = [f"{annotated} as {predicted}" for annotated in EXPERIMENTS for predicted in EXPERIMENTS]
    rows = {}
    for model, (validation, test) in {
        OURS: tuple(cloudsen12["", SEED, split] for split in ("validation", "test")),
        PUBLISHED: tuple(published[VERSION, split] for split in ("validation", "test")),
    }.items():
        position = chosen([validation.of(model)])[0]
        for scene in picked["scene"]:
            counts = test.of(model)[test.scenes.index(scene)]
            for name, at in (("without", zero), ("with", position)):
                rows[scene, model, name] = {
                    "bias": float(sweep.BIASES[at]), **dict(zip(names, counts[at].ravel()))
                }
    return pd.DataFrame(rows).T.rename_axis(["scene", "model", "constant"])


# ---- the pictures --------------------------------------------------------------------


def published_sweeps(results_dir: Path) -> PublishedSweeps:
    """The saved sweeps of the published versions, as boa_price_molab.py left them."""
    paths = {
        (version, split): boa_price.published_path(results_dir, version, split)
        for version in PUBLISHED_VERSIONS for split in SPLITS
    }
    missing = [path.name for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"run boa_price_molab.py first; missing {missing}")
    return {key: sweep.Sweep.load(path) for key, path in paths.items()}


def reader(table: pd.DataFrame) -> Callable[[str], Sample]:
    """From an identifier to its patch, every band, read from the archive one at a time."""
    position = {str(name): i for i, name in enumerate(table[ID_COLUMN])}
    return lambda scene: read_sample(table, position[scene])


def checkpoints(store) -> list[Path]:
    """The three networks of the seed of the figure, which load_members reads together."""
    return [store.checkpoint_path(name) for name in l1c13_eval.checkpoint_names(SEED).values()]


def load_scores(store, device: str) -> dict[str, Callable]:
    """What turns a patch into the log-probabilities of each model of the figure."""
    members = l1c13_eval.load_members(store, SEED, device)
    parts = ENSEMBLES[OURS]
    return {
        OURS: sweep.member_scores({p: members[p] for p in parts}, {OURS: parts}, device),
        PUBLISHED: boa_price._published_scores(VERSION, device),
    }


def class_map(scores: torch.Tensor, bias: float) -> np.ndarray:
    """0 clear, 1 cloud, 2 shadow, from the (4, H, W) scores: the rule of sweep_patch."""
    scores = scores.cpu()
    others = scores.clone()
    others[sweep.OUTPUTS["shadow"][0]] = -torch.inf
    best, winner = others.max(dim=0)
    margin = best - scores[sweep.OUTPUTS["shadow"][0]]
    cloud = torch.isin(winner, torch.tensor(sweep.OUTPUTS["cloud"]))
    classes = torch.where(cloud, sweep.CLOUD, sweep.CLEAR)
    classes[margin < torch.tensor(bias, dtype=torch.float32)] = sweep.SHADOW
    return classes.numpy().astype(np.uint8)


def confusion(annotated: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """[annotated, predicted] pixels, leaving out those with no annotation."""
    keep = annotated >= 0
    key = annotated[keep] * sweep.CLASSES + predicted[keep]
    return np.bincount(key, minlength=sweep.CLASSES**2).reshape(sweep.CLASSES, sweep.CLASSES)


def collect(
    picked: pd.DataFrame,
    expected: pd.DataFrame,
    read: Callable[[str], Sample],
    scores: Mapping[str, Callable[[np.ndarray], Mapping[str, torch.Tensor]]],
    tolerance: float = TOLERANCE,
) -> dict[str, np.ndarray]:
    """The arrays of the figure: picture, annotation and each model's two maps.

    scores maps each of FIGURE_MODELS to what turns a patch into its log-probabilities. An
    error means that other weights, bands or patches were read.
    """
    arrays: dict[str, list] = {"scenes": [], "picture": [], "annotated": [], "gap": []}
    arrays |= {f"{model}, {name}": [] for model in scores for name in ("without", "with")}
    for scene in picked["scene"]:
        sample = read(scene)
        if sample.identifier != scene:
            raise ValueError(f"asked for {scene} and read {sample.identifier}")
        annotated = sweep.annotated_classes(sample.annotation)
        for model, score in scores.items():
            found = score(sample.image)[model]
            for name in ("without", "with"):
                row = expected.loc[(scene, model, name)]
                predicted = class_map(found, row["bias"])
                saved = row.drop("bias").to_numpy(dtype=float).reshape(sweep.CLASSES, -1)
                gap = np.abs(confusion(annotated, predicted) - saved).max() / annotated.size
                if gap > tolerance:
                    raise AssertionError(
                        f"{scene}, {model}, {name} the constant: {gap:.2%} of the patch is "
                        "counted otherwise than in the saved counts"
                    )
                arrays["gap"].append(gap)
                arrays[f"{model}, {name}"].append(predicted)
        arrays["scenes"].append(scene)
        picture = true_color(sample.image, TRUE_COLOR_BANDS)
        arrays["picture"].append(np.round(255 * picture).astype(np.uint8))
        arrays["annotated"].append(annotated.astype(np.int8))
    return {name: np.array(values) for name, values in arrays.items()}


def save(arrays: Mapping[str, np.ndarray], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    return path


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


# ---- the figure ----------------------------------------------------------------------

WIDTH = 7.16  # two columns of the IEEE, inches
CLASS_COLORS = {"Clear": "#e6e6e0", "Cloud": "#8fbfe0", "Shadow": "#46376f"}
CHANGE_COLORS = {
    "Clear pixel lost": "#c0481b",
    "Cloud or shadow recovered": "#1c5cab",
    "Already removed as cloud": "#c9a227",
}
COLUMNS = ("Image", "Annotation", "Without the constant", "With the constant", "What changed")
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 8, "pdf.fonttype": 42,
    "axes.titlelocation": "center", "axes.spines.top": True, "axes.spines.right": True,
    "figure.constrained_layout.use": False,
}


def changed(annotated: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Which pixels the constant turned into shadow: 1 clear lost, 2 cloud or shadow
    recovered, 3 already removed as cloud, 0 the others."""
    turned = (annotated >= 0) & (before != after)
    kept = before == sweep.CLEAR
    out = np.zeros(annotated.shape, dtype=np.uint8)
    out[turned & kept & (annotated == sweep.CLEAR)] = 1
    out[turned & kept & (annotated > sweep.CLEAR)] = 2
    out[turned & ~kept] = 3
    return out


def table_scenes(arrays: Mapping[str, np.ndarray], picked: pd.DataFrame) -> pd.DataFrame:
    """The two scores of each scene and model without and with the constant, in %, and what
    the constant changed, in % of the patch."""
    rows = {}
    for i, scene in enumerate(arrays["scenes"]):
        annotated = arrays["annotated"][i]
        for model, label in FIGURE_MODELS.items():
            before, after = (arrays[f"{model}, {name}"][i] for name in ("without", "with"))
            row = {"group": picked.set_index("scene").loc[scene, "group"]}
            for name, predicted in (("without", before), ("with", after)):
                counts = confusion(annotated, predicted)
                for target in ("shadow", "mask"):
                    row[f"{target} score, {name}"] = float(_patch_boa(counts, target))
            kinds = changed(annotated, before, after)
            for kind, name in enumerate(CHANGE_COLORS, start=1):
                row[name] = 100 * float((kinds == kind).sum() / (annotated >= 0).sum())
            rows[str(scene), label] = row
    return pd.DataFrame(rows).T.infer_objects().rename_axis(["scene", "model"])


def _painted(classes: np.ndarray, colors: Sequence[str]) -> np.ndarray:
    return np.array([to_rgb(c) for c in colors])[classes]


def figure(arrays: Mapping[str, np.ndarray], picked: pd.DataFrame, model: str = OURS) -> Figure:
    """One row per scene: picture, annotation, the map without and with the constant, and
    the pixels that changed over the greyed picture."""
    table = table_scenes(arrays, picked).xs(FIGURE_MODELS[model], level="model")
    shares = picked.set_index("scene")["group share"]
    count = len(table)
    height = 0.75 + 1.78 * count
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(count, len(COLUMNS), figsize=(WIDTH, height), squeeze=False)
        fig.subplots_adjust(
            left=0.005, right=0.995, top=1 - 0.6 / height, bottom=0.42 / height,
            wspace=0.04, hspace=0.27,
        )
        for i, (scene, row) in enumerate(table.iterrows()):
            annotated = arrays["annotated"][i]
            before, after = (arrays[f"{model}, {name}"][i] for name in ("without", "with"))
            picture = arrays["picture"][i] / 255
            grey = 0.45 + 0.5 * picture.mean(axis=-1, keepdims=True).repeat(3, axis=-1)
            kinds = changed(annotated, before, after)
            marks = _painted(kinds, ["w", *CHANGE_COLORS.values()])
            over = np.where(kinds[..., None] > 0, marks, grey)
            classes = list(CLASS_COLORS.values())
            label = np.where(
                (annotated >= 0)[..., None], _painted(np.maximum(annotated, 0), classes), 1.0
            )
            panels = [picture, label, _painted(before, classes), _painted(after, classes), over]
            for j, (ax, panel) in enumerate(zip(axes[i], panels, strict=True)):
                ax.imshow(panel, interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set(color="0.6", linewidth=0.5)
                if i == 0:
                    ax.set_title(COLUMNS[j], pad=27)
            axes[i, 0].text(
                0, 1.03,
                f"{'abcdefgh'[i]}  {row['group'].capitalize()}\n{shares[scene]:.1f}% of patches",
                transform=axes[i, 0].transAxes, va="bottom", fontsize=8, fontweight="bold",
            )
            for ax, name in ((axes[i, 2], "without"), (axes[i, 3], "with")):
                scores = [row[f"{target} score, {name}"] for target in ("shadow", "mask")]
                ax.text(0.5, 1.03, "Shadow {:.1f}\nMask {:.1f}".format(*scores),
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
            axes[i, 4].text(
                0.5, 1.03, f"Lost {row['Clear pixel lost']:.1f}%\n"
                f"Recovered {row['Cloud or shadow recovered']:.1f}%",
                transform=axes[i, 4].transAxes, ha="center", va="bottom", fontsize=8,
            )
        handles = [
            Patch(facecolor=color, edgecolor="0.5", linewidth=0.5, label=name)
            for name, color in (CLASS_COLORS | CHANGE_COLORS).items()
        ]
        fig.legend(handles=handles, loc="lower center", ncols=len(handles), frameon=False,
                   handlelength=1.1, columnspacing=1.1, handletextpad=0.4)
    plt.close(fig)
    return fig
