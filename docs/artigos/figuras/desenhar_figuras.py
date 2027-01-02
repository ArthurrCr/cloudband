"""Figures 1 to 6 and S1 to S7 of article 1, drawn from the files in docs/results.

    python docs/artigos/figuras/desenhar_figuras.py [output folder]

Vector PDF, two IEEE columns wide (7.16 in), text of 7.5 pt or more, fonts embedded.
Figures 4 and S2 hold pictures (600 dpi) and need the cloudband package installed.
The captions are in legendas.md.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
WIDTH = 7.16

BLUE, RUST = "#1c5cab", "#a8431b"  # the shadow score and the score of the mask
OURS, THEIRS = "#4a3a78", "#1b7f6b"  # networks trained here and published versions
OTHERS = "#b0620a"  # published networks of other families
DASHES = ["-", (0, (5, 1.6)), (0, (1.2, 1.4)), (0, (5, 1.4, 1.2, 1.4))]
TRAINED = ["OCM ensemble", "RegNetY U-Net", "ConvNeXt V2 U-Net", "Swin-T UPerNet"]
PUBLISHED = [f"OmniCloudMask {v}" for v in ("1.0", "2.0", "3.0", "4.0")]
ENSEMBLE = "OCM 13 bands (ensemble)"
NETWORKS = {
    ENSEMBLE: "U-Net ensemble",
    "regnety 13 bands": "RegNetY U-Net",
    "convnext 13 bands": "ConvNeXt V2 U-Net",
    "Swin-T + UPerNet 13 bands": "Swin-T UPerNet",
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False,
    "pdf.fonttype": 42, "figure.constrained_layout.use": True,
}


def letter(ax, text, dx):
    ax.annotate(text, (0, 1), (dx, 5), xycoords="axes fraction", textcoords="offset points",
                fontsize=10, fontweight="bold", va="bottom", ha="left", annotation_clip=False)


def _interval(ax, rows, y, marker, color, label=None, value="diff"):
    ax.errorbar(rows[value], y, xerr=[rows[value] - rows["ci95 low"], rows["ci95 high"] - rows[value]],
                fmt=marker, ms=4.6, color=color, mec="white", mew=0.5, elinewidth=1.1, label=label)


def figure_1():
    """The same constant, read on two columns of the benchmark and on the clear pixels."""
    shadow = pd.read_csv(RESULTS / "bias-curves.csv")
    shadow = shadow[shadow["class"] == "shadow"].set_index("model")
    mask = pd.read_csv(RESULTS / "bias-curves-final-mask.csv").set_index("model")
    gain, final = (
        pd.read_csv(RESULTS / name).query("metric == 'median BOA'").set_index(["setting", "model"])
        for name in ("significance-gain.csv", "final-mask.csv")
    )
    clear = pd.read_csv(RESULTS / "clear-pixel-cost.csv")
    clear = clear.query("quantity == 'clear pixels removed'").set_index(["setting", "model"])
    groups = [
        ("CloudSEN12+, trained here", "shadow, 13 bands", list(NETWORKS)),
        ("CloudSEN12+, published", "shadow, OmniCloudMask", [f"{v} (library)" for v in PUBLISHED]),
        ("KappaSet, trained here", "shadow, KappaSet", list(NETWORKS)),
    ]
    order, y, position, edges = [], [], 0.0, []
    for title, setting, models in groups:
        edges.append((title, position))
        position += 0.95
        for model in models:
            order.append((setting, model))
            y.append(position)
            position += 0.8
        position += 0.35
    y = np.array(y)

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 4.6), width_ratios=(1.05, 1.15, 0.9))
    chosen = pd.read_csv(RESULTS / "bias-curves-chosen.csv").query("`class` == 'shadow'")
    for model, dash in (("OCM ensemble", "-"), ("OmniCloudMask 4.0", (0, (5, 1.6)))):
        library = ENSEMBLE if model == TRAINED[0] else f"{model} (library)"
        at = chosen.set_index("model").loc[model, "bias"]
        for curves, name, color, marker in ((shadow, model, BLUE, "o"), (mask, library, RUST, "s")):
            line = curves.loc[name]
            line = line[line["bias"].between(-0.5, 3)]
            a.plot(line["bias"], line["median BOA"], color=color, ls=dash, lw=1.3)
            a.plot(at, np.interp(at, line["bias"], line["median BOA"]), marker, ms=4.8, color=color,
                   mec="white", mew=0.6, zorder=5)
    a.axvline(0, color="0.75", lw=0.8, zorder=0)
    a.set(xlabel="Constant added to the\nshadow log-probability", ylabel="Median balanced accuracy (%)",
          xlim=(-0.55, 3.05), xticks=range(4), ylim=(84.5, 95))
    a.grid(axis="y", color="0.92", lw=0.6)
    a.set_axisbelow(True)
    handles = [
        plt.Line2D([], [], color=BLUE, marker="o", ms=4.8, mec="white", label="Shadow score"),
        plt.Line2D([], [], color=RUST, marker="s", ms=4.8, mec="white", label="Mask score"),
        plt.Line2D([], [], color="0.3", ls="-", label="U-Net ensemble"),
        plt.Line2D([], [], color="0.3", ls=(0, (5, 1.6)), label="OmniCloudMask 4.0"),
        plt.Line2D([], [], ls="", marker="o", ms=4.6, mfc="white", mec="0.25", mew=1,
                   label="Without the constant (c)"),
        plt.Line2D([], [], ls="", marker="o", ms=4.6, color="0.25", label="With the shadow-optimal constant (c)"),
    ]

    b.axvline(0, color="0.6", lw=0.8, zorder=0)
    _interval(b, gain.loc[order], y - 0.13, "o", BLUE)
    _interval(b, final.loc[order], y + 0.13, "s", RUST)
    b.set(xlabel="Change in median balanced\naccuracy (points)", xlim=(-4.8, 6), xticks=range(-4, 7, 2))
    c.hlines(y, clear.loc[order, "before"], clear.loc[order, "after"], color="0.6", lw=1.2, zorder=1)
    c.plot(clear.loc[order, "before"], y, "o", ms=4.6, mfc="white", mec="0.25", mew=1)
    c.plot(clear.loc[order, "after"], y, "o", ms=4.6, color="0.25")
    c.set(xlabel="Clear pixels removed\nby the mask (%)", xlim=(3, 19.5), xticks=range(5, 20, 5))
    for ax in (b, c):
        ax.set_ylim(position - 0.4, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
    labels = [NETWORKS.get(model, model.replace(" (library)", "")) for _, model in order]
    b.set_yticks([*y, *(at for _, at in edges)], [*labels, *(title for title, _ in edges)])
    for tick, (title, _) in zip(b.get_yticklabels()[len(y):], edges):
        tick.set_fontweight("bold")
    c.set_yticks([])
    for ax, name in ((a, "a"), (b, "b"), (c, "c")):
        letter(ax, name, -12)
    fig.legend(handles=handles, loc="outside lower center", ncols=3, handlelength=2.6,
               columnspacing=1.6)
    return fig


def figure_2():
    """Thirteen published models in the two scores, and what the constant does to their places."""
    levels = pd.read_csv(RESULTS / "families-levels.csv").set_index("model")
    places = pd.read_csv(RESULTS / "families-places.csv").set_index("model")
    short = {"DTACSNet 4 bands": "DTACSNet"}
    short |= {name: name.replace(" (library)", "") for name in levels.index if "library" in name}
    levels = levels.sort_values("shadow", ascending=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH - 0.08, 3.9), width_ratios=(1, 1.25))

    y = -np.arange(len(levels))
    for score, marker, color, shift in (("shadow", "o", BLUE, 0.15), ("mask", "s", RUST, -0.15)):
        low, high = (levels[score] - levels[f"{score} low"], levels[f"{score} high"] - levels[score])
        a.errorbar(levels[score], y + shift, xerr=[low, high], fmt=marker, ms=4.6, color=color,
                   mec="white", mew=0.5, elinewidth=1.1, label=f"{score.capitalize()} score")
    a.set_yticks(y, [short.get(name, name) for name in levels.index])
    a.tick_params(axis="y", length=0)
    a.set(xlabel="Median balanced accuracy (%)", xlim=(48, 96), ylim=(-12.7, 0.7),
          xticks=range(50, 91, 10))
    a.grid(axis="x", color="0.92", lw=0.6)
    a.set_title("As distributed")

    best = levels["shadow"].max()
    b.axhline(best, color="0.45", lw=1, ls=(0, (1.2, 1.4)), zorder=0)
    b.annotate("Highest shadow score\nas distributed", (86.15, best), (0, 2),
               textcoords="offset points", fontsize=7.5, color="0.3", va="bottom")
    spots = {  # where each name goes, from the square of the model with its constant
        "OmniCloudMask 1.0 (library)": (4, 4, "left"), "OmniCloudMask 2.0 (library)": (-4, 4, "right"),
        "OmniCloudMask 3.0 (library)": (-5, -8, "right"), "OmniCloudMask 4.0 (library)": (-4, 4, "right"),
        "UNetMobV2 V1": (6, -3, "left"), "UNetMobV2 V2": (0, 5, "left"),
        "DTACSNet 4 bands": (6, -3, "left"), "CloudS2Mask": (6, -2, "left"),
    }
    for name, row in places.iterrows():
        color = THEIRS if "OmniCloudMask" in name else OTHERS
        start = (row["mask, without"], row["shadow, without"])
        end = (row["mask, with"], row["shadow, with"])
        b.annotate("", end, start, arrowprops=dict(arrowstyle="-", color=color, lw=1, alpha=0.7))
        b.plot(*start, "o", ms=5, mfc="white", mec=color, mew=1.1, zorder=3)
        b.plot(*end, "s", ms=5, color=color, mec="white", mew=0.5, zorder=4)
        dx, dy, side = spots[name]
        b.annotate(short.get(name, name).split("Mask ")[-1].split("V2 ")[-1], end, (dx, dy), textcoords="offset points", fontsize=7.5,
                   ha=side, color=color)
    b.plot(levels.loc["SEnSeIv2", "mask"], levels.loc["SEnSeIv2", "shadow"], "D", ms=4.6,
           color="0.35", zorder=3)
    b.annotate("SEnSeIv2", levels.loc["SEnSeIv2", ["mask", "shadow"]].to_numpy(float), (6, -2),
               textcoords="offset points", fontsize=7.5, color="0.35")
    b.set(xlabel="Mask score (%)", ylabel="Shadow score (%)", xlim=(86, 93.6), ylim=(84, 95.2),
          yticks=range(84, 96, 2))
    b.grid(color="0.92", lw=0.6)
    b.set_title("After the shadow-optimal constant")
    for ax, name in ((a, "a"), (b, "b")):
        ax.set_axisbelow(True)
        letter(ax, name, -14)
    handles, _ = a.get_legend_handles_labels()
    handles += [
        plt.Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="0.25", mew=1.1,
                   label="As distributed (b)"),
        plt.Line2D([], [], ls="", marker="s", ms=5, color="0.25", label="With the constant (b)"),
        plt.Line2D([], [], color=THEIRS, lw=2, label="OmniCloudMask 1.0 to 4.0 (b)"),
        plt.Line2D([], [], color=OTHERS, lw=2, label="Other networks (b; V1, V2: UNetMobV2)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, columnspacing=1.6,
               handletextpad=0.4)
    return fig


def figure_3():
    """What the shadow score gains and the mask loses along the constant, and where."""
    path = pd.read_csv(RESULTS / "trade-off-path.csv")
    changes = pd.read_csv(RESULTS / "trade-off-changes.csv")
    changes = changes.pivot(index=["constant", "setting", "model"], columns="score", values="diff")
    bias = pd.read_csv(RESULTS / "trade-off-changes.csv").groupby(
        ["constant", "setting", "model"])["bias"].first()
    loss = pd.read_csv(RESULTS / "trade-off-loss.csv").query("training == '30 epochs, 5 seeds'")
    loss = loss.pivot(index="model", columns="score", values="diff")
    by_clear = pd.read_csv(RESULTS / "trade-off-by-clear.csv")
    far, near = "best shadow score", "mask loss up to 0.5"

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 3.5), width_ratios=(1.25, 0.85, 1.25))
    planes = [
        (a, "CloudSEN12+", ("shadow, 13 bands", "shadow, OmniCloudMask"), (-0.2, 5)),
        (b, "KappaSet", ("shadow, KappaSet",), (-0.1, 2.6)),
    ]
    for ax, title, settings, limits in planes:
        ax.axhline(0, color="0.6", lw=0.8, zorder=0)
        for setting in settings:
            color = THEIRS if "OmniCloudMask" in setting else OURS
            for model, line in path[path["setting"] == setting].groupby("model"):
                line = line[line["bias"] <= bias[far, setting, model] + 0.05]
                ax.plot(line["shadow"], line["mask"], color=color, lw=0.9, alpha=0.75)
                for constant, marker, face in ((near, "o", "white"), (far, "s", color)):
                    at = changes.loc[(constant, setting, model)]
                    ax.plot(at["shadow"], at["mask"], marker, ms=4.8, mfc=face, mec=color, mew=1,
                            zorder=4)
        ax.set(xlim=limits, ylim=(-3.8, 0.6), xlabel="Change in the\nshadow score (points)")
        ax.set_title(title)
        ax.grid(color="0.92", lw=0.6)
        ax.set_axisbelow(True)
    a.plot(loss["shadow"], loss["mask"], "^", ms=5.8, color="#d08a00", mec="black", mew=0.5, zorder=5)
    a.set_ylabel("Change in the mask score (points)")
    a.set_xticks(range(6))
    b.set_xticks(range(3))

    groups = ["0-10", "10-25", "25-50", "50-75", "75-100"]
    models = [*((m, OURS) for m in NETWORKS), *((f"{v} (library)", THEIRS) for v in PUBLISHED)]
    c.axhline(0, color="0.6", lw=0.8, zorder=0)
    for i, (model, color) in enumerate(models):
        rows = by_clear[(by_clear["model"] == model) & (by_clear["setting"] != "shadow, KappaSet")]
        rows = rows.set_index("clear sky (%)").loc[groups]
        c.errorbar(np.arange(5) + (i - 3.5) * 0.09, rows["diff"],
                   yerr=[rows["diff"] - rows["ci95 low"], rows["ci95 high"] - rows["diff"]],
                   fmt="osD^"[i % 4], ms=3.4, color=color, mec="white", mew=0.3, elinewidth=0.7)
    c.set_xticks(range(5), [g.replace("-", "\u2013") for g in groups])
    c.set(xlabel="Clear sky in the patch (%)", ylabel="Change in the mask score (points)")
    c.set_title("CloudSEN12+, by patch")
    c.tick_params(axis="x", length=0)
    c.grid(axis="y", color="0.92", lw=0.6)
    c.set_axisbelow(True)
    for ax, name in ((a, "a"), (b, "b"), (c, "c")):
        letter(ax, name, -14)
    handles = [
        plt.Line2D([], [], color=OURS, lw=2, label="Trained here"),
        plt.Line2D([], [], color=THEIRS, lw=2, label="OmniCloudMask 1.0 to 4.0"),
        plt.Line2D([], [], ls="", marker="o", ms=4.8, mfc="white", mec="0.25",
                   label="Limited constant"),
        plt.Line2D([], [], ls="", marker="s", ms=4.8, color="0.25", label="Shadow-optimal constant"),
        plt.Line2D([], [], ls="", marker="^", ms=5.8, color="#d08a00", mec="black", mew=0.5,
                   label="Focal Tversky, no constant"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, columnspacing=1.6)
    return fig


def figure_s5():
    """What a more precise model earns at the same recall."""
    table = pd.read_csv(RESULTS / "exact-recall.csv")
    pairs = [
        ("OmniCloudMask 3.0 vs 2.0", "OmniCloudMask 3.0 (library) - OmniCloudMask 2.0 (library)"),
        ("OmniCloudMask 4.0 vs 1.0", "OmniCloudMask 4.0 (library) - OmniCloudMask 1.0 (library)"),
    ]
    series = [
        ("precision", "Precision", RUST, "s", -0.6),
        ("median BOA", "Median balanced accuracy", BLUE, "o", 0.0),
        ("BOA of all pixels", "Balanced accuracy of all pixels", "0.3", "D", 0.6),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
    for ax, name, (title, pair) in zip(axes, "ab", pairs):
        ax.axhline(0, color="0.6", lw=0.8, zorder=0)
        for metric, label, color, marker, shift in series:
            rows = table[(table["comparison"] == pair) & (table["metric"] == metric)]
            ax.errorbar(rows["recall"] + shift, rows["diff"],
                        yerr=[rows["diff"] - rows["ci95 low"], rows["ci95 high"] - rows["diff"]],
                        fmt=marker, ms=4.6, color=color, mec="white", mew=0.5, elinewidth=1.1,
                        label=label)
        ax.set(xlabel="Shadow recall of both models (%)", xticks=range(70, 91, 5), ylim=(-2.6, 8.8))
        ax.set_title(title)
        ax.grid(axis="y", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
        letter(ax, name, -14)
    axes[0].set_ylabel("Difference (points)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, handletextpad=0.4)
    return fig


def figure_s7():
    """Which constant is worth it, for each price of a contaminated pixel left in the mask."""
    table = pd.read_csv(RESULTS / "cost-by-price.csv")
    table = table[(table["setting"] != "shadow, KappaSet") & table["price"].between(0.5, 10.2)]
    prices = pd.read_csv(RESULTS / "cost-curve-prices.csv")
    of_mask = prices.query(
        "setting == 'shadow, 13 bands' and which == 'implied by the valid/invalid column'"
    )["price"].iloc[0]
    middle = table.groupby("price").median(numeric_only=True)

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.3))
    lines = [
        (a, "as trained", "0.25", "-", "Unmodified model"),
        (a, "best shadow BOA", BLUE, "-", "Shadow-optimal constant"),
        (b, "bias of lowest cost", RUST, "-", "Constant of lowest cost"),
    ]
    for ax, column, color, dash, label in lines:
        for _, rows in table.groupby(["setting", "model"]):
            ax.plot(rows["price"], rows[column], color=color, lw=0.6, alpha=0.4)
        ax.plot(middle.index, middle[column], color=color, ls=dash, lw=2, label=label)
    for ax in (a, b):
        ax.axvline(of_mask, color="0.45", lw=1.1, ls=(0, (1.2, 1.4)), zorder=0,
                   label="Price implied by valid/invalid, all pixels" if ax is a else None)
        ax.set_xscale("log")
        ax.set(xlim=(0.5, 10), xlabel="Clear pixels one accepts to lose\nper contaminated pixel removed")
        ax.set_xticks([0.5, 1, 2, 3, 5, 10], ["0.5", "1", "2", "3", "5", "10"])
        ax.minorticks_off()
        ax.grid(axis="y", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
    a.set(ylabel="Cost of the mask above\nthe lowest possible (%)", ylim=(0, 45))
    b.set(ylabel="Constant added to the\nshadow log-probability", ylim=(-1.1, 4.3))
    letter(a, "a", -14)
    letter(b, "b", -14)
    handles, labels = (x + y for x, y in zip(*(ax.get_legend_handles_labels() for ax in (a, b))))
    fig.legend(handles, labels, loc="outside lower center", ncols=2, handlelength=2.4,
               columnspacing=1.6)
    return fig


def figure_5():
    """The constant on shadow against widening the mask and against one constant on the whole
    contamination."""
    path = pd.read_csv(RESULTS / "dilation-path.csv")
    same = pd.read_csv(RESULTS / "dilation-same-clear.csv")
    names = {**NETWORKS, **{f"{v} (library)": v for v in PUBLISHED}}
    groups = [("CloudSEN12+", "joint-same-clear.csv", "joint-cost.csv", list(names)),
              ("KappaSet", "joint-kappaset-same-clear.csv", "joint-kappaset-cost.csv",
               list(names)[:6])]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH - 0.08, 4.5), width_ratios=(1.15, 1, 1))

    for model, color in ((ENSEMBLE, OURS), ("OmniCloudMask 4.0 (library)", THEIRS)):
        line = path[path["model"] == model]
        points = same[(same["model"] == model) & (same["metres"] <= 60)]
        a.plot(line["clear removed (%)"], line["contamination left (%)"], color=color, lw=1.4)
        a.plot(points["clear removed (%)"], points["contamination left, dilation (%)"], "o",
               ms=4.8, mfc="white", mec=color, mew=1.1, zorder=3)
        a.plot(line["clear removed (%)"].iloc[0], line["contamination left (%)"].iloc[0], "s",
               ms=4.8, color=color, zorder=4)
    a.set(xlim=(4, 12.4), ylim=(3, 7.8), xlabel="Clear pixels removed (%)",
          ylabel="Cloud and shadow left in (%)")
    a.grid(color="0.92", lw=0.6)

    ticks, labels, heads, position = [], [], [], 0.0
    for title, left, costs, models in groups:
        ticks.append(position)
        labels.append(title)
        heads.append(len(labels) - 1)
        y = np.array([position - 1 - i for i in range(len(models))])
        ticks += list(y)
        labels += [names[m] for m in models]
        position = y[-1] - 1.4
        found = pd.read_csv(RESULTS / left).set_index(["way", "model"])
        for way, marker, color, shift in (("sum of the probabilities", "D", BLUE, 0.17),
                                          ("dilation", "o", RUST, -0.17)):
            _interval(b, found.loc[way].loc[models], y + shift, marker, color)
        found = pd.read_csv(RESULTS / costs).query(
            "comparison == 'sum of the probabilities - dilation'"
        ).copy()
        for column in ("diff", "ci95 low", "ci95 high"):
            found[column] *= 100 / found["cost, dilation"]
        for price, marker, color, shift in ((2, "^", "#7aa3dc", 0.17), (3, "D", BLUE, -0.17)):
            _interval(c, found[found["price"] == price].set_index("model").loc[models],
                      y + shift, marker, color)
    b.set(xlim=(-0.98, 0.62), xticks=[-0.5, 0, 0.5],
          xlabel="Cloud and shadow left in,\nminus the constant on\nshadow (percentage points)")
    c.set(xlim=(-28, 5), xticks=[-20, -10, 0],
          xlabel="Cost of the constant on\nall contaminated classes,\nminus dilation (%)")
    for ax in (b, c):
        ax.axvline(0, color="0.6", lw=0.8, zorder=0)
        ax.set_ylim(position + 0.8, 0.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="0.92", lw=0.6)
    b.set_yticks(ticks, labels)
    for head in heads:
        b.get_yticklabels()[head].set_fontweight("bold")
    c.set_yticks(ticks, [])
    for ax in (a, b, c):
        ax.set_axisbelow(True)
    letter(a, "a", -14)
    letter(b, "b", -14)
    letter(c, "c", -10)
    handles = [
        plt.Line2D([], [], color=OURS, lw=2, label="U-Net ensemble (a)"),
        plt.Line2D([], [], color=THEIRS, lw=2, label="OmniCloudMask 4.0 (a)"),
        plt.Line2D([], [], ls="", marker="s", ms=4.8, color="0.25", label="Unmodified mask (a)"),
        plt.Line2D([], [], ls="", marker="o", ms=4.8, mfc="white", mec="0.25", mew=1.1,
                   label="Dilation, 10 to 60 m (a)"),
        plt.Line2D([], [], ls="", marker="o", ms=4.8, color=RUST, label="Dilation (b)"),
        plt.Line2D([], [], ls="", marker="D", ms=4.8, color=BLUE,
                   label="All contaminated classes (b)"),
        plt.Line2D([], [], ls="", marker="^", ms=4.8, color="#7aa3dc", label="Price of 2 (c)"),
        plt.Line2D([], [], ls="", marker="D", ms=4.8, color=BLUE, label="Price of 3 (c)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, columnspacing=1.2,
               handletextpad=0.5)
    return fig


def figure_6():
    """What the constant does to a cloud-free image made with the mask."""
    recipes = pd.read_csv(RESULTS / "composite-recipes.csv")
    recipes = recipes[recipes["measure"] == "distance (points of reflectance)"].copy()
    views = pd.read_csv(RESULTS / "composite-views.csv").query(
        "mask == 'best shadow score' and reference == 'annotated mask'"
    ).copy()
    for table in (recipes, views):  # from points (0.01) to thousandths of reflectance
        table[["diff", "ci95 low", "ci95 high"]] *= 10
    regions = pd.read_csv(RESULTS / "composite-regions.csv").set_index("model")
    names = {**NETWORKS, **{f"{v} (library)": v for v in PUBLISHED}}
    places = {model: -i for i, model in enumerate(names)}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH - 0.08, 3.7), width_ratios=(1.05, 1.25, 0.85))

    for recipe, marker, color, shift in (
        ("mask loss up to 0.5", "D", "0.6", 0.17), ("best shadow score", "D", "0.2", -0.17)
    ):
        rows = recipes[recipes["mask"] == recipe].set_index("model").loc[list(names)]
        _interval(a, rows, [places[m] + shift for m in rows.index], marker, color)
    a.set_yticks(list(places.values()), list(names.values()))
    a.set(xlabel="Change in distance to the\nreference ($10^{-3}$ reflectance)", xlim=(-0.3, 2.25))
    a.set_xticks([0, 1, 2])

    for i, (model, label) in enumerate(names.items()):
        rows = views[views["model"] == model]
        b.errorbar(
            rows["clear dates"] + (i - 3.5) * 0.09, rows["diff"],
            yerr=[rows["diff"] - rows["ci95 low"], rows["ci95 high"] - rows["diff"]],
            fmt="osD^"[i % 4], ms=3.8, color=OURS if i < 4 else THEIRS, mec="white", mew=0.4,
            elinewidth=0.8, label=label,
        )
    b.axhline(0, color="0.6", lw=0.8, zorder=0)
    b.set(xlabel="Clear dates of the pixel,\nout of five", xticks=range(1, 6), ylim=(-5, 5),
          ylabel="Change in distance ($10^{-3}$ reflectance)")
    b.tick_params(axis="x", length=0)

    at = [places[m] for m in names]
    c.plot(regions.loc[list(names), "shadow score right (%)"], at, "o", ms=4.8, color=BLUE,
           mec="white", mew=0.5)
    c.plot(regions.loc[list(names), "mask score right (%)"], at, "s", ms=4.8, color=RUST,
           mec="white", mew=0.5)
    c.set(xlabel="Regions where the score\nand the image agree (%)", xlim=(0, 100))
    c.set_xticks([0, 50, 100])
    c.set_yticks(at, [])
    for ax in (a, c):
        ax.set_ylim(-7.6, 0.6)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
    a.axvline(0, color="0.6", lw=0.8, zorder=0)
    b.grid(axis="y", color="0.92", lw=0.6)
    b.set_axisbelow(True)
    letter(a, "a", -14)
    letter(b, "b", -14)
    letter(c, "c", -10)
    handles = [
        plt.Line2D([], [], ls="", marker="D", ms=4.6, color="0.6", label="Limited constant (a)"),
        plt.Line2D([], [], ls="", marker="D", ms=4.6, color="0.2",
                   label="Shadow-optimal constant (a)"),
        plt.Line2D([], [], ls="", marker="o", ms=4.8, color=BLUE, label="Shadow score (c)"),
        plt.Line2D([], [], ls="", marker="s", ms=4.8, color=RUST, label="Mask score (c)"),
        *(plt.Line2D([], [], ls="", marker="osD^"[i % 4], ms=4.4, label=f"{label} (b)",
                     color=OURS if i < 4 else THEIRS) for i, label in enumerate(names.values())),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, columnspacing=1.4,
               handletextpad=0.3)
    return fig


def figure_s1():
    curves = pd.read_csv(RESULTS / "bias-curves.csv")
    chosen = pd.read_csv(RESULTS / "bias-curves-chosen.csv")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.3), sharex=True)
    panels = [
        ("shadow", "median BOA", "Median balanced accuracy,\nshadow (%)", (80, 96)),
        ("cloud", "median BOA", "Median balanced accuracy,\ncloud (%)", (80, 96)),
        ("shadow", "precision", "Precision, shadow (%)", (40, 96)),
        ("shadow", "F1", "F1, shadow (%)", (58, 84)),
    ]
    for ax, name, (target, metric, label, limits) in zip(axes.flat, "abcd", panels):
        ax.axvline(0, color="0.75", lw=0.8, zorder=0)
        groups = [(TRAINED, OURS, "o"), (PUBLISHED, THEIRS, "s")]
        for models, color, marker in groups:
            for model, dash in zip(models, DASHES):
                line = curves[(curves["class"] == target) & (curves["model"] == model)]
                if line.empty:
                    continue
                line = line[line["bias"].between(-1, 3)]
                ax.plot(line["bias"], line[metric], color=color, ls=dash, lw=1.2,
                        label=model.replace("OCM", "U-Net"))
                at = chosen[(chosen["class"] == target) & (chosen["model"] == model)]
                ax.plot(at["bias"], at[metric], marker, ms=4.6, color=color, mec="white", mew=0.6,
                        zorder=5)
        ax.set(ylabel=label, xlabel=f"Constant added to the {target} log-probability", ylim=limits,
               xlim=(-1.05, 3.05), xticks=range(-1, 4))
        ax.tick_params(labelbottom=True)
        ax.grid(axis="y", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
        letter(ax, name, -30)
    for ax in axes[0]:
        ax.set_yticks(range(80, 97, 4))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside lower center", ncols=4, handlelength=2.6, columnspacing=1.4)
    return fig


def figure_s6():
    table = pd.read_csv(RESULTS / "boa-price-by-share.csv")
    networks = {
        "regnety 13 bands": ("RegNetY U-Net", "o", "#1c5cab"),
        "convnext 13 bands": ("ConvNeXt V2 U-Net", "s", "#5b9bd5"),
        ENSEMBLE: ("U-Net ensemble", "D", "#12324f"),
        "Swin-T + UPerNet 13 bands": ("Swin-T UPerNet", "^", "#c8661b"),
    }
    settings = [
        ("cloud, CloudSEN12+ test", "Cloud, CloudSEN12+"),
        ("shadow, CloudSEN12+ test", "Shadow, CloudSEN12+"),
        ("shadow, KappaSet", "Shadow, KappaSet"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.1), sharex=True, sharey=True)
    for ax, name, (setting, title) in zip(axes, "abc", settings):
        ax.plot([-2.5, 5.2], [-2.5, 5.2], "--", color="0.5", lw=0.9, zorder=0,
                label="Expected = best")
        ax.axhline(0, color="0.88", lw=0.7, zorder=0)
        ax.axvline(0, color="0.88", lw=0.7, zorder=0)
        for i, (network, (label, marker, color)) in enumerate(networks.items()):
            rows = table[(table["setting"] == setting) & (table["network"] == network)]
            best = rows["best bias"]
            spread = [(best - rows["lowest seed"]).clip(lower=0),
                      (rows["highest seed"] - best).clip(lower=0)]
            ax.errorbar(rows["expected bias"] + (i - 1.5) * 0.13, best, yerr=spread, fmt=marker,
                        ms=4, color=color, mec="white", mew=0.4, elinewidth=0.7, label=label)
        ax.set(xlim=(-3, 5.7), ylim=(-2.8, 5.6), xticks=range(-2, 6), yticks=range(-2, 6))
        ax.set_title(title)
        letter(ax, name, -14)
    axes[1].set_xlabel("Constant expected from how rare the class is")
    axes[0].set_ylabel("Constant with the highest\nmedian balanced accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, handletextpad=0.4,
               columnspacing=1.2)
    return fig


def _row(file, metric, **where):
    table = pd.read_csv(RESULTS / file)
    keep = table["metric"] == metric
    for column, value in where.items():
        keep &= table[column.replace("_", " ")] == value
    (_, row), = table[keep].iterrows()
    return row["diff"], row["ci95 low"], row["ci95 high"]


def figure_s4():
    versions, exact = "boa-price-published-at-equal-recall.csv", "exact-recall.csv"
    networks = "operating-point-architecture-at-equal-recall.csv"
    losses = "operating-point-loss-at-equal-recall.csv"
    kappaset = "boa-price-kappaset-apart-loss-at-equal-recall.csv"
    rows = [
        ("OmniCloudMask 2.0 vs 1.0\n(new backbone, same data)", versions,
         {"OmniCloudMask": "2.0 - 1.0"}, "point", ("as published", (exact, "OmniCloudMask 2.0 (library) - OmniCloudMask 1.0 (library)"))),
        ("OmniCloudMask 3.0 vs 2.0\n(same backbones, more data)", versions,
         {"OmniCloudMask": "3.0 - 2.0"}, "point", ("as published", (exact, "OmniCloudMask 3.0 (library) - OmniCloudMask 2.0 (library)"))),
        ("OmniCloudMask 4.0 vs 3.0\n(same backbones, more data)", versions,
         {"OmniCloudMask": "4.0 - 3.0"}, "point", ("as published", (exact, "OmniCloudMask 4.0 (library) - OmniCloudMask 3.0 (library)"))),
        ("U-Net ensemble vs Swin-T\n(trained here)", networks,
         {"OCM_-_Swin": "cross entropy"}, "point",
         ("as trained", (exact, f"{ENSEMBLE} - Swin-T + UPerNet 13 bands"))),
        ("Focal Tversky vs cross entropy\n(U-Net ensemble, CloudSEN12+)", losses,
         {"network": ENSEMBLE}, "cross_entropy", ("as trained", "equal recall")),
        ("Focal Tversky vs cross entropy\n(U-Net ensemble, KappaSet)", kappaset,
         {"network": ENSEMBLE}, "cross_entropy", ("as trained", "equal recall")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9), sharey=True)
    titles = ["As published or trained", "At the same shadow recall"]
    marks = [
        ("median BOA", "Median balanced accuracy", 0.15, "o", BLUE),
        ("precision", "Precision", -0.15, "s", RUST),
    ]
    for ax, name, which, title in zip(axes, "ab", (0, 1), titles):
        ax.axvline(0, color="0.6", lw=0.8, zorder=0)
        ax.axhline(-2.5, color="0.85", lw=0.7, zorder=0)
        for i, (_, file, where, column, points) in enumerate(rows):
            for metric, label, shift, marker, color in marks:
                if isinstance(points[which], tuple):
                    other, pair = points[which]
                    diff, low, high = _row(other, metric, comparison=pair, recall=80)
                else:
                    diff, low, high = _row(file, metric, **where, **{column: points[which]})
                ax.errorbar(diff, -i + shift, xerr=[[diff - low], [high - diff]], fmt=marker, ms=5,
                            color=color, mec="white", mew=0.5, elinewidth=1.1,
                            label=label if i == 0 else None)
        ax.set(xlim=(-7, 5.5), ylim=(-5.5, 0.5), xticks=range(-6, 5, 2),
               xlabel="Difference in shadow (percentage points)")
        ax.set_title(title)
        ax.tick_params(axis="y", length=0)
        letter(ax, name, -12)
    axes[0].set_yticks([-i for i in range(len(rows))], [row[0] for row in rows])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig


def _scenes(which):
    """The three scenes of E24, with the maps of one of the two models of the figure."""
    from cloudband.pipelines import scenes

    picked = pd.read_csv(RESULTS / "scene-chosen.csv")
    return scenes.figure(scenes.load(RESULTS / "scenes.npz"), picked, getattr(scenes, which))


def figure_4():
    """The constant on real scenes, with the ensemble trained here."""
    return _scenes("OURS")


def figure_s2():
    """The same scenes with OmniCloudMask 4.0."""
    return _scenes("PUBLISHED")


def figure_s3():
    """The change caused by the constant in the two scores, without the pixels near an edge."""
    table = pd.read_csv(RESULTS / "label-edges-scores.csv")
    table = table[
        (table["bias"] == "chosen on all pixels") & (table["pixels"] == "without the edges")
    ]
    widths = [0, 1, 2, 5]
    models = [
        *((name, label, OURS) for name, label in NETWORKS.items()),
        *((f"{label} (library)", label, THEIRS) for label in PUBLISHED),
    ]
    panels = [
        ("shadow", "Shadow score", (0, 5.6)),
        ("mask of cloud and shadow", "Mask score", (-4, 0)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5))
    for ax, name, (score, title, limits) in zip(axes, "ab", panels):
        ax.axhline(0, color="0.6", lw=0.8, zorder=0)
        for i, (model, label, color) in enumerate(models):
            rows = table[(table["score"] == score) & (table["model"] == model)]
            rows = rows.set_index("width").loc[widths]
            ax.errorbar(
                np.arange(len(widths)) + (i - 3.5) * 0.095, rows["diff"],
                yerr=[rows["diff"] - rows["ci95 low"], rows["ci95 high"] - rows["diff"]],
                fmt="osD^"[i % 4], ms=4, color=color, mec="white", mew=0.4, elinewidth=0.8,
                label=label,
            )
        ax.set_xticks(range(len(widths)), ["None", *(str(10 * w) for w in widths[1:])])
        ax.tick_params(axis="x", length=0)
        ax.set(xlabel="Band left out on each side of a label edge (m)", ylim=limits,
               xlim=(-0.5, len(widths) - 0.5))
        ax.set_title(title)
        ax.grid(axis="y", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
        letter(ax, name, -14)
    axes[0].set_ylabel("Change in median balanced\naccuracy (points)")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside lower center", ncols=4, handletextpad=0.4, columnspacing=1.4)
    return fig


def main(folder=HERE):
    figures = {}
    with plt.rc_context(STYLE):
        for name, draw in (("1", figure_1), ("2", figure_2), ("3", figure_3), ("4", figure_4),
                           ("5", figure_5), ("6", figure_6), ("s1", figure_s1),
                           ("s2", figure_s2), ("s3", figure_s3), ("s4", figure_s4),
                           ("s5", figure_s5), ("s6", figure_s6), ("s7", figure_s7)):
            figures[name] = draw()
            figures[name].savefig(Path(folder) / f"fig{name}.pdf", dpi=600,
                                  metadata={"CreationDate": None})
    return figures


if __name__ == "__main__":
    main(*sys.argv[1:2])
