"""Figures 1 to 3 of article 1, drawn from the tables in docs/results.

    python docs/artigos/figuras/desenhar_figuras.py [output folder]

Vector PDF, two IEEE columns wide (7.16 in), text of 7.5 pt or more, fonts embedded.
The captions are in legendas.md.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
WIDTH = 7.16

BLUE, RUST = "#1c5cab", "#a8431b"
DASHES = ["-", (0, (5, 1.6)), (0, (1.2, 1.4)), (0, (5, 1.4, 1.2, 1.4))]
TRAINED = ["OCM ensemble", "RegNetY U-Net", "ConvNeXt V2 U-Net", "Swin-T UPerNet"]
PUBLISHED = [f"OmniCloudMask {v}" for v in ("1.0", "2.0", "3.0", "4.0")]
ENSEMBLE = "OCM 13 bands (ensemble)"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
    "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False,
    "pdf.fonttype": 42, "figure.constrained_layout.use": True,
}


def letter(ax, text, dx):
    ax.annotate(text, (0, 1), (dx, 5), xycoords="axes fraction", textcoords="offset points",
                fontsize=10, fontweight="bold", va="bottom", ha="left", annotation_clip=False)


def figure_1():
    curves = pd.read_csv(RESULTS / "bias-curves.csv")
    chosen = pd.read_csv(RESULTS / "bias-curves-chosen.csv")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.3), sharex=True)
    panels = [
        ("shadow", "median BOA", "Median BOA, shadow (%)", (80, 96)),
        ("cloud", "median BOA", "Median BOA, cloud (%)", (80, 96)),
        ("shadow", "precision", "Precision, shadow (%)", (40, 96)),
        ("shadow", "F1", "F1, shadow (%)", (58, 84)),
    ]
    for ax, name, (target, metric, label, limits) in zip(axes.flat, "abcd", panels):
        ax.axvline(0, color="0.75", lw=0.8, zorder=0)
        groups = [(TRAINED, BLUE, "o"), (PUBLISHED, RUST, "s")]
        for models, color, marker in groups:
            for model, dash in zip(models, DASHES):
                line = curves[(curves["class"] == target) & (curves["model"] == model)]
                if line.empty:
                    continue
                line = line[line["bias"].between(-1, 3)]
                ax.plot(line["bias"], line[metric], color=color, ls=dash, lw=1.2, label=model)
                at = chosen[(chosen["class"] == target) & (chosen["model"] == model)]
                ax.plot(at["bias"], at[metric], marker, ms=4.6, color=color, mec="white", mew=0.6,
                        zorder=5)
        ax.set(ylabel=label, xlabel=f"Bias added to the {target} score", ylim=limits,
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


def figure_2():
    table = pd.read_csv(RESULTS / "boa-price-by-share.csv")
    networks = {
        "regnety 13 bands": ("RegNetY U-Net", "o", "#1c5cab"),
        "convnext 13 bands": ("ConvNeXt V2 U-Net", "s", "#5b9bd5"),
        ENSEMBLE: ("OCM ensemble", "D", "#12324f"),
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
    axes[1].set_xlabel("Bias expected from how rare the class is")
    axes[0].set_ylabel("Bias with the highest\nmedian BOA")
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


def figure_3():
    versions = "boa-price-published-at-equal-recall.csv"
    networks = "operating-point-architecture-at-equal-recall.csv"
    losses = "operating-point-loss-at-equal-recall.csv"
    kappaset = "boa-price-kappaset-apart-loss-at-equal-recall.csv"
    rows = [
        ("OmniCloudMask 2.0 vs 1.0\n(new backbone, same data)", versions,
         {"OmniCloudMask": "2.0 - 1.0"}, "point", ("as published", "recall 80%")),
        ("OmniCloudMask 3.0 vs 2.0\n(same backbones, more data)", versions,
         {"OmniCloudMask": "3.0 - 2.0"}, "point", ("as published", "recall 80%")),
        ("OmniCloudMask 4.0 vs 3.0\n(same backbones, more data)", versions,
         {"OmniCloudMask": "4.0 - 3.0"}, "point", ("as published", "recall 80%")),
        ("OCM ensemble vs Swin-T\n(trained here)", networks,
         {"OCM_-_Swin": "cross entropy"}, "point", ("as trained", "recall 80%")),
        ("Focal Tversky vs cross entropy\n(OCM ensemble, CloudSEN12+)", losses,
         {"network": ENSEMBLE}, "cross_entropy", ("as trained", "equal recall")),
        ("Focal Tversky vs cross entropy\n(OCM ensemble, KappaSet)", kappaset,
         {"network": ENSEMBLE}, "cross_entropy", ("as trained", "equal recall")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9), sharey=True)
    titles = ["As published or trained", "At the same shadow recall"]
    marks = [("median BOA", "Median BOA", 0.15, "o", BLUE), ("precision", "Precision", -0.15, "s", RUST)]
    for ax, name, which, title in zip(axes, "ab", (0, 1), titles):
        ax.axvline(0, color="0.6", lw=0.8, zorder=0)
        ax.axhline(-2.5, color="0.85", lw=0.7, zorder=0)
        for i, (_, file, where, column, points) in enumerate(rows):
            for metric, label, shift, marker, color in marks:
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


def main(folder=HERE):
    figures = {}
    with plt.rc_context(STYLE):
        for number, draw in enumerate((figure_1, figure_2, figure_3), 1):
            figures[number] = draw()
            figures[number].savefig(Path(folder) / f"fig{number}.pdf",
                                    metadata={"CreationDate": None})
    return figures


if __name__ == "__main__":
    main(*sys.argv[1:2])
