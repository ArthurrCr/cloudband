"""The LaTeX tables of article 1 that come straight from the files in docs/results.

    python docs/artigos/artigo-1/fazer_tabelas.py [output folder]

Writes tab-points, tab-changes, tab-ways, tab-sup-levels, tab-sup-held, tab-sup-image and
tab-sup-joint. The other tables were typed from the files named in docs/experimentos.md.
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
NEAR, FAR = "mask loss up to 0.5", "best shadow score"
TRAINED = {
    "OCM 13 bands (ensemble)": "U-Net ensemble", "regnety 13 bands": "RegNetY U-Net",
    "convnext 13 bands": "ConvNeXt~V2 U-Net", "Swin-T + UPerNet 13 bands": "Swin-T UPerNet",
}
VERSIONS = {f"OmniCloudMask {v} (library)": f"OmniCloudMask {v}" for v in ("1.0", "2.0", "3.0", "4.0")}
OTHERS = {
    "UNetMobV2 V1": "UNetMobV2 V1", "UNetMobV2 V2": "UNetMobV2 V2",
    "DTACSNet 4 bands": "DTACSNet", "CloudS2Mask": "CloudS2Mask",
}
NAMES = {**TRAINED, **VERSIONS, **OTHERS}
MARK = r"$^{\circ}$"
DISTANCE = "distance (points of reflectance)"
WIDER = "distance, annotated mask widened 20 m"


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def signed(value, digits=2):
    text = f"{value:+.{digits}f}"
    return text if float(text) else text[1:]


def interval(row, digits=2):
    """$diff$ [$low$, $high$]"""
    low, high = (f"{round(row[c], digits) + 0.0:.{digits}f}" for c in ("ci95 low", "ci95 high"))
    return f"${signed(row['diff'], digits)}$ [${low}$, ${high}$]"


def block(title, span):
    return rf"\multicolumn{{{span}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"


def table(caption, label, columns, head, body, note, wide=True, size=r"\footnotesize", sep=None):
    star, width = ("*", r"0.95\textwidth") if wide else ("", r"\columnwidth")
    return "\n".join([
        rf"\begin{{table{star}}}[!t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\centering", size, *([rf"\setlength{{\tabcolsep}}{{{sep}pt}}"] if sep else []),
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *head, r"\midrule", *body,
        r"\bottomrule", r"\end{tabular}", "",
        rf"\vspace{{2pt}}\parbox{{{width}}}{{\footnotesize {note}}}", rf"\end{{table{star}}}", "",
    ])


def points():
    found = pd.concat([read("trade-off-operating-points"), read("families-operating-points")])
    found = found.set_index(["constant", "setting", "model"])
    columns = ["shadow score", "mask score", "precision", "F1", "clear removed (%)",
               "contamination left (%)"]
    groups = [
        (r"\cs, trained here", "shadow, 13 bands", TRAINED),
        (r"\cs, OmniCloudMask as published", "shadow, OmniCloudMask", VERSIONS),
        (r"\cs, other published networks", "shadow, OmniCloudMask", OTHERS),
        (r"\ks, trained here", "shadow, KappaSet", TRAINED),
    ]
    body = []
    for title, setting, models in groups:
        body += [r"\midrule"] * bool(body) + [block(title, 19)]
        for model, name in models.items():
            cells = [f"{found.loc[(c, setting, model), column]:.1f}"
                     for column in columns for c in ("none", NEAR, FAR)]
            body.append(" & ".join([name, *cells]) + r" \\")
    titles = ["Shadow score", "Mask score", "Shadow precision", "Shadow F1", "Clear removed",
              "Contam. left in"]
    head = [
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{t}}}" for t in titles) + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(6)),
        "Model" + " & 0 & L & S" * 6 + r" \\",
    ]
    return table(
        "Scores Without a Constant (0), With the Limited One (L), and With the Shadow-Optimal "
        "One (S), in Percent", "tab:points", "@{}l*{6}{ccc}@{}", head, body,
        r"Scores are median balanced accuracies over patches; the other quantities pool all "
        r"pixels. Networks trained here are means of five seeds. Constants were chosen on the "
        r"\cs{} validation split.", sep=3.1)


def changes():
    ours, kappa = read("trade-off-changes"), read("joint-kappaset-scores")
    kappa["setting"] = "KappaSet"
    found = pd.concat([ours, read("families-changes"), kappa])
    found = found.set_index(["constant", "setting", "model", "score"])
    groups = [
        (r"\cs, trained here", "shadow, 13 bands", TRAINED),
        (r"\cs, OmniCloudMask as published", "shadow, OmniCloudMask", VERSIONS),
        (r"\cs, other published networks", "shadow, OmniCloudMask", OTHERS),
        (r"\ks, trained here", "shadow, KappaSet", TRAINED),
        (r"\ks, published", "KappaSet", dict(list(VERSIONS.items())[:2])),
    ]
    body = []
    for title, setting, models in groups:
        body += [r"\midrule"] * bool(body) + [block(title, 7)]
        for model, name in models.items():
            cells = [name]
            for constant, digits in ((NEAR, 2), (FAR, 2)):
                rows = {s: found.loc[(constant, setting, model, s)] for s in ("shadow", "mask")}
                cells.append(f"{rows['shadow']['bias']:.{digits}f}")
                cells += [interval(r) + ("" if r["supported"] else MARK) for r in rows.values()]
            body.append(" & ".join(cells) + r" \\")
    head = [
        r" & \multicolumn{3}{c}{Limited constant} & \multicolumn{3}{c}{Shadow-optimal constant} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Model & Value & Shadow score & Mask score & Value & Shadow score & Mask score \\",
    ]
    return table(
        r"Change in the Two Scores Caused by Each Constant, in Points, With 95\% Intervals",
        "tab:changes", "@{}lcccccc@{}", head, body,
        MARK + r"Not supported: the interval includes zero or the adjusted $p$ value is not below "
        r"0.05. For networks trained here, values are means of the constants of five seeds. "
        r"Intervals hold the constants fixed. The other published networks, and the published "
        r"versions on \ks, belong to later runs with their own adjustments.")


def ways():
    found = pd.concat([read("trade-off-ways"), read("families-ways")]).query("score == 'mask'")
    labels = {"median of the patches": "Patches, median", "mean of the patches": "Patches, mean",
              "mean of the regions": "Regions, mean", "all pixels": "All pixels"}
    body = []
    for constant, title in ((FAR, "Shadow-optimal constant"), (NEAR, "Limited constant")):
        body += [r"\midrule"] * bool(body) + [block(title, 5)]
        for way, label in labels.items():
            cells = [label]
            rows = found[(found["constant"] == constant) & (found["way"] == way)]
            for one in (rows[rows["setting"] != "shadow, KappaSet"],
                        rows[rows["setting"] == "shadow, KappaSet"]):
                cells += [f"${signed(one['diff'].min())}$ to ${signed(one['diff'].max())}$",
                          str(int((one["ci95 high"] < 0).sum()))]
            body.append(" & ".join(cells) + r" \\")
    head = [
        r" & \multicolumn{2}{c}{\cs{} (12 models)} & \multicolumn{2}{c}{\ks{} (4 models)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r"Aggregation & Range & Below 0 & Range & Below 0 \\",
    ]
    return table(
        "Change in the Mask Score by Aggregation Method, Lowest to Highest Model, in Points",
        "tab:ways", "@{}lcccc@{}", head, body,
        r"``Below 0'' counts the models whose 95\% interval lies entirely below zero. Regions are "
        r"ROIs on \cs{} and products on \ks. On \ks, only the networks trained here were read "
        r"under every aggregation.", wide=False, sep=4)


def levels():
    found = read("families-levels").set_index("model").sort_values("shadow", ascending=False)
    places = read("families-places").set_index("model")
    body = []
    for model, row in found.iterrows():
        cells = [NAMES.get(model, model), f"{row['patches']:.0f}"]
        for score in ("shadow", "mask"):
            cells += [f"{row[score]:.1f} [{row[f'{score} low']:.1f}, {row[f'{score} high']:.1f}]",
                      f"{row[f'place, {score}']:.0f}"]
        for score in ("shadow", "mask"):
            if model in places.index:
                one = places.loc[model]
                cells += [f"{one[f'{score}, with']:.1f}", f"{one[f'place in {score}, with']:.0f}"]
            else:
                cells += ["--", "--"]
        body.append(" & ".join(cells) + r" \\")
    head = [
        r" & & \multicolumn{4}{c}{As distributed} & \multicolumn{4}{c}{With the shadow-optimal "
        r"constant} \\", r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
        r"Model & Patches & Shadow score & Place & Mask score & Place & Shadow score & Place & "
        r"Mask score & Place \\",
    ]
    return table(
        r"Thirteen Published Models on the \cs{} Test Split, in Percent", "tab:sup-levels",
        "@{}lccccccccc@{}", head, body,
        r"Brackets hold 95\% bootstrap intervals over ROIs. The places on the right compare one "
        r"model with the constant with the other twelve as distributed (exploratory). Dashes: "
        r"only the mask was available, so no constant can be added. Patches: those on which the "
        r"mask was read; 671 of the 975 have a shadow score and 709 a mask score, and 653 and 670 "
        r"of the 734.", sep=4)


def held():
    found = read("trade-off-held").set_index(["model", "held without the bias"])
    groups = ("none", "0-50, together", "75-100")
    body = [
        " & ".join([name, *(interval(found.loc[(model, g)]) for g in groups)]) + r" \\"
        for model, name in NAMES.items()
    ]
    head = [r" & & \multicolumn{2}{c}{Constant withheld where clear sky is} \\",
            r"\cmidrule(l){3-4}", r"Model & Constant in every patch & At most 50\% & Above 75\% \\"]
    return table(
        r"Change in the Mask Score When the Shadow-Optimal Constant Is Withheld From Some Patches, "
        r"\cs{} Test Split, in Points", "tab:sup-held", "@{}lccc@{}", head, body,
        r"Of the 709 patches with a mask score, 411 are at most 50\% clear and 152 more than "
        r"75\%. Intervals are 95\% bootstrap intervals. Exploratory.")


def image():
    same = read("families-image-same-clear")
    same.columns = ["model", "against", "measure", "level", "joint", "diff", "ci95 low",
                    "ci95 high", "out"]
    same = same.set_index(["model", "against", "measure"])
    alone = read("families-image-joint").set_index(["mask", "model", "measure"])
    scaled = ["diff", "ci95 low", "ci95 high"]
    for one in (same, alone):
        one[scaled] *= 10  # from points (0.01) to thousandths of reflectance
    body = []
    for model, name in NAMES.items():
        cells = [name]
        cells += [interval(same.loc[(model, a, m)]) for a, m in (
            ("shadow constant", DISTANCE), ("dilation of 20 m", DISTANCE), ("dilation of 20 m", WIDER))]
        row = alone.loc[("joint constant", model, DISTANCE)]
        cells.append(interval(row) + ("" if row["supported"] else MARK))
        body.append(" & ".join(cells) + r" \\")
    head = [
        r" & \multicolumn{3}{c}{For the same clear pixels lost, minus} & \\",
        r"\cmidrule(lr){2-4}",
        r"Model & constant on shadow & dilation of 20~m & same, widened reference & Minus no "
        r"constant \\",
    ]
    return table(
        r"Distance of the Five-Date Composite to Its Reference With the Joint Constant, in "
        r"$10^{-3}$ Reflectance", "tab:sup-image", "@{}lcccc@{}", head, body,
        MARK + r"Not supported after adjustment over the 12 models; the first three columns were "
        r"read by their intervals alone. Negative values mean a composite closer to the reference. "
        r"The widened reference uses the annotators' masks widened by 20~m.", sep=4)


def joint():
    ways_ = (("sum of the probabilities", 2), ("every contaminated class", 2), ("dilation", 2))
    body = []
    for title, files, models in (
        ("CloudSEN12+", ("joint-same-clear", "families-same-clear"), NAMES),
        ("KappaSet", ("joint-kappaset-same-clear",), dict(list(NAMES.items())[:6])),
    ):
        found = pd.concat([read(f) for f in files]).set_index(["model", "way"])
        body.append(block(title, 6))
        for model, name in models.items():
            first = found.loc[(model, ways_[0][0])]
            cells = [name, f"{first['clear removed (%)']:.1f}",
                     f"{first['contamination left, shadow constant (%)']:.1f}"]
            cells += [interval(found.loc[(model, way)], digits) if (model, way) in found.index
                      else "--" for way, digits in ways_]
            body.append(" & ".join(cells) + r" \\")
    head = [
        r" & Clear pixels & Contaminated pixels left in & \multicolumn{3}{c}{Difference in "
        r"contaminated pixels left in (points)} \\", r"\cmidrule(l){4-6}",
        r"Model & removed (\%) & by the constant on shadow (\%) & Joint constant & Constant on "
        r"each class & Dilation \\",
    ]
    return table(
        "Three Ways of Masking More Against the Constant on Shadow, for the Same Clear Pixels Lost",
        "tab:sup-joint", "@{}lccccc@{}", head, body,
        r"Each way removes the clear pixels that the shadow-optimal constant removes. Negative "
        r"values mean less contamination than with that constant. The ``constant on each class'' "
        r"adds one constant to thick cloud, thin cloud, and shadow and takes the most likely "
        r"class. Dashes: dilation was not run for the other published networks. Intervals repeat "
        r"the match in every resample.")


def main(folder=HERE / "tables"):
    for name, make in (("points", points), ("changes", changes), ("ways", ways),
                       ("sup-levels", levels), ("sup-held", held), ("sup-image", image),
                       ("sup-joint", joint)):
        (Path(folder) / f"tab-{name}.tex").write_text(make())


if __name__ == "__main__":
    main(*sys.argv[1:2])
