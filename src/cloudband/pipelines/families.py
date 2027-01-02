"""Do other published models repeat what the article finds, and is the joint constant also
the better one in a cloud-free image?

E34 in docs/experimentos.md, which holds the rule and the predictions written before the
run. baselines/families.py says which models these are and how each is read.

- The four networks with scores go through the sweeps of E32: the constant on shadow and the
  two joint ones, chosen on the validation and read on the test.
- The published models as distributed, with the masks that come with the data, are compared
  two by two in the shadow score and in the one of the mask of cloud and shadow.
- The composites of E29 are made with the joint constant too, for the eight models of the
  article and for the four networks.

Everything a network or a product gives is saved when it is done, so a session that ends goes
on from what is missing.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cloudband.baselines import families as sources
from cloudband.datasets import cloudsen12 as dataset
from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval import operating_point as sweep
from cloudband.eval.phase2 import holm
from cloudband.pipelines import boa_price, composite, joint, label_edges, significance
from cloudband.pipelines.boa_price import PublishedSweeps
from cloudband.pipelines.composite import DISTANCE, REFERENCES, _at_seeds, _Drawn, measures
from cloudband.pipelines.cost_curve import mask_errors
from cloudband.pipelines.dilation import SHADES, _forest
from cloudband.pipelines.final_mask import PUBLISHED, invalid_at
from cloudband.pipelines.joint import SHADOW, SUM, WAYS, ZERO
from cloudband.pipelines.label_edges import _interval, _patch_boa, _roi_weights
from cloudband.pipelines.operating_point import SPLITS, Log
from cloudband.pipelines.phase2_eval import PUBLISHED_VERSIONS, library_label, published_name
from cloudband.pipelines.trade_off import medians

NETWORKS = sources.NETWORKS
TEST = composite.SPLIT
CLOUD_FLOOR = 80.0  # median BOA in cloud below which a network was not read as it should be
AGREEMENT = 95.0  # % of equal pixels with the mask that the authors published
CHECKED = 60  # patches of that check
PAIRED = 0.8  # share of the patches with a score that must find their row
READ = {"shadow": sweep.shadow_at, "mask": invalid_at}
CLOUD = partial(sweep.shadow_at, experiment="cloud")

# The joint constants of the composites: as many as the ones on shadow, on both sides of 0.
JOINT_AT = np.flatnonzero(np.abs(sweep.BIASES) <= 2)
JOINT_ENDING = "composite-joint"
WAYS_ENDING = "ways"
WIDER_REFERENCE = f"distance, {REFERENCES[1]}"
SHADOW_CONSTANT, DILATION = "shadow constant", composite.WIDER


def joint_threshold(log_probabilities: torch.Tensor) -> torch.Tensor:
    """The joint constant above which each pixel stops being clear, from its (4, H, W)
    scores."""
    contaminated = torch.zeros(len(log_probabilities), dtype=torch.bool)
    contaminated[joint.CONTAMINATED] = True
    contaminated = contaminated.to(log_probabilities.device)
    return log_probabilities[~contaminated].amax(dim=0) - torch.logsumexp(
        log_probabilities[contaminated], dim=0
    )


compose_joint = partial(
    composite.compose, limits_of=joint_threshold, biases=sweep.BIASES[JOINT_AT]
)
pending_joint = partial(label_edges.pending, ending=JOINT_ENDING, splits=(TEST,))
run_joint = partial(label_edges.run, ending=JOINT_ENDING, make=compose_joint, splits=(TEST,))
load_joint = partial(composite.load, ending=JOINT_ENDING)


# ---- the four networks -----------------------------------------------------------------

MAKE = {
    WAYS_ENDING: (partial(joint.sweep_ways, ways=tuple(WAYS)), SPLITS),
    composite.ENDING: (composite.compose, (TEST,)),
    JOINT_ENDING: (compose_joint, (TEST,)),
}


def path_of(results_dir: Path, name: str, split: str, ending: str) -> Path:
    base = boa_price.published_path(results_dir, PUBLISHED_VERSIONS[0], split)
    before = published_name(PUBLISHED_VERSIONS[0]).replace(" ", "-")
    return base.with_name(base.name.replace(before, f"{name.replace(' ', '-')}-{ending}"))


def paths(results_dir: Path) -> dict[tuple[str, str, str], Path]:
    """Where what each network gives is saved: {(network, ending, split): path}."""
    return {
        (name, ending, split): path_of(results_dir, name, split, ending)
        for name in NETWORKS for ending, (_, splits) in MAKE.items() for split in splits
    }


def pending(results_dir: Path) -> list[Path]:
    return [path for path in paths(results_dir).values() if not path.exists()]


def run(
    cache,
    tables: Mapping[str, pd.DataFrame] | None,
    weights_dir: Path,
    results_dir: Path,
    device: str,
    saved: Callable[[list[Path]], None] = lambda paths: None,
    load: Callable[[str, Path, str], sources.Scores] = sources.load,
    log: Log = print,
) -> None:
    """Makes what is missing of the four networks, one network after the other."""
    everything = paths(results_dir)
    for name in NETWORKS:
        missing = {k: p for k, p in everything.items() if k[0] == name and not p.exists()}
        if not missing:
            continue
        score = load(name, weights_dir, device)
        for (_, ending, split), path in missing.items():
            make, _ = MAKE[ending]
            make(cache.samples(split, tables[split]), score, (name,), device).save(path)
            saved([path])
            log(f"{name}, {split}: {ending} saved")
        del score
        label_edges._free()


def network_models(results_dir: Path) -> dict[str, joint.Model]:
    """The four networks as models of E32."""
    out = {}
    for name in NETWORKS:
        found = {
            split: sweep.Sweep.load(path_of(results_dir, name, split, WAYS_ENDING))
            for split in SPLITS
        }
        held = {
            split: {
                way: [one.of(name)]
                for way, one in label_edges.split_widths(both, tuple(WAYS)).items()
            } for split, both in found.items()
        }
        out[name] = joint.Model(found[TEST].rois, held["validation"], held[TEST])
    return out


def network_composites(results_dir: Path, ending: str) -> dict[str, composite.Model]:
    out = {}
    for name in NETWORKS:
        found = composite.Composites.load(path_of(results_dir, name, TEST, ending))
        sums, errors = found.of(name)
        out[name] = composite.Model(found.regions, sums[None], errors[None], found.annotated)
    return out


# ---- checks ----------------------------------------------------------------------------


def table_inference(
    networks: Mapping[str, joint.Model], agreement: Mapping[str, float]
) -> pd.DataFrame:
    """Whether each network was read as its authors read it: its median BOA in cloud and, for
    the two whose masks are published, the pixels equal to them, in %. Raises when a number
    says that the input was wrong."""
    table = pd.DataFrame({
        "median BOA, cloud": {
            name: float(np.nanmedian(_patch_boa(CLOUD([model.test[SHADOW][0]], [ZERO]))[0]))
            for name, model in networks.items()
        },
        "equal to the published mask (%)": dict(agreement),
    }).reindex(list(networks)).rename_axis("model")
    low = table["median BOA, cloud"] < CLOUD_FLOOR
    apart = table["equal to the published mask (%)"] < AGREEMENT
    if (low | apart).any():
        raise AssertionError(f"a network was not read as its authors read it:\n{table}")
    return table


def agreement_with_published(
    samples: Sequence[Sample],
    masks: Mapping[str, Mapping[str, np.ndarray]],
    load: Callable[[str], sources.Scores],
    names: Sequence[str] = (sources.UNET_V1, sources.UNET_V2),
) -> dict[str, float]:
    """Pixels, in %, in the same class of the evaluation here and in the published mask."""
    out = {}
    for name in names:
        score, same, pixels = load(name), 0, 0
        for sample in samples:
            codes = score(sample.image)[name].argmax(dim=0).cpu().numpy()
            theirs = sources.classes_of(name, masks[sample.identifier][name])
            same += int((sources.classes_of(name, codes) == theirs).sum())
            pixels += theirs.size
        out[name] = 100 * same / pixels
    return out


def check_composites(
    made: Mapping[str, composite.Model],
    models: Mapping[str, joint.Model],
    way: int,
    tolerance: float = 1e-3,
) -> pd.DataFrame:
    """The errors of the masks of the composites against the counts of the sweeps: the
    largest gap, as a share of the pixels of a region over its dates."""
    at = JOINT_AT if way == SUM else composite.ALONG
    rows = {}
    for name, model in made.items():
        codes, names = pd.factorize(np.asarray(models[name].units))
        if tuple(names) != model.regions:
            raise AssertionError(f"{name}: the regions are not those of the sweeps")
        gaps = []
        for counts, ours in zip(models[name].test[way], model.errors, strict=True):
            saved = np.zeros((len(names), len(at), 2))
            np.add.at(saved, codes, mask_errors(counts[:, at]))
            pixels = model.annotated.sum(axis=1)[:, None, None]
            gaps.append(np.abs(ours[:, : len(at)] - saved) / pixels)
        rows[name] = {"largest gap (share of a region)": float(np.max(gaps))}
    table = pd.DataFrame(rows).T.rename_axis("model")
    if (table > tolerance).any(axis=None):
        raise AssertionError(f"the masks differ from those of the sweeps:\n{table}")
    return table


# ---- the masks that come with the data -------------------------------------------------


def ready_path(results_dir: Path, source: str) -> Path:
    return path_of(results_dir, "ready-masks", TEST, source)


def _as_sweep(names, samples_read, counts) -> sweep.Sweep:
    scenes, rois = zip(*samples_read, strict=True)
    return sweep.Sweep(tuple(names), scenes, rois, np.zeros(1), counts[:, :, None])


def count_extra(
    samples: Sequence[Sample] | object,
    read: Callable[[str, Sequence[str]], dict[str, np.ndarray]],
    products: Sequence[str] = (sources.SEN2COR, sources.SENSEI),
    block: int = 64,
    log: Log = print,
) -> sweep.Sweep:
    """The counts of the masks of cloudsen12-extra on every patch. A product with a code that
    its page does not explain is left out, as the rule says."""
    kept, rows, seen = list(products), {p: [] for p in products}, []
    for samples_of in _blocks(samples, block):
        masks = sources.read_many(read, [s.identifier for s in samples_of], kept)
        for sample in samples_of:
            annotated = sweep.annotated_classes(sample.annotation)
            for product in tuple(kept):
                try:
                    called = sources.classes_of(product, masks[sample.identifier][product])
                except ValueError as error:
                    log(f"left out: {error}")
                    kept.remove(product)
                    continue
                rows[product].append(sources.confusion(annotated, called))
            seen.append((sample.identifier, sample.roi_id))
    return _as_sweep(kept, seen, np.stack([np.stack(rows[p]) for p in kept]))


def _blocks(samples, size: int):
    samples = iter(samples)
    while block := list(itertools.islice(samples, size)):
        yield block


def count_high(
    samples, folder: Path, device: str = "cpu",
    download: Callable[[Path], dict[str, Path]] = sources.high_paths,
    log: Log = print,
) -> sweep.Sweep | None:
    """The counts of Fmask and of the two KappaMask on the patches whose row was found in
    CloudSEN12-high; zeros, which give no score, on the others. None when too few were."""
    seen, annotations = [], []
    for sample in samples:
        seen.append((sample.identifier, sample.roi_id))
        annotations.append(np.asarray(sample.annotation))
    files = download(folder)
    count = files[sources.HIGH_LABEL].stat().st_size // dataset.CANVAS_SIZE**2
    label = sources.open_high(files[sources.HIGH_LABEL], count)
    pairs, (top, left), shares = sources.align(label, annotations, device)
    classes = [sweep.annotated_classes(a) for a in annotations]
    scorable = [i for i, a in enumerate(classes) if len(np.unique(a[a >= 0])) > 1]
    found = sum(i in pairs for i in scorable) / max(len(scorable), 1)
    log(f"CloudSEN12-high: {len(pairs)} patches paired, {100 * found:.1f}% of those with a "
        f"score, {int((shares == 1).sum())} with the same annotation in every pixel; the "
        f"image starts at pixel ({top}, {left})")
    if found < PAIRED:
        log("left out: too few patches were paired with a row")
        return None
    side = dataset.VALID_SIZE
    counts = np.zeros((len(sources.HIGH_FILES), len(seen), sweep.CLASSES, sweep.CLASSES), int)
    for at, name in enumerate(sources.HIGH_FILES):
        masks = sources.open_high(files[name], count)
        for patch, row in pairs.items():
            mask = np.asarray(masks[row, top : top + side, left : left + side])
            counts[at, patch] = sources.confusion(classes[patch], sources.classes_of(name, mask))
    return _as_sweep(sources.HIGH_FILES, seen, counts)


# ---- the constant in the four networks --------------------------------------------------


def _levels(counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Median BOA of each draw, from [1, patch, (tp, tn, fp, fn)]."""
    return medians(_patch_boa(counts)[0], weights)


def _supported(table: pd.DataFrame) -> pd.DataFrame:
    table["p holm"] = holm(table["p"])
    apart = (table["ci95 low"] > 0) | (table["ci95 high"] < 0)
    table["supported"] = apart & (table["p holm"] < significance.LEVEL)
    return table


def table_constant(
    networks: Mapping[str, joint.Model], draws: int | None = None, seed: int = 0
) -> pd.DataFrame:
    """What the constant of best shadow score on the validation changes in the two scores of
    each network on the test, in points."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for name, model in networks.items():
        weights = _roi_weights(model.units, draws, seed)
        for score, read in READ.items():
            moved, still = (read(model.test[SHADOW], at) for at in (model.at_best, [ZERO]))
            after, before = _levels(moved, weights), _levels(still, weights)
            rows[name, score] = {
                "constant": float(sweep.BIASES[model.at_best[0]]),
                "without": before[0], "with": after[0], **_interval(after - before),
                "p": sweep.swap_test(moved, still, model.units)["median BOA"],
            }
    return _supported(pd.DataFrame(rows).T.rename_axis(["model", "score"]))


# ---- which published model is better ------------------------------------------------------


def as_distributed(
    published: PublishedSweeps,
    networks: Mapping[str, joint.Model],
    ready: Sequence[sweep.Sweep | None],
) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
    """({model: counts[patch, annotated, called]}, ROI of each patch) on the test."""
    first = published[PUBLISHED_VERSIONS[0], TEST]
    out = {
        library_label(v): published[v, TEST].of(published_name(v))[:, ZERO]
        for v in PUBLISHED_VERSIONS
    }
    for name, model in networks.items():
        if tuple(model.units) != first.rois:
            raise AssertionError(f"{name}: the patches are not those of the saved sweeps")
        out[name] = model.test[SHADOW][0][:, ZERO]
    for found in ready:
        if found is None:
            continue
        if found.scenes != first.scenes:
            raise AssertionError(f"{found.models}: the patches are not those of the saved sweeps")
        out |= {name: found.of(name)[:, 0] for name in found.models}
    return out, first.rois


def _read(counts: np.ndarray, score: str) -> np.ndarray:
    return READ[score]([counts[:, None]], [0])


def table_levels(
    counts: Mapping[str, np.ndarray], rois: Sequence[str], draws: int | None = None, seed: int = 0
) -> pd.DataFrame:
    """The two scores of every published model as distributed, with intervals over the ROIs and
    the place of the model in each."""
    weights = _roi_weights(rois, draws or significance.INTERVAL_DRAWS, seed)
    rows = {}
    for name, one in counts.items():
        row = {"patches": int((one.sum(axis=(1, 2)) > 0).sum())}
        for score in READ:
            level = _levels(_read(one, score), weights)
            low, high = np.percentile(level[1:], [2.5, 97.5])
            row |= {score: level[0], f"{score} low": low, f"{score} high": high}
        rows[name] = row
    table = pd.DataFrame(rows).T.rename_axis("model")
    for score in READ:
        table[f"place, {score}"] = table[score].rank(ascending=False).astype(int)
    return table


def table_pairs(
    counts: Mapping[str, np.ndarray], rois: Sequence[str], draws: int | None = None, seed: int = 0
) -> pd.DataFrame:
    """The two scores of every pair of published models, the second minus the first, on the
    patches that both have. "opposite" marks a pair whose scores move to different sides, both
    supported."""
    weights = _roi_weights(rois, draws or significance.INTERVAL_DRAWS, seed)
    has = {name: one.sum(axis=(1, 2)) > 0 for name, one in counts.items()}
    kept: dict[tuple, np.ndarray] = {}

    def level(name: str, both: np.ndarray, score: str) -> tuple[np.ndarray, np.ndarray]:
        found = _read(np.where(both[:, None, None], counts[name], 0), score)
        key = (name, both.tobytes(), score)
        if key not in kept:
            kept[key] = _levels(found, weights)
        return found, kept[key]

    rows = {}
    for first, second in itertools.combinations(counts, 2):
        both = has[first] & has[second]
        for score in READ:
            (a, after), (b, before) = (level(name, both, score) for name in (second, first))
            rows[first, second, score] = {
                "first": before[0], "second": after[0], **_interval(after - before),
                "p": sweep.swap_test(a, b, rois)["median BOA"],
            }
    table = _supported(pd.DataFrame(rows).T.rename_axis(["first model", "second model", "score"]))
    sides = (np.sign(table["diff"].astype(float)) * table["supported"]).unstack("score")
    opposite = sides.prod(axis=1) < 0
    table["opposite"] = [bool(opposite[a, b]) for a, b, _ in table.index]
    return table


def network_cases(networks: Mapping[str, joint.Model]) -> list[tuple]:
    """The four networks in the form that the tables of trade_off and cost_curve read."""
    return [
        (PUBLISHED, name, m.validation[SHADOW], m.test[SHADOW], m.units)
        for name, m in networks.items()
    ]


def table_passes(
    counts: Mapping[str, np.ndarray],
    moved: Mapping[str, np.ndarray],
    rois: Sequence[str],
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Every model with the constant of best shadow score against every other published model
    as distributed, in the two scores, on the patches that both have. "won by shadow alone"
    marks a pair where the constant puts the model ahead in shadow and behind in the mask, both
    supported, and "was ahead in shadow" the ones where it led without the constant.
    Exploratory: thought of after the pairs as distributed were seen."""
    weights = _roi_weights(rois, draws or significance.INTERVAL_DRAWS, seed)
    rows = {}
    for name, with_constant in moved.items():
        for other, theirs in counts.items():
            if other == name:
                continue
            both = (theirs.sum(axis=(1, 2)) > 0)[:, None, None]
            ours, before, rival = (
                np.where(both, one, 0) for one in (with_constant, counts[name], theirs)
            )
            for score in READ:
                a, b, c = (_read(one, score) for one in (ours, rival, before))
                after, level, was = (_levels(one, weights) for one in (a, b, c))
                rows[name, other, score] = {
                    "with the constant": after[0], "the other": level[0],
                    **_interval(after - level), "without the constant": was[0],
                    "p": sweep.swap_test(a, b, rois)["median BOA"],
                }
    table = _supported(pd.DataFrame(rows).T.rename_axis(["model", "other model", "score"]))
    sides = (np.sign(table["diff"].astype(float)) * table["supported"]).unstack("score")
    alone = (sides["shadow"] > 0) & (sides["mask"] < 0)
    led = (table["without the constant"] > table["the other"]).xs("shadow", level="score")
    table["won by shadow alone"] = [bool(alone[a, b]) for a, b, _ in table.index]
    table["was ahead in shadow"] = [bool(led[a, b]) for a, b, _ in table.index]
    return table


def table_places(
    counts: Mapping[str, np.ndarray], moved: Mapping[str, np.ndarray]
) -> pd.DataFrame:
    """The place of each model in the two scores among all the published ones as distributed,
    without and with its constant of best shadow score. Exploratory."""
    def level(one: np.ndarray, score: str) -> float:
        return float(np.nanmedian(_patch_boa(_read(one, score))[0]))

    rows = {}
    for name, with_constant in moved.items():
        rows[name] = {}
        for score in READ:
            others = [level(c, score) for other, c in counts.items() if other != name]
            for label, one in (("without", counts[name]), ("with", with_constant)):
                found = level(one, score)
                rows[name] |= {
                    f"{score}, {label}": found,
                    f"place in {score}, {label}": 1 + sum(o > found for o in others),
                }
    return pd.DataFrame(rows).T.rename_axis("model")


def table_tuned(
    counts: Mapping[str, np.ndarray],
    moved: Mapping[str, np.ndarray],
    rois: Sequence[str],
    draws: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """The networks that take a constant compared two by two, first all as distributed and then
    each with its own constant of best shadow score: what of their differences is left when no
    one keeps an operating point of its own. "apart" marks a pair whose two scores have
    different winners, supported or not. Exploratory."""
    found = {
        label: table_pairs(group, rois, draws, seed)
        for label, group in (
            ("as distributed", {name: counts[name] for name in moved}),
            ("each with its constant", moved),
        )
    }
    table = pd.concat(found, names=["networks"])
    signs = np.sign(table["diff"].astype(float)).unstack("score").prod(axis=1)
    table["apart"] = [bool(signs[key[:-1]] < 0) for key in table.index]
    return table


# ---- the cloud-free image with the joint constant ------------------------------------------


def _positions(model: joint.Model) -> list[int]:
    """The joint constant of each seed, in the order of JOINT_AT, that removes on the
    validation the clear pixels that the constant of best shadow score removes there."""
    at = np.searchsorted(JOINT_AT, joint.same_clear_positions(model, SUM))
    if (at >= len(JOINT_AT)).any():
        raise ValueError("a joint constant outside the ones composed was chosen")
    return at.tolist()


def table_same_clear(
    shadow: Mapping[str, composite.Model],
    joined: Mapping[str, composite.Model],
    models: Mapping[str, joint.Model],
    draws: int | None = None,
) -> pd.DataFrame:
    """Every measure of the image made with the joint constant minus that of the image made
    with the shadow constant, or with the dilation, that loses the same clear pixels. The
    match is made again in every draw. A negative distance is an image closer to the
    reference."""
    draws = draws or significance.INTERVAL_DRAWS
    steps, rows = len(JOINT_AT), {}
    for name, model in shadow.items():
        other, read = joined[name], _Drawn(model, draws)
        if other.regions != model.regions:
            raise AssertionError(f"{name}: the two composites are of other regions")
        seeds = len(model.sums)
        against = {
            SHADOW_CONSTANT: [at - ZERO for at in models[name].at_best],
            DILATION: [composite.WIDENED + composite.RADII.index(composite.MAIN_RADIUS)] * seeds,
        }
        path = read.total(other.errors[:, :, :steps, 0].astype(float))
        along = {
            measure: 100 * read.total(values) / read.total(pixels[:, :, 0])[:, None]
            for measure, (values, pixels) in measures(other.sums[:, :, :steps]).items()
        }
        for label, at in against.items():
            wanted = read.total(_at_seeds(model.errors, at)[..., 0].astype(float))
            for measure, (values, pixels) in measures(_at_seeds(model.sums, at)).items():
                level = 100 * read.total(values) / read.total(pixels)
                matched = np.array([
                    np.interp(w, x, y, left=np.nan, right=np.nan)
                    for w, x, y in zip(wanted, path, along[measure], strict=True)
                ])
                change = matched - level
                inside = np.isfinite(change[1:])
                low, high = (np.percentile(change[1:][inside], [2.5, 97.5])
                             if inside.any() else (np.nan, np.nan))
                rows[name, label, measure] = {
                    "against": level[0], "joint": matched[0], "diff": change[0],
                    "ci95 low": low, "ci95 high": high,
                    "draws out of reach (%)": 100 * (1 - inside.mean()),
                }
    return pd.DataFrame(rows).T.rename_axis(["model", "against", "measure"])


def table_joint_image(
    joined: Mapping[str, composite.Model],
    shadow: Mapping[str, composite.Model],
    models: Mapping[str, joint.Model],
    draws: int | None = None,
) -> pd.DataFrame:
    """What the joint constant chosen on the validation, and the shadow constant beside it,
    change in the image against the mask with no constant. The p-values are of the joint one,
    adjusted over the models for each of the two references."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for name, model in shadow.items():
        read = _Drawn(model, draws)
        at = _positions(models[name])
        still = measures(model.sums[:, :, 0])
        moved = {
            "joint constant": measures(_at_seeds(joined[name].sums, at)),
            SHADOW_CONSTANT: measures(
                _at_seeds(model.sums, [p - ZERO for p in models[name].at_best])
            ),
        }
        constant = {
            "joint constant": float(np.mean(sweep.BIASES[JOINT_AT][at])),
            SHADOW_CONSTANT: float(np.mean(sweep.BIASES[models[name].at_best])),
        }
        for label, found in moved.items():
            for measure in (DISTANCE, WIDER_REFERENCE):
                (values, pixels), (before, _) = found[measure], still[measure]
                base = read.total(pixels)
                change = 100 * read.total(values - before) / base
                row = {
                    "constant": constant[label],
                    "without": 100 * read.total(before)[0] / base[0], **_interval(change),
                }
                if label == "joint constant":
                    row["p"] = read.swap(values - before)
                rows[name, label, measure] = row
    table = pd.DataFrame(rows).T.rename_axis(["model", "mask", "measure"])
    table["p holm"] = np.nan
    for measure in (DISTANCE, WIDER_REFERENCE):
        tested = table["p"].notna() & (table.index.get_level_values("measure") == measure)
        table.loc[tested, "p holm"] = holm(table.loc[tested, "p"])
    apart = (table["ci95 low"] > 0) | (table["ci95 high"] < 0)
    table["supported"] = apart & (table["p holm"] < significance.LEVEL)
    return table


# ---- figures and files --------------------------------------------------------------------


def figure_levels(levels: pd.DataFrame) -> Figure:
    """Every published model by its two scores. With one order in both, the points would only
    climb."""
    figure, ax = plt.subplots(figsize=(7.2, 5.2), layout="constrained")
    for name, row in levels.astype(float).iterrows():
        marker, color = SHADES[1] if name.startswith("OmniCloudMask") else (
            SHADES[2] if name in NETWORKS else SHADES[0]
        )
        ax.errorbar(
            row["mask"], row["shadow"],
            xerr=[[row["mask"] - row["mask low"]], [row["mask high"] - row["mask"]]],
            yerr=[[row["shadow"] - row["shadow low"]], [row["shadow high"] - row["shadow"]]],
            fmt=marker, color=color, mec="white", ms=7, elinewidth=0.8,
        )
        ax.annotate(name, (row["mask"], row["shadow"]), xytext=(6, 5),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Mask score (median BOA of cloud and shadow together)")
    ax.set_ylabel("Shadow score (median BOA)")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    plt.close(figure)
    return figure


def figure_image(table: pd.DataFrame, measure: str = DISTANCE) -> Figure:
    """The joint constant minus the shadow constant and minus the dilation, in the image, with
    the same clear pixels lost. Left of 0, the joint constant gives the better image."""
    found = table.xs(measure, level="measure")
    models = list(dict.fromkeys(found.index.get_level_values("model")))
    figure, ax = _forest(
        {f"minus {label}": (found.xs(label, level="against"), *shade)
         for label, shade in zip((SHADOW_CONSTANT, DILATION), SHADES, strict=False)},
        models,
    )
    ax.set_xlabel(f"Joint constant, {measure}")
    return figure


def save_tables(results_dir: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    for name, table in tables.items():
        table.to_csv(Path(results_dir) / f"phase2-v2-families-{name}.csv")
