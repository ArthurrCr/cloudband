"""Which mask gives the better cloud-free image?

E29 in docs/experimentos.md, which holds the rule and the predictions written before the
run. Every region of the test split of CloudSEN12+ has five dates of the same place, so an
image without clouds can be made from them: in each pixel, the median of the dates that the
mask calls clear. The one made with the mask of the annotator is the reference, and the
distance to it says what the errors of a mask do to the image.

A pixel with no clear date takes the median of all its dates, as if there were no mask, so
every mask is measured on the same pixels and the empty ones count. The distance is split
by what went wrong: clear dates lost, contaminated dates let in, both, or an empty pixel.

The masks are those of dilation: the bias on the shadow score from 0 up, and the mask with
no bias widened by some pixels. A region is read with its five dates at once, each network
runs once per date, and only what each composite adds up to is saved.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval import operating_point as sweep
from cloudband.eval.phase2 import holm
from cloudband.pipelines import boa_price, l1c13_eval, label_edges, significance
from cloudband.pipelines.boa_price import PublishedSweeps
from cloudband.pipelines.cost_curve import mask_errors
from cloudband.pipelines.dilation import PIXEL, _forest, threshold, widened
from cloudband.pipelines.final_mask import cases
from cloudband.pipelines.l1c13_eval import LABELS, TRAINED
from cloudband.pipelines.operating_point import Sweeps
from cloudband.pipelines.phase2_eval import (
    ENSEMBLES,
    PUBLISHED_VERSIONS,
    library_label,
    published_name,
)
from cloudband.pipelines.trade_off import (
    BEST_SHADOW,
    MAIN_LIMIT,
    ZERO,
    limit_name,
    positions,
)
from cloudband.train.protocol import L1C_BANDS

DATES = 5
SPLIT = "test"
ENDING = "composite"
BANDS = ("B02", "B03", "B04", "B08", "B11")
MAIN_BANDS = 4  # the first ones, all of 10 m
SCALE = 10_000  # the stored number of a reflectance of 1
WIDER_REFERENCE = 2  # pixels of 10 m
RADII = (1, 2, 3, 4, 6)
MAIN_RADIUS = 2
ALONG = np.flatnonzero(sweep.BIASES >= 0)  # position 0 is no bias

# The masks, in the order of the arrays: the biases, the radii and no mask at all.
WIDENED = len(ALONG)
NO_MASK = WIDENED + len(RADII)
MASKS = NO_MASK + 1

PARTS = ("clear dates lost", "contamination let in", "both", "empty")
SUMS = (
    "pixels", *(f"distance, {part}" for part in PARTS), *(f"pixels, {part}" for part in PARTS),
    *(f"distance {band}" for band in BANDS), "distance NDVI",
    *(f"distance, {n} clear" for n in range(1, DATES + 1)),
    *(f"pixels, {n} clear" for n in range(1, DATES + 1)),
)
AT = {name: i for i, name in enumerate(SUMS)}
REFERENCES = ("annotated mask", f"annotated mask widened {WIDER_REFERENCE * PIXEL} m")

LIMITED = limit_name(MAIN_LIMIT)
NONE, WITHOUT_MASK, WIDER = "no change", "no mask", f"dilation of {MAIN_RADIUS * PIXEL} m"
DISTANCE, EMPTY = "distance (points of reflectance)", "empty pixels (%)"

pending = partial(label_edges.pending, ending=ENDING, splits=(SPLIT,))


# ---- one region ------------------------------------------------------------------------


def median_of(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """The median over the dates that are valid, [band, pixel] from [date, band, pixel] and
    [date, pixel]; the mean of the two middle ones when they are even, infinity with none."""
    ordered = values.masked_fill(~valid[:, None], torch.inf).sort(dim=0).values
    count = valid.sum(dim=0)
    low, high = (count - 1).clamp(min=0) // 2, (count // 2).clamp(max=len(values) - 1)
    pick = [
        ordered.gather(0, at.expand(1, values.shape[1], -1))[0] for at in (low, high)
    ]
    return (pick[0] + pick[1]) / 2


def ndvi(composite: torch.Tensor) -> torch.Tensor:
    red, infrared = composite[BANDS.index("B04")], composite[BANDS.index("B08")]
    return (infrared - red) / (infrared + red).clamp(min=1e-6)


@dataclass(frozen=True)
class Reference:
    """A composite made with a mask of the annotator, on the pixels that it fills."""

    clear: torch.Tensor  # [date, pixel]
    composite: torch.Tensor  # [band, pixel]
    filled: torch.Tensor  # [pixel]


def reference(values: torch.Tensor, clear: torch.Tensor) -> Reference:
    return Reference(clear, median_of(values, clear), clear.any(dim=0))


def distance_sums(
    values: torch.Tensor, usable: torch.Tensor, clear: torch.Tensor, against: Reference
) -> np.ndarray:
    """What the composite of the dates called clear adds up to, in the order of SUMS.
    Distances are absolute differences of reflectance. Where the mask keeps the dates of the
    reference the two composites are the same, so only the other pixels are computed."""
    out = np.zeros(len(SUMS))
    views = against.clear.sum(dim=0)
    of_views = torch.bincount(views[against.filled], minlength=DATES + 1).cpu().numpy()
    out[AT["pixels"]] = of_views.sum()
    for n in range(1, DATES + 1):
        out[AT[f"pixels, {n} clear"]] = of_views[n]
    differs = ((clear != against.clear).any(dim=0) & against.filled).nonzero()[:, 0]
    if not len(differs):
        return out
    values, usable, clear = values[..., differs], usable[:, differs], clear[:, differs]
    expected, wanted = against.composite[:, differs], against.clear[:, differs]
    empty = ~clear.any(dim=0)
    found = median_of(values, torch.where(empty, usable, clear))
    gap = (found - expected).abs().double()
    main = gap[:MAIN_BANDS].mean(dim=0)
    lost, let_in = (wanted & ~clear).any(dim=0), (clear & ~wanted).any(dim=0)
    for part, inside in zip(
        PARTS, (~empty & lost & ~let_in, ~empty & let_in & ~lost, ~empty & lost & let_in, empty),
        strict=True,
    ):
        out[AT[f"distance, {part}"]] = float(main[inside].sum())
        out[AT[f"pixels, {part}"]] = int(inside.sum())
    for band, total in zip(BANDS, gap.sum(dim=1).tolist(), strict=True):
        out[AT[f"distance {band}"]] = total
    out[AT["distance NDVI"]] = float((ndvi(found) - ndvi(expected)).abs().double().sum())
    by_views = torch.zeros(DATES + 1, dtype=torch.float64, device=main.device)
    by_views.index_add_(0, views[differs], main)
    for n, total in enumerate(by_views.tolist()[1:], start=1):
        out[AT[f"distance, {n} clear"]] = total
    return out


def masks(
    limits: torch.Tensor, biases: np.ndarray = sweep.BIASES[ALONG]
) -> Iterator[torch.Tensor]:
    """The pixels called clear by each mask, [date, H, W], in the order of the arrays, from
    the bias above which each pixel stops being clear."""
    for bias in torch.as_tensor(biases, dtype=torch.float32, device=limits.device):
        yield limits >= bias
    for radius in RADII:
        yield torch.stack([widened(one, radius) for one in limits]) >= 0
    yield torch.ones_like(limits, dtype=torch.bool)


@dataclass(frozen=True)
class Region:
    """The dates of one region, ready to be composed."""

    name: str
    values: torch.Tensor  # [date, band, pixel], reflectance
    annotated: torch.Tensor  # [date, H, W], -1 with no annotation
    usable: torch.Tensor  # [date, pixel]
    references: tuple[Reference, ...]


def read_region(samples: Sequence[Sample], device: str = "cpu") -> Region:
    at = [L1C_BANDS.index(band) for band in BANDS]
    images = np.stack([s.image[at] for s in samples]).astype(np.float32)
    values = torch.from_numpy(images).to(device).flatten(2) / SCALE
    annotated = torch.stack([
        torch.from_numpy(sweep.annotated_classes(s.annotation)) for s in samples
    ]).to(device)
    usable = (annotated.flatten(1) >= 0) & (values > 0).all(dim=1)
    clear = annotated == sweep.CLEAR
    far = torch.stack([widened(one.float(), WIDER_REFERENCE) for one in clear]) > 0.5
    return Region(
        samples[0].roi_id, values, annotated, usable,
        tuple(reference(values, mask.flatten(1) & usable) for mask in (clear, far)),
    )


def regions(samples: Iterable[Sample]) -> Iterator[list[Sample]]:
    """The dates of each region together. They come one after the other in the split."""
    seen = set()
    for name, group in itertools.groupby(samples, key=lambda s: s.roi_id):
        dates = list(group)
        if len(dates) != DATES or name in seen:
            raise ValueError(f"region {name}: {len(dates)} dates in a row, expected {DATES}")
        seen.add(name)
        yield dates


@dataclass(frozen=True)
class Composites:
    """What every composite adds up to, and the errors of the mask over the dates."""

    models: tuple[str, ...]
    regions: tuple[str, ...]
    sums: np.ndarray  # [model, region, mask, reference, SUMS]
    errors: np.ndarray  # [model, region, mask, (clear removed, contamination left)]
    annotated: np.ndarray  # [region, (clear, contaminated)]

    def of(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        at = self.models.index(model)
        return self.sums[at], self.errors[at]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial_path = path.with_name(f"{path.name}.partial")
        with partial_path.open("wb") as handle:
            np.savez_compressed(
                handle, models=np.array(self.models), regions=np.array(self.regions),
                sums=self.sums, errors=self.errors, annotated=self.annotated,
                names=np.array(SUMS),
            )
        partial_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> Composites:
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["names"]) != SUMS or data["sums"].shape[2] != MASKS:
                raise ValueError(f"{path} was made with other masks or sums; remove it")
            return cls(
                tuple(map(str, data["models"])), tuple(map(str, data["regions"])),
                data["sums"], data["errors"], data["annotated"],
            )


def compose(
    samples: Iterable[Sample],
    score: Callable[[np.ndarray], Mapping[str, torch.Tensor]],
    names: Sequence[str],
    device: str = "cpu",
    limits_of: Callable[[torch.Tensor], torch.Tensor] = threshold,
    biases: np.ndarray = sweep.BIASES[ALONG],
) -> Composites:
    """Every composite of every region and model. Each model runs once per date. limits_of
    gives, from the scores, the bias above which each pixel stops being clear; another way of
    masking more has its own, and its own biases, as many as the ones of shadow."""
    found, sums, errors, annotated = [], [], [], []
    for dates in regions(samples):
        region = read_region(dates, device)
        limits: dict[str, list[torch.Tensor]] = {name: [] for name in names}
        for sample in dates:
            scores = score(sample.image)
            for name in names:
                limits[name].append(limits_of(scores[name]))
        is_clear = region.annotated == sweep.CLEAR
        is_contaminated = region.annotated > sweep.CLEAR
        of_region, wrong = [], []
        for name in names:
            for called in masks(torch.stack(limits[name]), biases):
                clear = called.flatten(1) & region.usable
                of_region.append(np.stack([
                    distance_sums(region.values, region.usable, clear, r)
                    for r in region.references
                ]))
                wrong.append([int((is_clear & ~called).sum()), int((is_contaminated & called).sum())])
        shape = (len(names), MASKS)
        sums.append(np.stack(of_region).reshape(*shape, len(REFERENCES), len(SUMS)))
        errors.append(np.array(wrong, dtype=np.int64).reshape(*shape, 2))
        annotated.append([int(is_clear.sum()), int(is_contaminated.sum())])
        found.append(region.name)
    if not found:
        raise ValueError("no region was composed")
    return Composites(
        tuple(names), tuple(found), np.stack(sums, axis=1), np.stack(errors, axis=1),
        np.array(annotated),
    )


run = partial(label_edges.run, ending=ENDING, make=compose, splits=(SPLIT,))


# ---- what was saved --------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    """One model on the test: the sums and the errors of the mask of each seed."""

    regions: tuple[str, ...]
    sums: np.ndarray  # [seed, region, mask, reference, SUMS]
    errors: np.ndarray  # [seed, region, mask, 2]
    annotated: np.ndarray  # [region, 2]


def load(results_dir: Path, ending: str = ENDING) -> dict[str, Model]:
    """{model: its composites}, with the names of the other tables."""
    missing = [path.name for path in label_edges.pending(results_dir, ending, (SPLIT,))]
    if missing:
        raise FileNotFoundError(f"composites are left to make: {missing}")
    files = {
        (kind, one): Composites.load(path)
        for (kind, one, _), path in label_edges.paths(results_dir, ending, (SPLIT,)).items()
    }
    groups = {
        LABELS[model]: (model, [files["seed", s] for s in boa_price.seeds()]) for model in TRAINED
    } | {
        library_label(v): (published_name(v), [files["version", v]]) for v in PUBLISHED_VERSIONS
    }
    out = {}
    for label, (name, found) in groups.items():
        if any(f.regions != found[0].regions for f in found):
            raise ValueError(f"{label}: the seeds are of other regions")
        sums, errors = zip(*(f.of(name) for f in found), strict=True)
        out[label] = Model(
            found[0].regions, np.stack(sums), np.stack(errors), found[0].annotated
        )
    return out


def check_against_saved(
    models: Mapping[str, Model],
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    tolerance: float = 1e-3,
) -> pd.DataFrame:
    """The clear pixels removed and the contamination left at every bias against the saved
    sweeps: the largest gap, as a share of the pixels of a region over its dates. An error
    means that other weights, bands or patches were read."""
    rows = {}
    for _, label, _, test, units in cases(cloudsen12, published):
        model = models[label]
        codes, names = pd.factorize(np.asarray(units))
        if tuple(names) != model.regions:
            raise AssertionError(f"{label}: the regions are not those of the saved sweeps")
        gaps = []
        for counts, ours in zip(test, model.errors, strict=True):
            saved = np.zeros((len(names), len(ALONG), 2))
            np.add.at(saved, codes, mask_errors(counts[:, ALONG]))
            gaps.append(np.abs(ours[:, : len(ALONG)] - saved) / model.annotated.sum(axis=1)[:, None, None])
        rows[label] = {"largest gap (share of a region)": float(np.max(gaps))}
    table = pd.DataFrame(rows).T
    if (table > tolerance).any(axis=None):
        raise AssertionError(f"the masks differ from the saved sweeps:\n{table}")
    return table


def recipes(cloudsen12: Sweeps, published: PublishedSweeps) -> dict[str, dict[str, list[int]]]:
    """{model: {recipe: the mask of each seed}}. The two biases are those of E26, chosen on
    the validation split."""
    out = {}
    for _, label, validation, _, _ in cases(cloudsen12, published):
        found = positions(validation)
        seeds = len(validation)
        out[label] = {
            NONE: [0] * seeds,
            **{name: [p - ZERO for p in found[name]] for name in (LIMITED, BEST_SHADOW)},
            WIDER: [WIDENED + RADII.index(MAIN_RADIUS)] * seeds,
            WITHOUT_MASK: [NO_MASK] * seeds,
        }
        if min(min(at) for at in out[label].values()) < 0:
            raise ValueError(f"{label}: a bias below 0 was chosen, and none was composed")
    return out


# ---- tables ----------------------------------------------------------------------------


class _Drawn:
    """The draws of regions and seeds, shared by every quantity of a model."""

    def __init__(self, model: Model, draws: int, seed: int = 0):
        regions, seeds = len(model.regions), len(model.sums)
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, regions, (draws, regions))
        weights = np.stack([np.bincount(p, minlength=regions) for p in picks])
        self.weights = np.concatenate([np.ones((1, regions)), weights])
        self.seeds = np.concatenate([
            np.arange(seeds)[None], rng.integers(0, seeds, (draws, seeds))
        ])
        self.signs = rng.choice((-1.0, 1.0), (draws, regions))

    def total(self, values: np.ndarray) -> np.ndarray:
        """[draw, ...] of a sum over regions, mean of the seeds, from [seed, region, ...]; the
        first draw is the data as they are."""
        summed = np.einsum("br,kr...->bk...", self.weights, values)
        index = self.seeds.reshape(*self.seeds.shape, *[1] * (summed.ndim - 2))
        return np.take_along_axis(summed, index, axis=1).mean(axis=1)

    def swap(self, difference: np.ndarray) -> float:
        """p-value of swapping two masks inside each region, from [seed, region]."""
        mean = difference.mean(axis=0)
        beyond = np.abs(self.signs @ mean) >= abs(mean.sum()) - 1e-9
        return float((1 + beyond.sum()) / (1 + len(beyond)))


def _interval(values: np.ndarray) -> dict[str, float]:
    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
    return {"diff": values[0], "ci95 low": low, "ci95 high": high}


def _main_distance(sums: np.ndarray) -> np.ndarray:
    return sums[..., [AT[f"distance, {part}"] for part in PARTS]].sum(axis=-1)


def measures(sums: np.ndarray) -> dict[str, np.ndarray]:
    """{measure: (sum, pixels)} from [..., reference, SUMS]; the measure is 100 times the
    ratio, in points of reflectance or in % of the pixels."""
    first, wider = sums[..., 0, :], sums[..., 1, :]
    pixels = first[..., AT["pixels"]]
    return {
        DISTANCE: (_main_distance(first), pixels),
        EMPTY: (first[..., AT["pixels, empty"]], pixels),
        **{f"from {part}": (first[..., AT[f"distance, {part}"]], pixels) for part in PARTS},
        "distance B11": (first[..., AT["distance B11"]], pixels),
        "distance NDVI (x100)": (first[..., AT["distance NDVI"]], pixels),
        f"distance, {REFERENCES[1]}": (_main_distance(wider), wider[..., AT["pixels"]]),
    }


def _at_seeds(values: np.ndarray, masks_of: Sequence[int]) -> np.ndarray:
    """[seed, region, ...] of each seed at its own mask."""
    return np.stack([v[:, at] for v, at in zip(values, masks_of, strict=True)])


def table_recipes(
    models: Mapping[str, Model],
    chosen_masks: Mapping[str, Mapping[str, Sequence[int]]],
    draws: int | None = None,
) -> pd.DataFrame:
    """Every measure of each recipe and what it changes against the mask with no change.
    The p-values are of the main distance and of the two biases only, adjusted together."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for label, model in models.items():
        read = _Drawn(model, draws)
        found = {
            recipe: measures(_at_seeds(model.sums, at)) for recipe, at in chosen_masks[label].items()
        }
        for measure in found[NONE]:
            still, pixels = found[NONE][measure]
            base = read.total(pixels)
            before = 100 * read.total(still) / base
            for recipe, one in found.items():
                after = 100 * read.total(one[measure][0]) / base
                row = {"value": after[0], **_interval(after - before)}
                if measure == DISTANCE and recipe in (LIMITED, BEST_SHADOW):
                    row["p"] = read.swap(one[measure][0] - still)
                rows[label, recipe, measure] = row
    table = pd.DataFrame(rows).T.rename_axis(["model", "mask", "measure"])
    tested = table["p"].notna()
    table["p holm"] = pd.Series(holm(table["p"][tested]), table.index[tested])
    apart = (table["ci95 low"] > 0) | (table["ci95 high"] < 0)
    table["supported"] = apart & (table["p holm"] < significance.LEVEL)
    return table


def table_same_clear(models: Mapping[str, Model], draws: int | None = None) -> pd.DataFrame:
    """For each radius with no bias, the measures of the dilation and of the bias that
    removes the same clear pixels, matched again in every draw as in E27. "diff" is the bias
    minus the dilation."""
    draws = draws or significance.INTERVAL_DRAWS
    rows = {}
    for label, model in models.items():
        read = _Drawn(model, draws)
        removed = read.total(model.errors[..., 0].astype(float))
        path = removed[:, : len(ALONG)]
        for measure, (values, pixels) in measures(model.sums).items():
            level = 100 * read.total(values) / read.total(pixels[:, :, 0])[:, None]
            for at, radius in enumerate(RADII, start=WIDENED):
                of_bias = np.array([
                    np.interp(wanted, along, along_level, right=np.nan)
                    for wanted, along, along_level in zip(
                        removed[:, at], path, level[:, : len(ALONG)], strict=True
                    )
                ])
                change = of_bias - level[:, at]
                rows[label, radius, measure] = {
                    "metres": radius * PIXEL, "dilation": level[0, at], "bias": of_bias[0],
                    **(_interval(change) if np.isfinite(change[1:]).any() else {}),
                    "draws out of reach (%)": 100 * np.isnan(change[1:]).mean(),
                }
    return pd.DataFrame(rows).T.rename_axis(["model", "radius", "measure"])


def table_path(models: Mapping[str, Model]) -> pd.DataFrame:
    """Every measure along the bias and the dilation, with the clear pixels removed and the
    contamination left over the dates, in %; mean of the seeds."""
    kinds = [("bias", float(sweep.BIASES[p])) for p in ALONG]
    kinds += [("dilation (m)", float(r * PIXEL)) for r in RADII] + [(WITHOUT_MASK, 0.0)]
    rows = {}
    for label, model in models.items():
        errors = 100 * model.errors.sum(axis=1).mean(axis=0) / model.annotated.sum(axis=0)
        found = {
            name: 100 * values.sum(axis=1).mean(axis=0) / pixels.sum(axis=1).mean(axis=0)
            for name, (values, pixels) in measures(model.sums).items()
        }
        for at, kind in enumerate(kinds):
            rows[label, *kind] = {
                "clear removed (%)": errors[at, 0], "contamination left (%)": errors[at, 1],
                **{name: values[at] for name, values in found.items()},
            }
    return pd.DataFrame(rows).T.rename_axis(["model", "kind", "value"])


def table_best(
    models: Mapping[str, Model],
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    draws: int = 2000,
) -> pd.DataFrame:
    """The bias of lowest distance on the test, with 95% of the draws, beside the two chosen
    on the validation. It is read on the test itself, so it only says where the best is."""
    chosen_masks = recipes(cloudsen12, published)
    rows = {}
    for label, model in models.items():
        read = _Drawn(model, draws)
        values, _ = measures(model.sums[:, :, : len(ALONG)])[DISTANCE]
        best = sweep.BIASES[ALONG][read.total(values).argmin(axis=1)]
        low, high = np.percentile(best[1:], [2.5, 97.5])
        rows[label] = {
            "lowest distance": best[0], "low": low, "high": high,
            **{name: float(np.mean(sweep.BIASES[ALONG][chosen_masks[label][name]]))
               for name in (LIMITED, BEST_SHADOW)},
        }
    return pd.DataFrame(rows).T.rename_axis("model")


def table_by_views(
    models: Mapping[str, Model],
    chosen_masks: Mapping[str, Mapping[str, Sequence[int]]],
    draws: int | None = None,
    recipe: str = BEST_SHADOW,
    against: str = REFERENCES[0],
) -> pd.DataFrame:
    """The change of the distance with a bias, by the number of dates that the annotator
    calls clear in the pixel."""
    draws, of_reference = draws or significance.INTERVAL_DRAWS, REFERENCES.index(against)
    rows = {}
    for label, model in models.items():
        read = _Drawn(model, draws)
        moved, still = (
            _at_seeds(model.sums, chosen_masks[label][r])[:, :, of_reference]
            for r in (recipe, NONE)
        )
        for n in range(1, DATES + 1):
            pixels = read.total(still[..., AT[f"pixels, {n} clear"]])
            with np.errstate(divide="ignore", invalid="ignore"):
                change = 100 * read.total(
                    (moved - still)[..., AT[f"distance, {n} clear"]]
                ) / pixels
            rows[label, n] = {
                "pixels (%)": 100 * pixels[0] / still[..., AT["pixels"]].sum(axis=1).mean(),
                **_interval(change),
            }
    return pd.DataFrame(rows).T.rename_axis(["model", "clear dates"])


def _region_scores(
    test: Sequence[np.ndarray], units: Sequence[str], at: Sequence[int]
) -> dict[str, np.ndarray]:
    """The change of the BOA of each region, its dates added up, in shadow and in the mask of
    cloud and shadow; mean of the seeds."""
    codes, names = pd.factorize(np.asarray(units))
    changes: dict[str, list[np.ndarray]] = {"shadow": [], "mask": []}
    for counts, position in zip(test, at, strict=True):
        summed = np.zeros((len(names), 2, sweep.CLASSES, sweep.CLASSES))
        np.add.at(summed, codes, counts[:, [ZERO, ZERO + position]])
        for score, target in (("shadow", "shadow"), ("mask", "clear")):
            boa = sweep._boa(sweep.binary_counts(summed, target))
            changes[score].append(boa[:, 1] - boa[:, 0])
    return {score: np.mean(values, axis=0) for score, values in changes.items()}


def table_regions(
    models: Mapping[str, Model],
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    heaviest: Sequence[int] = (10, 20),
) -> pd.DataFrame:
    """How the change of the distance with the bias of best shadow score spreads over the
    regions, and which of the two scores goes with it. Not in the rule of E29."""
    chosen_masks = recipes(cloudsen12, published)
    rows = {}
    for _, label, _, test, units in cases(cloudsen12, published):
        model, masks_of = models[label], chosen_masks[label]
        moved, still = (
            _main_distance(_at_seeds(model.sums, masks_of[recipe])[:, :, 0]).mean(axis=0)
            for recipe in (BEST_SHADOW, NONE)
        )
        pixels = model.sums[0, :, 0, 0, AT["pixels"]]
        change, order = moved - still, np.argsort(-np.abs(moved - still))
        scores = _region_scores(test, units, masks_of[BEST_SHADOW])
        both = ~np.isnan(scores["shadow"]) & ~np.isnan(scores["mask"]) & (pixels > 0)
        per_pixel = pd.Series((change / np.maximum(pixels, 1))[both])
        rows[label] = {
            "change": 100 * change.sum() / pixels.sum(),
            "change (% of the distance)": 100 * change.sum() / still.sum(),
            **{f"change without the {n} heaviest": 100 * change[order[n:]].sum()
               / pixels[order[n:]].sum() for n in heaviest},
            "regions": int(both.sum()),
            "farther (%)": 100 * (per_pixel > 0).mean(),
            "shadow score rises (%)": 100 * (scores["shadow"][both] > 0).mean(),
            "mask score falls (%)": 100 * (scores["mask"][both] < 0).mean(),
            "shadow score right (%)":
                100 * np.mean((scores["shadow"][both] > 0) == (per_pixel < 0)),
            "mask score right (%)": 100 * np.mean((scores["mask"][both] > 0) == (per_pixel < 0)),
            **{f"rank correlation, {score}": per_pixel.corr(pd.Series(v[both]), "spearman")
               for score, v in scores.items()},
        }
    return pd.DataFrame(rows).T.rename_axis("model")


# ---- examples --------------------------------------------------------------------------

EXAMPLE_MODEL, EXAMPLE_SEED = "ocm", 0
QUANTILES = (10, 50, 90)


def pick_regions(
    models: Mapping[str, Model], chosen_masks: Mapping[str, Mapping[str, Sequence[int]]]
) -> pd.DataFrame:
    """The regions closest to three percentiles of the change of the distance with the bias
    of best shadow score, for the ensemble, mean of the seeds."""
    label = LABELS[EXAMPLE_MODEL]
    model = models[label]
    distance = {
        recipe: _main_distance(_at_seeds(model.sums, chosen_masks[label][recipe])[:, :, 0])
        for recipe in (NONE, BEST_SHADOW)
    }
    pixels = model.sums[0, :, 0, 0, AT["pixels"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        change = 100 * (distance[BEST_SHADOW] - distance[NONE]).mean(axis=0) / pixels
    table = pd.Series(change, index=pd.Index(model.regions, name="region")).dropna()
    rows, left = {}, table
    for q in QUANTILES:
        name = (left - np.percentile(table, q)).abs().idxmin()
        rows[name] = {"percentile": q, "change": table[name]}
        left = left.drop(name)
    return pd.DataFrame(rows).T.rename_axis("region")


def example_scores(store, device: str) -> Callable[[np.ndarray], Mapping[str, torch.Tensor]]:
    """The ensemble of the seed of the figure. scenes.checkpoints names what it reads."""
    members = l1c13_eval.load_members(store, EXAMPLE_SEED, device)
    parts = ENSEMBLES[EXAMPLE_MODEL]
    return sweep.member_scores({p: members[p] for p in parts}, {EXAMPLE_MODEL: parts}, device)


def collect(
    picked: pd.DataFrame,
    samples: Iterable[Sample],
    score: Callable[[np.ndarray], Mapping[str, torch.Tensor]],
    at: Mapping[str, Sequence[int]],
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """The composites of the picked regions for the figure, with the network of one seed.
    at is the masks of the ensemble, by recipe and seed."""
    shown = (NONE, BEST_SHADOW)
    arrays: dict[str, np.ndarray] = {}
    for dates in regions(samples):
        if dates[0].roi_id not in picked.index:
            continue
        region = read_region(dates, device)
        called = list(masks(torch.stack([
            threshold(score(s.image)[EXAMPLE_MODEL]) for s in dates
        ])))
        side = region.annotated.shape[1:]
        everything = median_of(region.values, region.usable)
        first = region.references[0]
        made = {"reference": torch.where(first.filled, first.composite, torch.nan)}
        for recipe in shown:
            clear = called[at[recipe][EXAMPLE_SEED]].flatten(1) & region.usable
            made[recipe] = torch.where(
                clear.any(dim=0), median_of(region.values, clear), everything
            )
            arrays[f"{region.name}|{recipe}|dates"] = (
                clear.sum(dim=0).reshape(side).cpu().numpy().astype(np.int8)
            )
        made[WITHOUT_MASK] = everything
        for name, composite in made.items():
            arrays[f"{region.name}|{name}"] = (
                composite[:MAIN_BANDS].reshape(MAIN_BANDS, *side).cpu().numpy().astype(np.float32)
            )
    lost = [name for name in picked.index if f"{name}|reference" not in arrays]
    if lost:
        raise ValueError(f"regions not found in the split: {lost}")
    return arrays


# ---- figures ---------------------------------------------------------------------------

SHADES = (("o", "#1c5cab"), ("s", "#c0481b"))


def _order(table: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(table.index.get_level_values("model")))


def figure_recipes(table: pd.DataFrame, measure: str = DISTANCE) -> Figure:
    """What each of the two biases changes in one measure. Left of 0 is a better image."""
    at_measure = table.xs(measure, level="measure")
    figure, ax = _forest(
        {recipe: (at_measure.xs(recipe, level="mask"), *shade)
         for recipe, shade in zip((LIMITED, BEST_SHADOW), SHADES, strict=True)},
        _order(table),
    )
    ax.set_xlabel(f"Change in {measure}")
    return figure


def figure_same_clear(table: pd.DataFrame, measure: str = DISTANCE) -> Figure:
    """The bias minus the dilation that removes the same clear pixels."""
    at_measure = table.xs((MAIN_RADIUS, measure), level=("radius", "measure"))
    figure, ax = _forest({f"{MAIN_RADIUS * PIXEL} m": (at_measure, *SHADES[0])}, _order(table))
    ax.set_xlabel(f"Bias minus dilation, {measure}")
    return figure


def figure_path(path: pd.DataFrame, best: pd.DataFrame) -> Figure:
    """The distance against the clear pixels removed, along the bias and the dilation."""
    names = _order(path)
    figure, axes = plt.subplots(
        2, 4, figsize=(10.5, 5.2), sharex=True, layout="constrained", squeeze=False
    )
    for ax, name in zip(axes.flat, names, strict=True):
        lines = path.loc[name].astype(float)
        bias = lines.loc["bias"]
        ax.plot(bias["clear removed (%)"], bias[DISTANCE], color=SHADES[0][1], label="bias")
        wider = pd.concat([bias.iloc[[0]], lines.loc["dilation (m)"]])
        ax.plot(wider["clear removed (%)"], wider[DISTANCE], color=SHADES[1][1], marker="s",
                ms=3, label="dilation")
        for recipe, marker in ((LIMITED, "o"), (BEST_SHADOW, "D")):
            x, y = (
                np.interp(float(best.loc[name, recipe]), bias.index, bias[column])
                for column in ("clear removed (%)", DISTANCE)
            )
            ax.plot(x, y, marker, color=SHADES[0][1], mec="white", ms=7, label=recipe, ls="none")
        ax.set_title(name, fontsize=9)
    axes[0, 0].legend(fontsize=7)
    figure.supxlabel("Clear pixels removed (%)")
    figure.supylabel(DISTANCE.capitalize())
    return figure


def figure_examples(arrays: Mapping[str, np.ndarray], picked: pd.DataFrame) -> Figure:
    """One row per region: the reference, no mask, the mask without and with the bias, all
    with the colours of the reference, and how much closer or farther the bias gets."""
    columns = {
        "reference": "Annotated mask", WITHOUT_MASK: "No mask", NONE: "Without the constant",
        BEST_SHADOW: "With the constant",
    }
    figure, axes = plt.subplots(
        len(picked), len(columns) + 1, figsize=(12, 2.7 * len(picked)),
        layout="constrained", squeeze=False,
    )
    rgb = [BANDS.index(band) for band in ("B04", "B03", "B02")]
    for row, (region, info) in zip(axes, picked.iterrows(), strict=True):
        expected = arrays[f"{region}|reference"]
        low, high = np.nanpercentile(expected[rgb], [2, 98])
        for ax, (name, title) in zip(row, columns.items(), strict=False):
            picture = np.moveaxis(arrays[f"{region}|{name}"][rgb], 0, -1)
            shown = np.clip((picture - low) / max(high - low, 1e-6), 0, 1)
            ax.imshow(np.where(np.isfinite(shown), shown, 1.0), interpolation="nearest")
            ax.set_title(title, fontsize=9)
        gaps = [
            np.abs(arrays[f"{region}|{name}"] - expected).mean(axis=0)
            for name in (NONE, BEST_SHADOW)
        ]
        drawn = row[-1].imshow(
            100 * (gaps[1] - gaps[0]), cmap="RdBu_r", vmin=-5, vmax=5, interpolation="nearest"
        )
        row[-1].set_title("Change in distance (points)", fontsize=9)
        figure.colorbar(drawn, ax=row[-1], shrink=0.8)
        row[0].set_ylabel(f"{region}\npercentile {info['percentile']:.0f}", fontsize=8)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    return figure


def save_tables(results_dir: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    for name, table in tables.items():
        table.to_csv(results_dir / f"phase2-v2-composite-{name}.csv")
