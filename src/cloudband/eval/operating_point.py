"""What a bias on the shadow score alone does to a trained model.

A loss that weighs false negatives more (Focal Tversky, beta > alpha) predicts more of a
rare class. So does adding a constant b to that class's log-probability before the arg
max, with no training. Sweeping b separates the two: if a cross-entropy model with the
right b reaches the recall and the precision of the Focal Tversky one, the loss moved the
operating point; if it does not, the loss changed what the network separates.

The sweep needs one inference. A pixel becomes shadow once b exceeds its margin, the best
other log-probability minus the shadow one, and what it is otherwise does not depend on
b. So each patch keeps a histogram of the margins, and its confusion matrix at every b is
a cumulative sum. At b = 0 the counts are those of the ordinary arg max.

The bias is a hyperparameter: it is chosen on the validation split and read on the test.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval.experiments import (
    EXPERIMENTS,
    PREDICTED_SHADOW,
    PREDICTED_THICK_CLOUD,
    PREDICTED_THIN_CLOUD,
)
from cloudband.labels import cloudsen12 as labels
from cloudband.train.normalize import dynamic_z_score

# Added to the shadow log-probability; 0 is the arg max.
BIASES = np.round(np.arange(-40, 41) / 10, 1)
CLEAR, CLOUD, SHADOW = range(len(EXPERIMENTS))
CLASSES = len(EXPERIMENTS)


@dataclass(frozen=True)
class Sweep:
    """Pixels of every patch by annotated and predicted class, at every bias.

    counts[model, patch, bias, annotated, predicted], classes in the order of EXPERIMENTS.
    """

    models: tuple[str, ...]
    scenes: tuple[str, ...]
    rois: tuple[str, ...]
    biases: np.ndarray
    counts: np.ndarray

    def of(self, model: str) -> np.ndarray:
        return self.counts[self.models.index(model)]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with partial.open("wb") as handle:
            np.savez_compressed(
                handle, models=np.array(self.models), scenes=np.array(self.scenes),
                rois=np.array(self.rois), biases=self.biases, counts=self.counts,
            )
        partial.replace(path)

    @classmethod
    def load(cls, path: Path) -> Sweep:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                tuple(data["models"].tolist()), tuple(data["scenes"].tolist()),
                tuple(data["rois"].tolist()), data["biases"], data["counts"],
            )


def annotated_classes(annotation: np.ndarray) -> np.ndarray:
    """Class of each pixel in the order of EXPERIMENTS, -1 where there is no annotation."""
    classes = np.full(annotation.shape, -1, dtype=np.int64)
    for index, name in enumerate(EXPERIMENTS):
        classes[labels.label_masks(annotation)[name]] = index
    return classes


def sweep_patch(
    log_probabilities: torch.Tensor, annotated: torch.Tensor, biases: torch.Tensor
) -> np.ndarray:
    """counts[bias, annotated, predicted] of one patch, from its (4, H, W) scores."""
    others = log_probabilities.clone()
    others[PREDICTED_SHADOW] = -torch.inf
    best, winner = others.max(dim=0)
    cloud = (winner == PREDICTED_THICK_CLOUD) | (winner == PREDICTED_THIN_CLOUD)
    margin = best - log_probabilities[PREDICTED_SHADOW]
    # index of the first bias above the margin; len(biases) when none is
    first = torch.searchsorted(biases, margin.contiguous(), right=True)

    steps = len(biases) + 1
    keep = annotated >= 0
    key = (annotated[keep] * 2 + cloud[keep].long()) * steps + first[keep]
    histogram = torch.bincount(key, minlength=CLASSES * 2 * steps).reshape(CLASSES, 2, steps)
    histogram = histogram.cpu().numpy()

    turned = histogram.cumsum(axis=2)[:, :, :-1]
    stays = histogram.sum(axis=2, keepdims=True) - turned
    counts = np.empty((len(biases), CLASSES, CLASSES), dtype=np.int32)
    counts[:, :, CLEAR] = stays[:, 0].T
    counts[:, :, CLOUD] = stays[:, 1].T
    counts[:, :, SHADOW] = turned.sum(axis=1).T
    return counts


def sweep_models(
    samples: Iterable[Sample],
    members: Mapping[str, torch.nn.Module],
    ensembles: Mapping[str, tuple[str, ...]],
    device: str = "cpu",
    biases: np.ndarray = BIASES,
) -> Sweep:
    """The sweep of every member and ensemble, with the scoring of eval/phase2.score_models.

    An ensemble's score is the log of its members' mean softmax.
    """
    for model in members.values():
        model.to(device).eval()
    names = (*members, *ensembles)
    grid = torch.as_tensor(biases, dtype=torch.float32, device=device)
    scenes, rois, counts = [], [], []
    for sample in samples:
        annotated = torch.from_numpy(annotated_classes(sample.annotation)).to(device)
        image = torch.from_numpy(dynamic_z_score(sample.image.astype(np.float32)))
        with torch.no_grad():
            logits = {n: m(image.unsqueeze(0).to(device))[0].float() for n, m in members.items()}
            scores = {n: torch.log_softmax(v, dim=0) for n, v in logits.items()}
            for name, parts in ensembles.items():
                mean = torch.stack([torch.softmax(logits[p], dim=0) for p in parts]).mean(0)
                scores[name] = mean.log()
        counts.append(np.stack([sweep_patch(scores[n], annotated, grid) for n in names]))
        scenes.append(sample.identifier)
        rois.append(sample.roi_id)
    if not counts:
        raise ValueError("no samples were scored")
    return Sweep(names, tuple(scenes), tuple(rois), np.asarray(biases), np.stack(counts, axis=1))


# ---- metrics along the sweep -----------------------------------------------------


def binary_counts(confusion: np.ndarray, experiment: str) -> dict[str, np.ndarray]:
    """tp, tn, fp and fn of one class from [..., annotated, predicted]."""
    k = EXPERIMENTS.index(experiment)
    tp = confusion[..., k, k].astype(np.int64)
    fn = confusion[..., k, :].sum(axis=-1) - tp
    fp = confusion[..., :, k].sum(axis=-1) - tp
    return {"tp": tp, "tn": confusion.sum(axis=(-2, -1)) - tp - fn - fp, "fp": fp, "fn": fn}


def _boa(c: Mapping[str, np.ndarray]) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return 50 * (c["tp"] / (c["tp"] + c["fn"]) + c["tn"] / (c["tn"] + c["fp"]))


def curve(confusion: np.ndarray, biases: np.ndarray, experiment: str = "shadow") -> pd.DataFrame:
    """Metrics (%) of one model at every bias, from counts[patch, bias, ...].

    Recall, precision and F1 sum the pixels of the split; "median BOA" is the CloudSEN12
    convention, over the patches that hold the class and its complement.
    """
    pooled = binary_counts(confusion.sum(axis=0, dtype=np.int64), experiment)
    tp, fp, fn = pooled["tp"], pooled["fp"], pooled["fn"]
    with np.errstate(invalid="ignore", divide="ignore"):
        table = pd.DataFrame({
            "recall": 100 * tp / (tp + fn),
            "precision": 100 * tp / (tp + fp),
            "F1": 200 * tp / (2 * tp + fp + fn),
        })
    table["median BOA"] = np.nanmedian(_boa(binary_counts(confusion, experiment)), axis=0)
    return table.set_index(pd.Index(biases, name="bias"))


def best_bias(validation: pd.DataFrame, metric: str) -> float:
    """The bias of highest metric on the validation; among equals, the closest to 0."""
    best = validation.index[validation[metric] == validation[metric].max()]
    return float(min(best, key=abs))


def bias_for_recall(validation: pd.DataFrame, recall: float) -> float:
    """The bias whose validation recall is closest to the wanted one."""
    return float((validation["recall"] - recall).abs().idxmin())


def matched_recall(
    base: Sequence[tuple[np.ndarray, np.ndarray]],
    target: Sequence[tuple[np.ndarray, np.ndarray]],
    biases: np.ndarray,
) -> pd.DataFrame:
    """The base model moved to the target's shadow recall, seed by seed, read on the test.

    base and target are (validation, test) counts[patch, bias, ...] of each seed. The
    base's bias is the one that gives, on the validation, the recall that the target has
    there without a bias. The rows are the base as trained, the base moved and the target
    as trained: when the last two share recall and precision, the losses differ by an
    operating point only.
    """
    rows = []
    for seed, (b, t) in enumerate(zip(base, target, strict=True)):
        wanted = curve(t[0], biases).loc[0.0, "recall"]
        bias = bias_for_recall(curve(b[0], biases), wanted)
        base_test, target_test = curve(b[1], biases), curve(t[1], biases)
        rows += [
            {"seed": seed, "model": "base", "bias": 0.0, **base_test.loc[0.0]},
            {"seed": seed, "model": "base, moved", "bias": bias, **base_test.loc[bias]},
            {"seed": seed, "model": "target", "bias": 0.0, **target_test.loc[0.0]},
        ]
    return pd.DataFrame(rows).set_index(["model", "seed"])
