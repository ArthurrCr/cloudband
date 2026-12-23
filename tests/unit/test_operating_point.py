import types

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.figure import Figure

from cloudband.eval import operating_point as op
from cloudband.eval import phase2
from cloudband.eval.experiments import EXPERIMENTS
from cloudband.pipelines import l1c13_eval
from cloudband.pipelines import operating_point as pipeline
from tests.unit.test_phase2_evaluation import Fixed, annotation, samples

ENSEMBLES = {"ocm": ("regnety", "convnext")}


def models(strength=2.0, seed=0):
    truth = annotation(0)
    names = ("regnety", "convnext", "swin")
    return {n: Fixed(truth, strength=strength, seed=seed + i) for i, n in enumerate(names)}


def test_every_bias_counts_what_the_arg_max_of_the_moved_scores_counts():
    data, members = samples(count=2), models()
    found = op.sweep_models(data, members, ENSEMBLES)
    softmax = {n: torch.softmax(m.logits[0], dim=0) for n, m in members.items()}
    softmax["ocm"] = (softmax["regnety"] + softmax["convnext"]) / 2
    fold = np.array([0, 1, 1, 2])
    for model, probabilities in softmax.items():
        for step in (0, 25, 40, 47, 80):
            moved = probabilities.log()
            moved[3] += op.BIASES[step]
            predicted = fold[moved.argmax(dim=0).numpy()]
            for patch, sample in enumerate(data):
                annotated = op.annotated_classes(sample.annotation)
                expected = np.zeros((3, 3), dtype=int)
                keep = annotated >= 0
                np.add.at(expected, (annotated[keep], predicted[keep]), 1)
                assert np.array_equal(found.of(model)[patch, step], expected)


def test_without_a_bias_the_counts_are_those_of_the_evaluation():
    data, members = samples(count=3), models()
    found = op.sweep_models(data, members, ENSEMBLES)
    scored = phase2.score_models(data, members, ENSEMBLES).set_index(["model", "experiment"])
    zero = list(op.BIASES).index(0.0)
    for model in found.models:
        for experiment in EXPERIMENTS:
            got = op.binary_counts(found.of(model)[:, zero], experiment)
            expected = scored.loc[(model, experiment)]
            assert list(expected["scene"]) == list(found.scenes)
            for name in ("tp", "tn", "fp", "fn"):
                assert np.array_equal(got[name], expected[name].to_numpy())


def test_a_sweep_survives_the_disk(tmp_path):
    found = op.sweep_models(samples(count=2), models(), ENSEMBLES)
    found.save(tmp_path / "deep" / "sweep.npz")
    back = op.Sweep.load(tmp_path / "deep" / "sweep.npz")
    assert back.models == found.models and back.scenes == found.scenes and back.rois == found.rois
    assert np.array_equal(back.counts, found.counts) and np.array_equal(back.biases, found.biases)
    assert not list(tmp_path.rglob("*.partial"))


def test_recall_grows_with_the_bias():
    found = op.sweep_models(samples(count=2), models(), ENSEMBLES)
    table = op.curve(found.of("swin"), found.biases)
    assert (table["recall"].diff().dropna() >= 0).all()
    assert table["recall"].iloc[-1] > table["recall"].iloc[0]


def test_the_best_bias_breaks_ties_towards_no_bias():
    table = pd.DataFrame({"F1": [3.0, 5.0, 5.0, 1.0]}, index=[-1.0, -0.5, 0.2, 1.0])
    assert op.best_bias(table, "F1") == 0.2


def test_a_model_that_differs_by_a_bias_only_is_matched_exactly():
    """The target is the base with +1 on its shadow score: the moved base must equal it."""
    data, members = samples(count=4), {"swin": models()["swin"]}
    base = op.sweep_models(data, members, {}).of("swin")
    shifted = Fixed(annotation(0))
    shifted.logits = members["swin"].logits.clone()
    shifted.logits[0, 3] += 1.0
    target = op.sweep_models(data, {"swin": shifted}, {}).of("swin")
    table = op.matched_recall([(base, base)], [(target, target)], op.BIASES)
    moved, wanted = table.loc[("base, moved", 0)], table.loc[("target", 0)]
    assert moved["bias"] == pytest.approx(1.0)
    for metric in ("recall", "precision", "F1", "median BOA"):
        assert moved[metric] == pytest.approx(wanted[metric])


class Store:
    def checkpoint_path(self, name):
        return name


@pytest.fixture
def swept(tmp_path):
    data = {"validation": samples(count=4), "test": samples(count=5)}
    cache = types.SimpleNamespace(samples=lambda split, table: iter(data[split]))
    calls = types.SimpleNamespace(loads=[], fetched=[], saved=[])

    def load(seed, chosen):
        calls.loads.append((chosen.name, seed))
        return models(seed=seed + (50 if chosen is pipeline.LOSS_EXPERIMENT else 0))

    def run(load=load):
        return pipeline.run(
            cache, dict.fromkeys(data), Store(), tmp_path, "cpu",
            fetch=calls.fetched.append, saved=calls.saved.append, load=load, log=lambda m: None,
        )

    return types.SimpleNamespace(
        run=run, calls=calls, results=tmp_path, data=data, load=load, sweeps=run()
    )


def test_each_seed_of_each_loss_is_swept_once_and_sent(swept):
    expected = [(name, seed) for name in ("l1c13", "l1c13-ft") for seed in range(5)]
    assert swept.calls.loads == expected
    assert all(len(names) == 3 for names in swept.calls.fetched)
    assert [len(paths) for paths in swept.calls.saved] == [2] * 10
    again = swept.run(load=lambda *a: pytest.fail("a saved seed was swept again"))
    assert set(again) == set(swept.sweeps) and len(again) == 20


def test_a_session_that_stopped_goes_on_from_the_missing_split(swept):
    pipeline.sweep_path(swept.results, pipeline.LOSS_EXPERIMENT, 3, "test").unlink()
    swept.calls.loads.clear()
    swept.run()
    assert swept.calls.loads == [("l1c13-ft", 3)]


def test_the_sweep_is_checked_against_the_saved_counts(swept):
    for chosen in pipeline.LOSSES.values():
        for seed in range(5):
            frame = phase2.score_models(
                swept.data["test"], swept.load(seed, chosen), pipeline.ENSEMBLES
            )
            phase2.save_counts(frame, l1c13_eval.seed_counts_path(swept.results, seed, chosen))
    assert pipeline.check_against_counts(swept.sweeps, swept.results) == 0.0
    wrong = phase2.score_models(swept.data["test"], models(seed=99), pipeline.ENSEMBLES)
    phase2.save_counts(wrong, l1c13_eval.seed_counts_path(swept.results, 0))
    with pytest.raises(AssertionError, match="differs from the saved counts"):
        pipeline.check_against_counts(swept.sweeps, swept.results)


def test_the_tables_and_the_figure_cover_every_network_and_loss(swept):
    matched = pipeline.table_matched_recall(swept.sweeps)
    assert len(matched) == 4 * 3
    best = pipeline.table_best_bias(swept.sweeps)
    assert len(best) == 3 * 8
    assert (best.loc["as trained", "bias"] == 0).all()
    figure = pipeline.figure_curves(swept.sweeps)
    assert isinstance(figure, Figure) and len(figure.axes) == 4


def shadow_counts(rng, seeds=3, patches=20):
    return rng.integers(1, 50, (seeds, patches, 4)).astype(float)


def test_a_contrast_is_the_difference_of_the_metrics_and_zero_with_itself():
    rng = np.random.default_rng(0)
    a, b = shadow_counts(rng), shadow_counts(rng)
    rois = [str(i // 5) for i in range(20)]
    table = op.contrast([(1, a), (-1, b)], rois, draws=200)

    def f1(counts):
        tp, _, fp, fn = counts.sum(axis=1).T
        return (200 * tp / (2 * tp + fp + fn)).mean()

    assert table.loc["F1", "diff"] == pytest.approx(f1(a) - f1(b))
    assert (table["ci95 low"] <= table["ci95 high"]).all()
    same = op.contrast([(1, a[:1]), (-1, a[:1])], rois, draws=50)
    assert np.allclose(same, 0)


def test_the_contrast_agrees_with_the_paired_comparison_of_the_evaluation():
    data = samples(count=20)
    members = {"a": models(3.0)["swin"], "b": models(1.0, seed=7)["swin"]}
    found = op.sweep_models(data, members, {})
    zero = list(op.BIASES).index(0.0)
    terms = [(sign, op.shadow_at([found.of(m)], [zero])) for m, sign in (("a", 1), ("b", -1))]
    table = op.contrast(terms, found.rois, draws=50)
    counts = {0: phase2.score_models(data, members, {})}
    paired = phase2.paired_comparison(counts, "a", "b", "roi").loc["shadow"]
    assert table.loc["BOA per ROI", "diff"] == pytest.approx(100 * paired["mean diff"])


def test_the_tables_at_equal_recall_bring_the_recalls_together(swept, monkeypatch):
    monkeypatch.setattr(op.contrast, "__defaults__", (20, 0))
    loss = pipeline.table_loss_at_equal_recall(swept.sweeps)["diff"].unstack("metric")
    assert len(loss) == 8
    trained = loss.xs("as trained", level="cross entropy")["recall"].abs()
    moved = loss.xs("equal recall", level="cross entropy")["recall"].abs()
    assert moved.mean() <= trained.mean()
    networks = pipeline.table_architecture_at_equal_recall(swept.sweeps, recall=60)["diff"]
    table = networks.unstack("metric")
    for point in ("as trained", "recall 60%"):
        difference = table.loc[(point, "Focal Tversky")] - table.loc[(point, "cross entropy")]
        assert np.allclose(table.loc[(point, "change with the loss")], difference)
