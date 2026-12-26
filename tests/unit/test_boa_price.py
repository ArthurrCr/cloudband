import types

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.figure import Figure

from cloudband.baselines import ocm
from cloudband.eval import operating_point as op
from cloudband.eval import phase2
from cloudband.pipelines import boa_price as pipeline
from cloudband.pipelines import kappaset, l1c13_eval
from cloudband.pipelines.kappaset import External
from cloudband.pipelines.phase2_eval import published_name
from tests.unit.test_operating_point import ENSEMBLES, Store, models
from tests.unit.test_phase2_evaluation import samples

FOLD = np.array([0, 1, 1, 2])


def test_a_bias_on_cloud_goes_on_thick_and_thin():
    data, members = samples(count=2), models()
    found = op.sweep_models(data, members, ENSEMBLES, experiment="cloud")
    scores = torch.log_softmax(members["swin"].logits[0], dim=0)
    for step in (0, 25, 40, 47, 80):
        moved = scores.clone()
        moved[[1, 2]] += op.BIASES[step]
        predicted = FOLD[moved.argmax(dim=0).numpy()]
        for patch, sample in enumerate(data):
            annotated = op.annotated_classes(sample.annotation)
            keep = annotated >= 0
            expected = np.zeros((3, 3), dtype=int)
            np.add.at(expected, (annotated[keep], predicted[keep]), 1)
            assert np.array_equal(found.of("swin")[patch, step], expected)


def test_both_sweeps_agree_where_there_is_no_bias():
    data, members = samples(count=3), models()
    zero = list(op.BIASES).index(0.0)
    shadow = op.sweep_models(data, members, ENSEMBLES)
    cloud = op.sweep_models(data, members, ENSEMBLES, experiment="cloud")
    assert np.array_equal(shadow.counts[:, :, zero], cloud.counts[:, :, zero])


def calibrated(share, patches=6, pixels=40000, seed=0):
    """Patches whose scores are the true posterior of a class with a given share."""
    rng, rows = np.random.default_rng(seed), []
    grid = torch.as_tensor(op.BIASES, dtype=torch.float32)
    for _ in range(patches):
        has = rng.random(pixels) < share
        signal = rng.normal(np.where(has, 1.5, 0.0), 1.0)
        logit = 1.5 * signal - 1.5**2 / 2 + np.log(share / (1 - share))
        scores = np.full((4, 1, pixels), -50.0, dtype=np.float32)
        scores[3, 0], scores[0, 0] = -np.logaddexp(0, -logit), -np.logaddexp(0, logit)
        annotated = torch.from_numpy(np.where(has, op.SHADOW, op.CLEAR)[None])
        rows.append(op.sweep_patch(torch.from_numpy(scores), annotated, grid))
    return np.stack(rows)


@pytest.mark.parametrize("share", [0.05, 0.12, 0.5, 0.9])
def test_a_calibrated_model_is_best_at_the_expected_bias(share):
    counts = calibrated(share)
    wanted = float(np.median(op.expected_bias(op.shares(counts, "shadow"))))
    assert wanted == pytest.approx(np.log((1 - share) / share), abs=0.1)
    assert op.best_bias(op.curve(counts, op.BIASES), "median BOA") == pytest.approx(
        wanted, abs=0.45
    )


def test_groups_go_from_the_rarest_and_leave_out_patches_without_the_class():
    parts = [calibrated(share, patches=4, pixels=4000, seed=i)
             for i, share in enumerate((0.05, 0.3, 0.8))]
    empty = parts[0][:2].copy()
    empty[:, :, op.CLEAR] += empty[:, :, op.SHADOW]
    empty[:, :, op.SHADOW] = 0
    counts = np.concatenate([*parts, empty])
    table = op.by_share([counts, counts], op.BIASES, "shadow", groups=3)
    assert table["patches"].tolist() == [4, 4, 4]
    assert table["class share (%)"].is_monotonic_increasing
    assert table["best bias"].is_monotonic_decreasing
    assert (table["median BOA gain"] >= 0).all()


# ---- the library's scores ------------------------------------------------------------


@pytest.fixture
def library(monkeypatch):
    """Stands for the package: raw outputs with the confidence option, else their arg max."""
    outputs = np.random.default_rng(0).normal(0, 3, (4, 8, 8)).astype(np.float32)
    calls = []

    def predict_from_array(
        input_array, patch_size=1, patch_overlap=0, inference_dtype="", batch_size=1,
        model_version=1.0, export_confidence=False, softmax_output=True,
    ):
        calls.append((export_confidence, softmax_output))
        present = ~(input_array == 0).all(axis=0)
        found = outputs if export_confidence else outputs.argmax(axis=0)[None]
        return found * present

    module = types.SimpleNamespace(predict_from_array=predict_from_array)
    monkeypatch.setitem(__import__("sys").modules, "omnicloudmask", module)
    return calls


def test_the_scores_of_the_library_give_its_mask_and_leave_empty_pixels_clear(library):
    stack = np.ones((3, 8, 8), dtype=np.uint16)
    stack[:, 0, :3] = 0
    scores = ocm.log_probabilities(stack)
    assert library == [(True, False)]
    assert np.array_equal(scores.argmax(axis=0), ocm.predict_array(stack))
    assert np.allclose(np.exp(scores).sum(axis=0), 1, atol=1e-5)
    annotated = torch.full((8, 8), op.SHADOW)
    counts = op.sweep_patch(
        torch.from_numpy(scores), annotated, torch.as_tensor(op.BIASES, dtype=torch.float32)
    )
    assert counts[:, op.SHADOW, op.CLEAR].min() >= 3


# ---- the pipeline --------------------------------------------------------------------


@pytest.fixture
def swept(tmp_path, monkeypatch):
    monkeypatch.setattr(op.contrast, "__defaults__", (20, 0))
    data = {"validation": samples(count=6), "test": samples(count=7)}
    cache = types.SimpleNamespace(samples=lambda split, table: iter(data[split]))
    tables = dict.fromkeys(data)
    calls = types.SimpleNamespace(loads=[], saved=[])

    def network(version):
        return models(seed=int(10 * version))["swin"]

    def scores(version, device):
        found = torch.log_softmax(network(version).logits[0], dim=0)
        return lambda image: {published_name(version): found}

    def load(seed):
        calls.loads.append(seed)
        return models(seed=seed)

    def run(scores=scores, load=load, cache=cache, tables=tables):
        silent = {"saved": calls.saved.extend, "log": lambda text: None}
        return (
            pipeline.run_published(cache, tables, tmp_path, "cpu", scores=scores, **silent),
            pipeline.run_cloud(cache, tables, Store(), tmp_path, "cpu", load=load, **silent),
        )

    waiting = pipeline.pending(tmp_path)
    published, cloud = run()
    shadow = {
        (suffix, seed, split): op.sweep_models(data[split], models(seed=seed), ENSEMBLES)
        for suffix in ("", " ft") for seed in range(5) for split in data
    }
    return types.SimpleNamespace(
        run=run, calls=calls, results=tmp_path, data=data, network=network, waiting=waiting,
        published=published, cloud=cloud, shadow=shadow,
    )


def test_every_sweep_is_saved_once_under_its_own_name(swept):
    assert len(set(swept.waiting)) == len(swept.waiting) == 4 * 2 + 5 * 2
    assert sorted(swept.calls.saved) == sorted(swept.waiting)
    assert pipeline.pending(swept.results) == []
    refused = lambda *args: pytest.fail("a saved sweep was made again")
    published, cloud = swept.run(scores=refused, load=refused, cache=None, tables=None)
    assert set(published) == set(swept.published) and set(cloud) == set(swept.cloud)


def test_a_session_that_stopped_goes_on_from_the_missing_seed(swept):
    pipeline.cloud_path(swept.results, 3, "test").unlink()
    swept.calls.loads.clear()
    swept.run()
    assert swept.calls.loads == [3]


def test_no_bias_is_checked_against_the_evaluation(swept, monkeypatch):
    frames = []
    for version in pipeline.PUBLISHED_VERSIONS:
        name = published_name(version)
        frames.append(phase2.score_models(swept.data["test"], {name: swept.network(version)}, {}))
    counts = pd.concat(frames, ignore_index=True)
    monkeypatch.setattr(l1c13_eval, "load_published", lambda results: counts)
    for seed in range(5):
        frame = phase2.score_models(swept.data["test"], models(seed=seed), ENSEMBLES)
        phase2.save_counts(frame, l1c13_eval.seed_counts_path(swept.results, seed))
    gaps = pipeline.check_against_counts(swept.published, swept.cloud, swept.results)
    assert len(gaps) == 5 and (gaps == 0).all()
    wrong = phase2.score_models(swept.data["test"], models(seed=77), ENSEMBLES)
    phase2.save_counts(wrong, l1c13_eval.seed_counts_path(swept.results, 2))
    with pytest.raises(AssertionError, match="differ from the saved counts"):
        pipeline.check_against_counts(swept.published, swept.cloud, swept.results)


def test_the_tables_of_the_published_versions(swept):
    table = pipeline.table_published(swept.published)
    assert len(table) == 4 * 3 and (table.xs("as published", level="point")["bias"] == 0).all()
    pairs = pipeline.table_published_at_equal_recall(swept.published, recall=60)["diff"]
    steps = pairs.unstack("OmniCloudMask")
    whole = steps["2.0 - 1.0"] + steps["3.0 - 2.0"] + steps["4.0 - 3.0"]
    assert np.allclose(whole, steps["4.0 - 1.0"])
    assert isinstance(pipeline.figure_published(swept.published), Figure)


def test_shadow_is_set_against_cloud_and_against_the_share_of_the_class(swept):
    control = pipeline.table_control(swept.shadow, swept.cloud)
    assert len(control) == 2 * 4 and control.notna().all().all()
    share = control["class share (%)"].groupby("class").first() / 100
    assert np.allclose(
        control["expected bias"].groupby("class").first(), np.log((1 - share) / share), atol=0.2
    )

    names = [kappaset.member_name(m, "", s) for s in range(5) for m in pipeline.TRAINED]
    counts = np.stack([swept.shadow["", s, "test"].of(m) for s in range(5)
                       for m in pipeline.TRAINED])
    test = swept.shadow["", 0, "test"]
    external = External(op.Sweep(tuple(names), test.scenes, test.rois, test.biases, counts))
    table = pipeline.table_by_share(swept.shadow, swept.cloud, external)
    assert list(dict.fromkeys(table.index.get_level_values("setting"))) == list(pipeline.SETTINGS)
    here, there = (table.loc[name] for name in pipeline.SETTINGS[:2])
    pd.testing.assert_frame_equal(here, there)
    figure = pipeline.figure_by_share(table)
    assert isinstance(figure, Figure) and len(figure.axes) == 3
    rare = table.assign(**{"expected bias": table["expected bias"] + 5})
    low, high = pipeline.figure_by_share(rare).axes[0].get_xlim()
    assert low < rare["expected bias"].min() and high > rare["expected bias"].max()
