import types

import numpy as np
import pytest
import torch
from matplotlib.figure import Figure

from cloudband.acquisition.remote_zip import Entry
from cloudband.datasets.cloudsen12 import NODATA_VALUE
from cloudband.datasets.kappaset import Tile
from cloudband.eval import operating_point as op
from cloudband.pipelines import boa_price, dilation, kappaset
from cloudband.pipelines import joint as pipeline
from cloudband.pipelines.cost_curve import mask_errors
from cloudband.pipelines.phase2_eval import published_name
from tests.unit.test_label_edges import models, samples
from tests.unit.test_operating_point import ENSEMBLES, Store

ZERO, SHADOW, EVERY, SUM = pipeline.ZERO, pipeline.SHADOW, pipeline.EVERY, pipeline.SUM
GRID = torch.as_tensor(op.BIASES, dtype=torch.float32)
CLEAR_OUTPUT = 0


def scores_of(seed=0, side=30):
    noise = torch.from_numpy(np.random.default_rng(seed).normal(size=(4, side, side)))
    return torch.log_softmax(2 * noise.float(), dim=0)


def annotated_of(seed=1, side=30):
    return torch.from_numpy(np.random.default_rng(seed).integers(-1, 3, (side, side)))


@pytest.mark.parametrize("position", [0, ZERO, ZERO + 7, len(op.BIASES) - 1])
def test_the_counts_are_those_of_the_mask_that_each_rule_asks_for(position):
    scores, annotated, bias = scores_of(), annotated_of(), float(GRID[position])
    contaminated = scores[1:]
    masked = {
        EVERY: contaminated.max(dim=0).values + bias >= scores[CLEAR_OUTPUT],
        SUM: contaminated.exp().sum(dim=0).log() + bias >= scores[CLEAR_OUTPUT],
    }
    named = np.where(contaminated.argmax(dim=0).numpy() == 2, op.SHADOW, op.CLOUD)
    for way, mask in masked.items():
        counts = pipeline.sweep_mask(scores, annotated, GRID, way)[position]
        called = np.where(mask.numpy(), named, op.CLEAR)
        for one in range(op.CLASSES):
            for other in range(op.CLASSES):
                found = ((annotated.numpy() == one) & (called == other)).sum()
                assert counts[one, other] == found


def test_the_constant_on_every_class_is_the_same_as_one_taken_from_clear():
    scores, annotated = scores_of(2), annotated_of(3)
    counts = pipeline.sweep_mask(scores, annotated, GRID, EVERY)
    for position in (3, ZERO, ZERO + 12):
        moved = scores.clone()
        moved[CLEAR_OUTPUT] -= GRID[position]
        clear = moved.argmax(dim=0).numpy() == CLEAR_OUTPUT
        for one in range(op.CLASSES):
            here = annotated.numpy() == one
            assert counts[position, one, op.CLEAR] == (clear & here).sum()


def test_the_log_of_the_price_is_the_best_constant_of_the_sum_when_calibrated():
    generator = np.random.default_rng(5)
    scores = torch.log_softmax(
        torch.from_numpy(generator.normal(scale=1.5, size=(4, 700, 700))).float(), dim=0
    )
    chances = scores.exp().numpy().reshape(4, -1).cumsum(axis=0)
    drawn = (generator.random(chances.shape[1]) > chances[:3]).sum(axis=0)
    truth = np.array([op.CLEAR, op.CLOUD, op.CLOUD, op.SHADOW])[drawn].reshape(700, 700)
    counts = pipeline.sweep_mask(scores, torch.from_numpy(truth), GRID, SUM)
    for price in (2.0, 5.0):
        best = pipeline.cheapest(mask_errors(counts), [price])[0]
        assert abs(op.BIASES[best] - np.log(price)) <= 0.15


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    folder = tmp_path_factory.mktemp("joint")
    data = {"validation": samples(count=6), "test": samples(count=8)}
    cache = types.SimpleNamespace(samples=lambda split, table: iter(data[split]))

    def scores(version, device):
        network = models(strength=1.0, seed=int(10 * version))["swin"]
        found = torch.log_softmax(network.logits[0], dim=0)
        return lambda image: {published_name(version): found}

    def load(seed):
        return models(strength=1.0, seed=seed)

    for one in (pipeline, dilation):
        one.run(cache, dict.fromkeys(data), Store(), folder, "cpu", load=load, scores=scores,
                log=lambda text: None)
    trained = {
        ("", seed, split): op.sweep_models(data[split], load(seed), ENSEMBLES)
        for seed in range(5) for split in data
    }
    published = {
        (version, split): op.sweep_scores(
            data[split], scores(version, "cpu"), (published_name(version),)
        ) for version in boa_price.PUBLISHED_VERSIONS for split in data
    }
    joint = pipeline.load_sweeps(folder)
    return types.SimpleNamespace(
        folder=folder, trained=trained, published=published, joint=joint, scores=scores,
        load=load, found=pipeline.models(
            joint, trained, published, dilation.load_sweeps(folder)
        ),
    )


def test_every_sweep_is_saved_under_a_name_of_its_own(swept):
    assert not pipeline.pending(swept.folder) and not dilation.pending(swept.folder)
    assert len(list(swept.folder.rglob("*joint*"))) == (5 + 4) * 2


def test_with_no_bias_the_mask_is_the_saved_one(swept):
    table = pipeline.check_against_saved(swept.joint, swept.trained, swept.published)
    assert (table == 0).all().all()
    wrong = {**swept.joint, EVERY: swept.joint[SUM]}
    with pytest.raises(AssertionError, match="differ"):
        pipeline.check_against_saved(wrong, swept.trained, swept.published)


def test_the_same_clear_pixels_are_lost_in_every_way(swept):
    table = pipeline.table_same_clear(swept.found, draws=30)
    assert set(table.index.unique("way")) == {
        pipeline.WAYS[EVERY], pipeline.WAYS[SUM], pipeline.WIDER
    }
    assert len(table) == 8 * 3
    reached = table[table["contamination left (%)"].notna()]
    assert len(reached)
    assert np.allclose(
        reached["diff"].astype(float),
        (reached["contamination left (%)"]
         - reached["contamination left, shadow constant (%)"]).astype(float),
    )


def test_the_cost_is_the_lowest_of_the_validation_read_on_the_test(swept):
    table = pipeline.table_cost(swept.found, prices=(2.0,), draws=30)
    assert len(table) == 8 * len(pipeline.PAIRS)
    name, model = next(iter(swept.found.items()))
    for way, label in pipeline.WAYS.items():
        expected = []
        for validation, test in zip(model.validation[way], model.test[way], strict=True):
            of_bias = [
                errors[0] + 2 * errors[1] for errors in mask_errors(validation).sum(axis=0)
            ]
            lowest = [i for i, c in enumerate(of_bias) if c == min(of_bias)]
            at = min(lowest, key=lambda i: abs(op.BIASES[i]))
            removed, left = mask_errors(test[:, at]).sum(axis=0)
            expected.append(100 * (removed + 2 * left) / test[:, at].sum())
        assert table.loc[name].iloc[0][f"cost, {label}"] == pytest.approx(np.mean(expected))
    adjusted = table["p holm"].astype(float)
    assert adjusted.notna().sum() == 8 * len(pipeline.TESTED)


def test_the_scores_change_by_the_difference_of_the_medians(swept):
    table = pipeline.table_scores(swept.found, draws=20)
    assert len(table) == 8 * 2 * 5
    assert np.allclose(
        table["diff"].astype(float), (table["with"] - table["without"]).astype(float)
    )


def test_the_figures_are_drawn(swept):
    for figure in (
        pipeline.figure_same_clear(pipeline.table_same_clear(swept.found, draws=20)),
        pipeline.figure_log_price(pipeline.table_log_price(swept.found)),
    ):
        assert isinstance(figure, Figure)
        figure.canvas.draw()


# ---- KappaSet ------------------------------------------------------------------------------


def test_kappaset_goes_on_from_the_missing_shard_and_reads_the_six_models(
    swept, tmp_path, monkeypatch
):
    monkeypatch.setattr(kappaset, "SHARD_TILES", 4)
    monkeypatch.setattr(kappaset, "REQUEST_TILES", 2)
    monkeypatch.setattr(kappaset, "MINIMUM_CLOUD_BOA", 0.0)
    monkeypatch.setattr(
        kappaset.l1c13_eval, "load_members",
        lambda store, seed, device, chosen: swept.load(seed),
    )
    data = samples(count=10)
    tiles = [
        Tile(Entry(s.identifier, 0, 0, 0, 0, 0), f"product{i // 2}", True)
        for i, s in enumerate(data)
    ]
    by_path = {s.identifier: s for s in data}
    calls = types.SimpleNamespace(loads=0, saved=[])

    def load():
        calls.loads += 1
        return pipeline.load_scores(Store(), "cpu", swept.scores)

    def score():
        pipeline.score_kappaset(
            tiles, tmp_path, lambda block: [by_path[t.path] for t in block], load, "cpu",
            saved=calls.saved.extend, log=lambda text: None,
        )

    score()
    assert calls.loads == 1 and len(calls.saved) == 3 * 2
    calls.saved[3].unlink()
    calls.saved.clear()
    score()
    assert calls.loads == 2 and len(calls.saved) == 2
    score()
    assert calls.loads == 2

    found = pipeline.kappaset_models(
        tiles, tmp_path, {"product4"}, swept.trained, swept.published, swept.joint,
        dilation.load_sweeps(swept.folder),
    )
    assert len(found) == 6
    for model in found.values():
        assert set(model.units) == {f"product{i}" for i in range(4)}
        assert model.test[SHADOW][0].shape == (8, len(op.BIASES), 3, 3)
        no_bias = model.test[SHADOW][0][:, ZERO, :, op.CLEAR]
        assert np.array_equal(no_bias, model.test[EVERY][0][:, ZERO, :, op.CLEAR])
        assert np.array_equal(no_bias, model.widened[0][:, 0, :, op.CLEAR])
    same = pipeline.table_same_clear(found, draws=20)
    assert len(same) == 6 * 3
    cost = pipeline.table_cost(found, prices=(2.0,), draws=20)
    assert len(cost) == 6 * len(pipeline.PAIRS)
    scores = pipeline.table_kappaset_scores(found, draws=20)
    assert len(scores) == 2 * 6 * 2 and scores["p holm"].notna().all()


def test_the_published_versions_get_zero_where_a_tile_has_no_data(swept, monkeypatch):
    monkeypatch.setattr(
        kappaset.l1c13_eval, "load_members",
        lambda store, seed, device, chosen: swept.load(seed),
    )
    seen = []

    def published(version, device):
        def score(image):
            seen.append(image)
            return swept.scores(version, device)(image)
        return score

    image = samples(count=1)[0].image.copy()
    image[:, :4] = NODATA_VALUE
    image[0, 10, 10] = NODATA_VALUE
    found = pipeline.load_scores(Store(), "cpu", published)(image)
    assert set(found) >= set(pipeline.networks())
    assert len(seen) == len(pipeline.VERSIONS)
    for given in seen:
        assert (given[:, :4] == 0).all() and np.array_equal(given[:, 4:], image[:, 4:])
