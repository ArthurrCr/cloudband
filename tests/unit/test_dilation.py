import types

import numpy as np
import pytest
import torch
from matplotlib.figure import Figure

from cloudband.eval import operating_point as op
from cloudband.pipelines import boa_price, final_mask, label_edges
from cloudband.pipelines import dilation as pipeline
from cloudband.pipelines.phase2_eval import published_name
from tests.unit.test_label_edges import models, samples
from tests.unit.test_operating_point import ENSEMBLES, Store

ZERO = pipeline.ZERO
GRID = torch.as_tensor(op.BIASES, dtype=torch.float32)


def scores_of(seed=0, side=36):
    noise = torch.from_numpy(np.random.default_rng(seed).normal(size=(4, side, side)))
    return torch.log_softmax(2 * noise.float(), dim=0)


@pytest.mark.parametrize("radius", pipeline.RADII)
def test_widening_takes_the_lowest_value_of_the_disc(radius):
    values = torch.from_numpy(np.random.default_rng(1).normal(size=(15, 17)))
    values[3, 4] = -torch.inf
    got = pipeline.widened(values, radius).numpy()
    rows, columns = np.indices(values.shape)
    for y, x in np.ndindex(*values.shape):
        near = (rows - y) ** 2 + (columns - x) ** 2 <= radius**2
        assert got[y, x] == values.numpy()[near].min()


@pytest.mark.parametrize("radius", [0, 2])
def test_the_counts_are_those_of_a_mask_widened_after_the_bias(radius):
    scores, annotated = scores_of(), torch.from_numpy(
        np.random.default_rng(2).integers(-1, 3, (36, 36))
    )
    counts = pipeline.count_mask(
        pipeline.widened(pipeline.threshold(scores), radius), annotated, GRID
    )
    rows, columns = np.indices((36, 36))
    for position in (0, ZERO, ZERO + 13):
        moved = scores.clone()
        moved[list(op.OUTPUTS["shadow"])] += GRID[position]
        clear = ~np.isin(moved.argmax(dim=0).numpy(), op.OUTPUTS["cloud"] + op.OUTPUTS["shadow"])
        wide = np.zeros_like(clear)
        for y, x in zip(*np.nonzero(~clear), strict=True):
            wide |= (rows - y) ** 2 + (columns - x) ** 2 <= radius**2
        for one in range(op.CLASSES):
            of_class = annotated.numpy() == one
            assert counts[position, one, op.SHADOW] == (wide & of_class).sum()
            assert counts[position, one, op.CLEAR] == (~wide & of_class).sum()


def test_radius_0_calls_clear_what_the_saved_sweep_does():
    scores, annotated = scores_of(3), torch.from_numpy(
        np.random.default_rng(4).integers(-1, 3, (36, 36))
    )
    ours = pipeline.count_mask(pipeline.threshold(scores), annotated, GRID)
    theirs = op.sweep_patch(scores, annotated, GRID)
    assert np.array_equal(ours[..., op.CLEAR], theirs[..., op.CLEAR])


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    folder = tmp_path_factory.mktemp("dilated")
    data = {"validation": samples(count=6), "test": samples(count=8)}
    cache = types.SimpleNamespace(samples=lambda split, table: iter(data[split]))
    calls = types.SimpleNamespace(loads=[], saved=[])

    def scores(version, device):
        network = models(strength=1.0, seed=int(10 * version))["swin"]
        found = torch.log_softmax(network.logits[0], dim=0)
        return lambda image: {published_name(version): found}

    def load(seed):
        calls.loads.append(seed)
        return models(strength=1.0, seed=seed)

    def run(scores=scores, load=load):
        pipeline.run(
            cache, dict.fromkeys(data), Store(), folder, "cpu",
            saved=calls.saved.extend, load=load, scores=scores, log=lambda text: None,
        )

    waiting = pipeline.pending(folder)
    run()
    trained = {
        ("", seed, split): op.sweep_models(data[split], models(strength=1.0, seed=seed), ENSEMBLES)
        for seed in range(5) for split in data
    }
    published = {
        (version, split): op.sweep_scores(
            data[split], scores(version, "cpu"), (published_name(version),)
        )
        for version in boa_price.PUBLISHED_VERSIONS for split in data
    }
    return types.SimpleNamespace(
        run=run, calls=calls, folder=folder, waiting=waiting, trained=trained,
        published=published, dilated=pipeline.load_sweeps(folder),
    )


def test_what_is_saved_is_not_made_again_nor_mixed_with_the_edges(swept):
    assert len(set(swept.waiting)) == (5 + 4) * 2
    assert sorted(swept.calls.saved) == sorted(swept.waiting)
    assert not set(swept.waiting) & set(label_edges.pending(swept.folder))
    assert swept.calls.loads == list(range(5)) and not pipeline.pending(swept.folder)

    def refused(*args):
        pytest.fail("a saved sweep was made again")

    swept.run(scores=refused, load=refused)


def test_radius_0_must_repeat_the_saved_sweeps(swept):
    table = pipeline.check_against_saved(swept.dilated, swept.trained, swept.published)
    assert len(table) == (5 + 4) * 2 and (table["largest gap (share of a patch)"] == 0).all()
    wrong = {**swept.dilated, 0: swept.dilated[2]}
    with pytest.raises(AssertionError, match="differs"):
        pipeline.check_against_saved(wrong, swept.trained, swept.published)


def test_a_wider_mask_calls_less_clear(swept):
    kept = [swept.dilated[r][0]["", 0, "test"].counts[..., op.CLEAR].sum() for r in pipeline.RADII]
    assert kept == sorted(kept, reverse=True) and kept[0] > kept[-1]


def test_each_recipe_is_the_cheapest_of_its_kind():
    errors = np.random.default_rng(5).integers(1, 1000, (7, len(op.BIASES), 2)).astype(float)
    for price in pipeline.PRICES:
        costs = errors[..., 0] + price * errors[..., 1]
        found = pipeline.recipes(errors, price)
        assert found[pipeline.BIAS][0] == 0 and found[pipeline.WIDER][1] == ZERO
        assert costs[found[pipeline.BIAS]] == costs[0].min()
        assert costs[found[pipeline.WIDER]] == costs[:, ZERO].min()
        assert costs[found[pipeline.BOTH]] == costs.min()


def test_the_cost_is_that_of_the_masks(swept):
    table = pipeline.table_cost(swept.dilated, draws=30)
    assert len(table) == 8 * len(pipeline.PRICES) * len(pipeline.PAIRS)
    for a, b in pipeline.PAIRS:
        rows = table.xs(f"{a} - {b}", level="comparison").astype(float)
        assert np.allclose(rows["diff"], rows[f"cost, {a}"] - rows[f"cost, {b}"])


def test_the_match_is_at_the_same_clear_pixels():
    path = np.stack([[[0, 100], [10, 60], [30, 40]]] * 3).astype(float)
    got = pipeline._left_at(np.array([5.0, 20.0, 31.0]), path)
    assert got[:2] == pytest.approx([80, 50]) and np.isnan(got[2])


def test_the_dilation_is_read_against_the_bias_that_removes_as_much(swept):
    table = pipeline.table_same_clear(swept.dilated, draws=30)
    assert len(table) == 8 * (len(pipeline.RADII) - 1)
    rows = table.astype(float)
    assert np.allclose(
        rows["diff"],
        rows["contamination left, bias (%)"] - rows["contamination left, dilation (%)"],
        equal_nan=True,
    )
    assert (rows["clear removed (%)"] >= rows["clear removed, no change (%)"]).all()


def test_with_no_dilation_the_score_changes_as_in_the_final_mask(swept):
    table = pipeline.table_mask_score(swept.dilated, swept.trained, swept.published, draws=30)
    label = next(m for m in table.index.get_level_values("model") if m.startswith("OCM"))
    test, validation = (
        [swept.trained["", s, split].of("ocm") for s in range(5)] for split in ("test", "validation")
    )
    moved, still = (
        final_mask.invalid_at(test, p) for p in (final_mask.chosen(validation), [ZERO] * 5)
    )
    rois = swept.trained["", 0, "test"].rois
    expected = op.contrast([(1, moved), (-1, still)], rois, draws=2)["diff"]["median BOA"]
    assert table.loc[(label, 0), "diff"] == pytest.approx(expected)
    adjusted = table["p holm"].astype(float)
    assert adjusted.xs(0, level="radius").isna().all() and adjusted.notna().sum() == 48


def test_the_figures_are_drawn(swept):
    same = pipeline.table_same_clear(swept.dilated, draws=30)
    costs = pipeline.table_cost(swept.dilated, draws=30)
    score = pipeline.table_mask_score(swept.dilated, swept.trained, swept.published, draws=30)
    for figure in (
        pipeline.figure_same_clear(same, radius=1), pipeline.figure_cost(costs),
        pipeline.figure_mask_score(score),
    ):
        assert isinstance(figure, Figure)
        figure.canvas.draw()


def test_the_dilation_can_be_read_as_an_addition_to_the_bias(swept):
    table = pipeline.table_cost(swept.dilated, draws=30, pairs=pipeline.SUM).astype(float)
    name = f"{pipeline.BOTH} - {pipeline.BIAS}"
    assert set(table.index.get_level_values("comparison")) == {name}
    assert np.allclose(
        table["diff"], table[f"cost, {pipeline.BOTH}"] - table[f"cost, {pipeline.BIAS}"]
    )


def test_the_path_starts_at_the_mask_with_no_change(swept):
    path = pipeline.table_path(swept.trained, swept.published)
    same = pipeline.table_same_clear(swept.dilated, draws=5).xs(1, level="radius")
    start = path.xs(0.0, level="bias").loc[same.index]
    assert np.allclose(start["clear removed (%)"], same["clear removed, no change (%)"])
    assert np.allclose(start["contamination left (%)"], same["contamination left, no change (%)"])
