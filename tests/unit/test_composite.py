import types

import numpy as np
import pytest
import torch
from matplotlib.figure import Figure

from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval import operating_point as op
from cloudband.pipelines import boa_price, dilation, label_edges
from cloudband.pipelines import composite as pipeline
from cloudband.pipelines.phase2_eval import published_name
from tests.unit.test_label_edges import SIDE, annotation, models
from tests.unit.test_operating_point import ENSEMBLES, Store

AT = pipeline.AT


def dates(count, seed=0):
    """count regions of five dates, each with other clouds and other reflectances."""
    rng = np.random.default_rng(seed)
    return [
        Sample(
            identifier=f"r{r}d{d}",
            image=rng.integers(100, 5000, (13, SIDE, SIDE)).astype(np.uint16),
            annotation=annotation(10 * r + d), roi_id=f"ROI_{r}",
        )
        for r in range(count) for d in range(pipeline.DATES)
    ]


def drawn(seed=0, pixels=400):
    rng = np.random.default_rng(seed)
    values = torch.from_numpy(rng.uniform(0.01, 0.6, (5, len(pipeline.BANDS), pixels))).float()
    usable, clear, called = (torch.from_numpy(rng.random((3, 5, pixels)) < p)
                             for p in (0.95, 0.5, 0.5))
    return values, usable[0], clear[1] & usable[0], called[2] & usable[0]


def test_the_median_is_that_of_the_valid_dates():
    values, _, clear, _ = drawn()
    got = pipeline.median_of(values, clear).numpy()
    for pixel in range(got.shape[1]):
        dates_in = clear[:, pixel].numpy()
        if dates_in.any():
            expected = np.median(values[dates_in, :, pixel].numpy(), axis=0)
            assert np.allclose(got[:, pixel], expected)
        else:
            assert np.isinf(got[:, pixel]).all()


def test_the_sums_are_those_of_the_two_composites():
    values, usable, clear, called = drawn(1)
    sums = pipeline.distance_sums(values, usable, called, pipeline.reference(values, clear))
    expected = dict.fromkeys(pipeline.SUMS, 0.0)
    v, u, r, c = (x.numpy() for x in (values, usable, clear, called))
    for pixel in range(v.shape[2]):
        if not r[:, pixel].any():
            continue
        empty = not c[:, pixel].any()
        used = u[:, pixel] if empty else c[:, pixel]
        made, wanted = (np.median(v[d, :, pixel], axis=0) for d in (used, r[:, pixel]))
        gap = np.abs(made - wanted)
        lost, let_in = (r & ~c)[:, pixel].any(), (c & ~r)[:, pixel].any()
        views = r[:, pixel].sum()
        expected["pixels"] += 1
        expected[f"pixels, {views} clear"] += 1
        expected[f"distance, {views} clear"] += gap[:4].mean()
        for band, one in zip(pipeline.BANDS, gap, strict=True):
            expected[f"distance {band}"] += one
        index = [(x[3] - x[2]) / (x[3] + x[2]) for x in (made, wanted)]
        expected["distance NDVI"] += abs(index[0] - index[1])
        if empty or lost or let_in:
            part = "empty" if empty else (
                "both" if lost and let_in else
                "clear dates lost" if lost else "contamination let in"
            )
            expected[f"pixels, {part}"] += 1
            expected[f"distance, {part}"] += gap[:4].mean()
    assert np.allclose(sums, [expected[name] for name in pipeline.SUMS], rtol=1e-4)


def test_the_mask_of_the_annotator_is_at_no_distance():
    values, usable, clear, _ = drawn(2)
    sums = pipeline.distance_sums(values, usable, clear, pipeline.reference(values, clear))
    zero = [AT[n] for n in pipeline.SUMS if not n.startswith("pixels") or n[8:] in pipeline.PARTS]
    assert (sums[zero] == 0).all() and sums[AT["pixels"]] > 0


def test_the_masks_are_the_bias_the_dilation_and_no_mask():
    scores = torch.log_softmax(
        torch.from_numpy(np.random.default_rng(3).normal(size=(5, 4, 20, 20))).float(), dim=1
    )
    limits = torch.stack([dilation.threshold(s) for s in scores])
    found = list(pipeline.masks(limits))
    assert len(found) == pipeline.MASKS and found[-1].all()
    for at in (0, 7):
        moved = scores.clone()
        moved[:, list(op.OUTPUTS["shadow"])] += float(op.BIASES[pipeline.ALONG[at]])
        contaminated = torch.tensor(op.OUTPUTS["cloud"] + op.OUTPUTS["shadow"])
        assert torch.equal(found[at], ~torch.isin(moved.argmax(dim=1), contaminated))
    kept = [int(mask.sum()) for mask in found[pipeline.WIDENED : pipeline.NO_MASK]]
    assert kept == sorted(kept, reverse=True) and kept[0] < int(found[0].sum())


def test_a_region_must_have_its_five_dates_together():
    good = dates(2)
    assert [len(d) for d in pipeline.regions(good)] == [5, 5]
    with pytest.raises(ValueError, match="ROI_1"):
        list(pipeline.regions(good[:-1]))
    with pytest.raises(ValueError, match="expected 5"):
        list(pipeline.regions([*good[:3], *good[5:], *good[3:5]]))


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("composite")
    data = {"validation": dates(2, seed=1), "test": dates(4)}
    asked = []

    def of_split(split, table):
        asked.append(split)
        return iter(data[split])

    cache = types.SimpleNamespace(samples=of_split)

    def scores(version, device):
        network = models(strength=1.0, seed=int(10 * version))["swin"]
        found = torch.log_softmax(network.logits[0], dim=0)
        return lambda image: {published_name(version): found}

    def load(seed):
        return models(strength=1.0, seed=seed)

    waiting, saved = pipeline.pending(folder), []
    pipeline.run(cache, {"test": None}, Store(), folder, "cpu", saved=saved.extend,
                 load=load, scores=scores, log=lambda text: None)
    trained = {
        ("", seed, split): op.sweep_models(data[split], load(seed), ENSEMBLES)
        for seed in range(5) for split in data
    }
    published = {
        (version, split): op.sweep_scores(
            data[split], scores(version, "cpu"), (published_name(version),)
        )
        for version in boa_price.PUBLISHED_VERSIONS for split in data
    }
    masks = pipeline.recipes(trained, published)
    return types.SimpleNamespace(
        folder=folder, waiting=waiting, saved=saved, asked=asked, data=data, load=load,
        trained=trained, published=published, masks=masks, models=pipeline.load(folder),
    )


def test_only_the_test_split_is_composed_and_each_file_is_sent(made):
    assert set(made.asked) == {"test"} and len(made.waiting) == 5 + 4
    assert sorted(made.saved) == sorted(made.waiting) and not pipeline.pending(made.folder)
    assert not set(made.waiting) & set(label_edges.pending(made.folder))
    assert len(made.models) == 8


def test_the_masks_must_repeat_the_saved_sweeps(made):
    table = pipeline.check_against_saved(made.models, made.trained, made.published)
    assert len(table) == 8 and (table == 0).all(axis=None)
    first, second = list(made.models)[:2]
    swapped = {**made.models, first: made.models[second]}
    with pytest.raises(AssertionError, match="differ"):
        pipeline.check_against_saved(swapped, made.trained, made.published)


def test_the_recipes_change_the_distance_by_its_parts(made):
    table = pipeline.table_recipes(made.models, made.masks, draws=40)
    value = table["value"].astype(float).unstack("measure")
    parts = value[[f"from {part}" for part in pipeline.PARTS]].sum(axis=1)
    assert np.allclose(parts, value[pipeline.DISTANCE])
    still = table.xs(pipeline.NONE, level="mask")
    assert (still[["diff", "ci95 low", "ci95 high"]] == 0).all(axis=None)
    tested = table[table["p"].notna()]
    assert len(tested) == 16 and set(tested.index.get_level_values("measure")) == {pipeline.DISTANCE}
    assert table["p holm"].notna().sum() == 16
    assert not table["supported"][table["p"].isna()].any()


def test_the_bias_is_read_where_it_removes_as_much_as_the_dilation(made):
    table = pipeline.table_same_clear(made.models, draws=30).astype(float)
    assert np.allclose(table["diff"], table["bias"] - table["dilation"], equal_nan=True)
    path = pipeline.table_path(made.models)
    label = next(iter(made.models))
    bias = path.loc[label, "bias"]
    wider = path.loc[(label, "dilation (m)", 20.0)]
    expected = np.interp(
        wider["clear removed (%)"], bias["clear removed (%)"], bias[pipeline.DISTANCE]
    )
    row = table.loc[(label, 2, pipeline.DISTANCE)]
    assert row["dilation"] == pytest.approx(wider[pipeline.DISTANCE])
    assert np.isnan(row["bias"]) or row["bias"] == pytest.approx(expected, rel=1e-2)


def test_the_changes_by_clear_dates_add_up_to_the_whole(made):
    views = pipeline.table_by_views(made.models, made.masks, draws=20).astype(float)
    table = pipeline.table_recipes(made.models, made.masks, draws=20)
    whole = table["diff"].xs((pipeline.BEST_SHADOW, pipeline.DISTANCE), level=("mask", "measure"))
    added = (views["pixels (%)"] * views["diff"] / 100).groupby(level="model").sum()
    assert np.allclose(added[whole.index], whole.astype(float))


def test_the_views_can_be_read_with_the_other_bias_and_reference(made):
    limited = pipeline.table_by_views(
        made.models, made.masks, draws=20, recipe=pipeline.LIMITED, against=pipeline.REFERENCES[1]
    )
    label = next(iter(made.models))
    model, masks = made.models[label], made.masks[label]
    moved, still = (
        pipeline._at_seeds(model.sums, masks[r])[:, :, 1] for r in (pipeline.LIMITED, pipeline.NONE)
    )
    at, pixels = AT["distance, 2 clear"], AT["pixels, 2 clear"]
    expected = 100 * (moved - still)[..., at].sum() / still[..., pixels].sum()
    assert float(limited.loc[(label, 2), "diff"]) == pytest.approx(expected)


def test_the_regions_add_up_and_say_which_score_goes_with_the_image(made):
    table = pipeline.table_regions(made.models, made.trained, made.published, heaviest=(1,))
    whole = pipeline.table_recipes(made.models, made.masks, draws=5)["diff"].xs(
        (pipeline.BEST_SHADOW, pipeline.DISTANCE), level=("mask", "measure")
    )
    assert np.allclose(table["change"].astype(float), whole[table.index].astype(float))
    share = table.filter(like="(%)")
    assert ((share >= 0) & (share <= 100)).all(axis=None)
    # the score of a region is that of its dates added up
    label = pipeline.LABELS["swin"]
    test = [made.trained["", s, "test"].of("swin") for s in range(5)]
    rois = made.trained["", 0, "test"].rois
    masks = made.masks[label][pipeline.BEST_SHADOW]
    got = pipeline._region_scores(test, rois, masks)["mask"][0]
    expected = []
    for counts, at in zip(test, masks, strict=True):
        summed = counts[np.array(rois) == rois[0]].sum(axis=0, dtype=np.int64)
        boa = op._boa(op.binary_counts(summed, "clear"))
        expected.append(boa[pipeline.ZERO + at] - boa[pipeline.ZERO])
    assert got == pytest.approx(np.mean(expected))


def test_the_examples_are_the_composites_of_the_tables(made):
    picked = pipeline.pick_regions(made.models, made.masks)
    assert len(picked) == 3 and picked.index.is_unique
    label = pipeline.LABELS["ocm"]
    score = op.member_scores(made.load(0), ENSEMBLES)
    arrays = pipeline.collect(picked, made.data["test"], score, made.masks[label])
    model = made.models[label]
    for region in picked.index:
        expected = arrays[f"{region}|reference"]
        for recipe in (pipeline.NONE, pipeline.BEST_SHADOW):
            gap = np.nansum(np.abs(arrays[f"{region}|{recipe}"] - expected).mean(axis=0))
            sums = model.sums[0, model.regions.index(region), made.masks[label][recipe][0], 0]
            assert gap == pytest.approx(pipeline._main_distance(sums), rel=1e-3)
    pipeline.figure_examples(arrays, picked).canvas.draw()
    with pytest.raises(ValueError, match="not found"):
        pipeline.collect(picked.rename(index={picked.index[0]: "other"}), made.data["test"],
                         score, made.masks[label])


def test_the_figures_are_drawn(made):
    table = pipeline.table_recipes(made.models, made.masks, draws=20)
    best = pipeline.table_best(made.models, made.trained, made.published, draws=20)
    assert (best["low"] <= best["high"]).all()
    for figure in (
        pipeline.figure_recipes(table), pipeline.figure_recipes(table, pipeline.EMPTY),
        pipeline.figure_same_clear(pipeline.table_same_clear(made.models, draws=20)),
        pipeline.figure_path(pipeline.table_path(made.models), best),
    ):
        assert isinstance(figure, Figure)
        figure.canvas.draw()
