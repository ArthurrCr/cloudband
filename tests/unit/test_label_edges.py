import types

import numpy as np
import pytest
import torch
from matplotlib.figure import Figure

from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval import operating_point as op
from cloudband.pipelines import boa_price, final_mask, significance
from cloudband.pipelines import label_edges as pipeline
from cloudband.pipelines.phase2_eval import published_name
from tests.unit.test_operating_point import ENSEMBLES, Store
from tests.unit.test_phase2_evaluation import Fixed

SIDE, BLOCK = 36, 12



def annotation(seed):
    """Blocks of 12 pixels, so that something is left of each 5 pixels from its edges."""
    rng = np.random.default_rng(seed)
    blocks = rng.permutation([0, 0, 0, 0, 1, 1, 2, 3, 3]).reshape(SIDE // BLOCK, -1)
    return np.kron(blocks, np.ones((BLOCK, BLOCK), dtype=np.int64)).astype(np.uint8)


def samples(count, per_roi=2):
    rng = np.random.default_rng(1)
    return [
        Sample(
            identifier=f"p{i:03d}", image=rng.integers(100, 5000, (3, SIDE, SIDE)).astype(np.int16),
            annotation=annotation(i // 3), roi_id=f"0{i // per_roi}",
        )
        for i in range(count)
    ]


def models(strength=2.0, seed=0):
    names = ("regnety", "convnext", "swin")
    return {n: Fixed(annotation(0), strength=strength, seed=seed + i) for i, n in enumerate(names)}


ZERO = int(np.flatnonzero(op.BIASES == 0)[0])


@pytest.mark.parametrize("width", pipeline.WIDTHS)
def test_a_pixel_is_near_an_edge_when_another_class_is_within_the_width(width):
    rng = np.random.default_rng(0)
    # patches of 4 pixels, some of them with no annotation
    annotated = np.kron(rng.integers(-1, 3, (6, 7)), np.ones((4, 4), dtype=np.int64))
    got = pipeline.near_edge(torch.from_numpy(annotated), width).numpy()
    rows, columns = np.indices(annotated.shape)
    expected = np.zeros_like(got)
    for y, x in np.ndindex(annotated.shape):
        near = (rows - y) ** 2 + (columns - x) ** 2 <= width**2
        other = (annotated >= 0) & (annotated != annotated[y, x])
        expected[y, x] = annotated[y, x] >= 0 and (near & other).any()
    assert np.array_equal(got, expected)


def test_pixels_with_no_annotation_and_the_border_make_no_edge():
    annotated = torch.full((9, 9), op.CLEAR)
    annotated[4] = -1
    assert not pipeline.near_edge(annotated, 5).any()


def test_only_the_scored_pixels_change_with_the_width():
    data, members = samples(count=2), models()
    score = op.member_scores(members, ENSEMBLES)
    names = (*members, *ENSEMBLES)
    found = pipeline.split_widths(pipeline.sweep_widths(data, score, names))
    whole = op.sweep_models(data, members, ENSEMBLES)
    assert found[0].models == whole.models
    assert np.array_equal(found[0].counts, whole.counts)
    pixels = [found[w].counts[0, :, 0].sum() for w in pipeline.WIDTHS]
    assert pixels == sorted(pixels, reverse=True) and pixels[0] > pixels[-1]
    # each width counts what the sweep of an annotation with a hole at the edges counts
    annotated = torch.from_numpy(op.annotated_classes(data[1].annotation))
    annotated[pipeline.near_edge(annotated, 2)] = -1
    expected = op.sweep_patch(
        score(data[1].image)["ocm"], annotated, torch.as_tensor(op.BIASES, dtype=torch.float32)
    )
    assert np.array_equal(found[2].of("ocm")[1], expected)


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    folder = tmp_path_factory.mktemp("edges")
    data = {"validation": samples(count=6), "test": samples(count=8)}
    cache = types.SimpleNamespace(samples=lambda split, table: iter(data[split]))
    calls = types.SimpleNamespace(loads=[], saved=[], fetched=[])

    def scores(version, device):
        network = models(strength=1.0, seed=int(10 * version))["swin"]
        found = torch.log_softmax(network.logits[0], dim=0)
        return lambda image: {published_name(version): found}

    def load(seed):
        calls.loads.append(seed)
        return models(strength=1.0, seed=seed)

    def run(scores=scores, load=load):
        pipeline.run(
            cache, dict.fromkeys(data), Store(), folder, "cpu", fetch=calls.fetched.append,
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
        published=published, edges=pipeline.load_sweeps(folder),
    )


def test_every_seed_and_version_is_saved_once_and_apart_from_the_other_sweeps(swept):
    assert len(set(swept.waiting)) == len(swept.waiting) == (5 + 4) * 2
    assert sorted(swept.calls.saved) == sorted(swept.waiting)
    assert swept.calls.loads == list(range(5)) and len(swept.calls.fetched) == 5
    others = set(boa_price.pending(swept.folder)) | {
        pipeline.sweep_path(swept.folder, pipeline.EXPERIMENT, s, split)
        for s in range(5) for split in pipeline.SPLITS
    }
    assert not others & set(swept.waiting)

    def refused(*args):
        pytest.fail("a saved sweep was made again")

    swept.run(scores=refused, load=refused)


def test_a_session_that_stopped_goes_on_from_the_missing_one(swept):
    path = pipeline.paths(swept.folder)["seed", 3, "test"]
    content = path.read_bytes()
    path.unlink()
    with pytest.raises(FileNotFoundError, match="left to make"):
        pipeline.load_sweeps(swept.folder)
    before = len(swept.calls.loads)
    swept.run(scores=lambda *args: pytest.fail("a saved version was made again"))
    assert swept.calls.loads[before:] == [3]
    assert np.array_equal(
        op.Sweep.load(path).counts, np.load(__import__("io").BytesIO(content))["counts"]
    )


def test_width_0_must_repeat_the_saved_sweeps(swept):
    table = pipeline.check_against_saved(swept.edges, swept.trained, swept.published)
    assert len(table) == (5 + 4) * 2
    assert (table["largest gap (share of a patch)"] == 0).all()
    other = dict(swept.published)
    other[1.0, "test"] = other[2.0, "test"]
    wrong = op.Sweep(
        (published_name(1.0),), *(getattr(other[1.0, "test"], n)
                                  for n in ("scenes", "rois", "biases", "counts"))
    )
    with pytest.raises(AssertionError, match="differs"):
        pipeline.check_against_saved(swept.edges, swept.trained, other | {(1.0, "test"): wrong})


@pytest.fixture(scope="module")
def scores_table(swept):
    return pipeline.table_scores(swept.edges, draws=200)


def test_with_no_width_the_change_is_the_one_of_the_final_mask(swept, scores_table):
    zero = [ZERO] * 5
    for name, model in (("ocm", "OCM"), ("swin", "Swin")):
        label = next(m for m in scores_table.index.get_level_values("model") if m.startswith(model))
        test = [swept.trained["", s, "test"].of(name) for s in range(5)]
        validation = [swept.trained["", s, "validation"].of(name) for s in range(5)]
        rois = swept.trained["", 0, "test"].rois
        for score, read in pipeline.READ.items():
            moved, still = read(test, final_mask.chosen(validation)), read(test, zero)
            expected = op.contrast([(1, moved), (-1, still)], rois, draws=2)["diff"]
            row = scores_table.loc[
                (0, pipeline.SAME, label, pipeline.SCORE_NAMES[score], pipeline.WITHOUT)
            ]
            assert row["diff"] == pytest.approx(expected["median BOA"])
            assert row["with"] - row["without"] == pytest.approx(row["diff"])


def test_the_interval_is_the_one_of_contrast():
    rng = np.random.default_rng(3)
    boa = [rng.normal(80, 8, 120) for _ in range(4)]
    units = [f"roi{i // 3}" for i in range(120)]
    weights = pipeline._roi_weights(units, 4000, seed=1)
    got = pipeline._interval(
        pipeline._over_seeds([op.weighted_medians(b, weights) for b in boa], seed=1)
    )
    # patches of 200 pixels with that BOA, once in counts
    recall = np.stack(boa) / 100
    counts = np.stack([100 * recall, 100 * recall, 100 * (1 - recall), 100 * (1 - recall)], axis=-1)
    expected = op.contrast([(1, counts)], units, draws=4000).loc["median BOA"]
    assert got["diff"] == pytest.approx(expected["diff"])
    for end in ("ci95 low", "ci95 high"):
        assert got[end] == pytest.approx(expected[end], abs=0.25)


def test_the_two_changes_are_read_on_the_same_patches(scores_table):
    cut = scores_table.drop(index=0, level="width")
    wide = cut["diff"].unstack("pixels")
    assert np.allclose(
        wide[pipeline.EXPLAINED], wide[pipeline.SAME_PATCHES] - wide[pipeline.WITHOUT]
    )
    patches = cut["patches"].unstack("pixels")
    assert (patches.nunique(axis=1) == 1).all()


def test_the_p_values_are_adjusted_within_a_width_and_a_bias(scores_table):
    tested = scores_table[scores_table["p"].notna()]
    assert set(tested.index.get_level_values("pixels")) == {pipeline.WITHOUT}
    sizes = tested.groupby(level=["width", "bias"]).size()
    assert len(sizes) == 1 + 2 * (len(pipeline.WIDTHS) - 1) and (sizes == 16).all()
    family = tested.xs((2, pipeline.SAME), level=("width", "bias"))
    assert np.allclose(family["p holm"], pipeline.holm(family["p"]))
    sure = tested[tested["supported"].eq(True)]
    assert (sure["p holm"] < significance.LEVEL).all()


def test_the_verdict_counts_the_models(scores_table):
    verdict = pipeline.table_verdict(scores_table)
    assert (verdict <= 8).all(axis=None)
    for kind in ("up", "down"):
        name = {"up": "shadow", "down": "mask"}[kind]
        assert (verdict[f"supported {kind}"] <= verdict[f"{name} {kind}"]).all()
    assert (verdict["supported contradiction"] <= verdict["contradiction"]).all()


def test_where_the_bias_acts_counts_the_pixels_near_the_edges(swept):
    table = pipeline.table_where(swept.edges, draws=20)
    label = pipeline.library_label(4.0)
    name = published_name(4.0)
    whole = swept.published[4.0, "test"].of(name)
    inside = swept.edges[2][1][4.0, "test"].of(name)
    at = final_mask.chosen([swept.published[4.0, "validation"].of(name)])[0]
    lost = [
        (c[:, ZERO, op.CLEAR, op.CLEAR] - c[:, at, op.CLEAR, op.CLEAR]).sum()
        for c in (whole, inside)
    ]
    got = table.loc[(2, label, "clear lost"), "near an edge (%)"]
    assert got == pytest.approx(100 * (lost[0] - lost[1]) / lost[0])
    near = table["near an edge (%)"].unstack("width")
    assert (near[1] <= near[2]).all() and (near[2] <= near[5]).all()
    assert near[5].max() < 100


@pytest.mark.parametrize("score", list(pipeline.READ))
def test_the_figure_has_every_model_twice(scores_table, score):
    figure = pipeline.figure_change(scores_table, score)
    assert isinstance(figure, Figure)
    ax = figure.axes[0]
    assert len(ax.get_yticklabels()) == 8 and len(ax.containers) == 2
