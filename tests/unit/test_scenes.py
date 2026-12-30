import types

import numpy as np
import pandas as pd
import pytest
import torch

from cloudband.eval import operating_point as op
from cloudband.pipelines import scenes
from tests.unit.test_significance import few_draws, saved  # noqa: F401


def changes(rows):
    names = ["roi", "shadow change", "mask change", "shadow share", "clear share", "group"]
    return pd.DataFrame(rows, columns=names, index=pd.Index([f"s{i}" for i in range(len(rows))],
                                                            name="scene"))


def test_the_map_is_the_one_that_the_sweep_counts():
    torch.manual_seed(0)
    scores = torch.log_softmax(2 * torch.randn(4, 40, 50), dim=0)
    annotated = torch.randint(-1, 3, (40, 50))
    counts = op.sweep_patch(scores, annotated, torch.as_tensor(op.BIASES, dtype=torch.float32))
    for position in (0, 40, 41, 53, 80):
        found = scenes.class_map(scores, float(op.BIASES[position]))
        assert np.array_equal(scenes.confusion(annotated.numpy(), found), counts[position])


def test_the_most_typical_patch_is_shown_and_small_groups_are_not():
    up = scenes.GROUPS[1, -1]
    rows = [(f"r{i}", 3 + d, -1 + d, 10 + d, 40 + d, up) for i, d in enumerate((-2, -1, 0, 1, 2))]
    rows += [(f"r{9 + i}", 1.0, 1.0, 10, 40, scenes.GROUPS[1, 1]) for i in range(20)]
    rows += [("r40", -1.0, -1.0, 10, 40, scenes.GROUPS[-1, -1])]
    order = scenes.ranked(changes(rows))
    assert set(order["group"]) == {up, scenes.GROUPS[1, 1]}
    picked = scenes.choose(order).set_index("group")
    assert picked.loc[up, "scene"] == "s2"
    assert picked.loc[up, "group share"] == pytest.approx(100 * 5 / 26)
    # equal patches: the first identifier
    assert picked.loc[scenes.GROUPS[1, 1], "scene"] == "s10"


def test_a_patch_gives_way_only_if_unreadable_or_of_a_region_already_shown():
    up, both = scenes.GROUPS[1, -1], scenes.GROUPS[1, 1]
    order = pd.DataFrame({
        "scene": list("abcd"), "roi": ["x", "y", "x", "z"], "group": [up, up, both, both],
    })
    assert list(scenes.choose(order)["scene"]) == ["a", "d"]
    assert list(scenes.choose(order, unreadable=["a"])["scene"]) == ["b", "c"]


def test_the_changes_and_the_expected_counts_come_from_the_sweeps(saved):  # noqa: F811
    table = scenes.patch_changes(saved.shadow, saved.published)
    first = saved.shadow["", scenes.SEED, "test"]
    assert set(table.index) <= set(first.scenes)
    assert ((table["shadow share"] > 0) & (table["clear share"] > 0)).all()
    picked = pd.DataFrame({"scene": list(first.scenes[:2])})
    expected = scenes.table_expected(saved.shadow, saved.published, picked)
    assert len(expected) == 2 * 2 * 2
    row = expected.loc[(first.scenes[1], scenes.OURS, "without")].drop("bias")
    zero = int(np.flatnonzero(op.BIASES == 0)[0])
    assert np.array_equal(row.to_numpy(), first.of("ocm")[1, zero].ravel())


@pytest.fixture
def one_scene():
    torch.manual_seed(1)
    found = torch.log_softmax(2 * torch.randn(4, 30, 30), dim=0)
    annotation = np.random.default_rng(0).integers(0, 4, (30, 30))
    image = np.random.default_rng(0).integers(1, 4000, (13, 30, 30)).astype(np.uint16)
    sample = types.SimpleNamespace(identifier="a", image=image, annotation=annotation)
    annotated = op.annotated_classes(annotation)
    rows = {}
    for model in scenes.FIGURE_MODELS:
        for name, bias in (("without", 0.0), ("with", 1.3)):
            counts = scenes.confusion(annotated, scenes.class_map(found, bias))
            rows["a", model, name] = {"bias": bias, **dict(enumerate(counts.ravel()))}
    expected = pd.DataFrame(rows).T.rename_axis(["scene", "model", "constant"])
    scores = {model: lambda _, m=model: {m: found} for model in scenes.FIGURE_MODELS}
    return sample, expected, scores


def test_the_arrays_are_kept_only_when_they_match_the_saved_counts(one_scene, tmp_path):
    sample, expected, scores = one_scene
    picked = pd.DataFrame({"scene": ["a"]})
    arrays = scenes.collect(picked, expected, lambda _: sample, scores)
    assert arrays["gap"].max() == 0
    assert arrays["picture"].shape == (1, 30, 30, 3)
    back = scenes.load(scenes.save(arrays, tmp_path / "x" / "scenes.npz"))
    assert all(np.array_equal(back[name], arrays[name]) for name in arrays)

    other = expected.copy()
    other.iloc[0, 1] += 30
    with pytest.raises(AssertionError, match="otherwise"):
        scenes.collect(picked, other, lambda _: sample, scores)
    with pytest.raises(ValueError, match="asked for b"):
        scenes.collect(pd.DataFrame({"scene": ["b"]}), expected, lambda _: sample, scores)


def test_what_changed_is_told_apart_by_what_the_mask_did_before():
    clear, cloud, shadow = op.CLEAR, op.CLOUD, op.SHADOW
    annotated = np.array([[clear, cloud, shadow, clear, cloud, clear, -1]])
    before = np.array([[clear, clear, clear, cloud, cloud, clear, clear]])
    after = np.array([[shadow, shadow, shadow, shadow, shadow, clear, shadow]])
    assert scenes.changed(annotated, before, after).tolist() == [[1, 2, 2, 3, 3, 0, 0]]


def test_the_figure_shows_every_scene_with_its_scores(one_scene):
    sample, expected, scores = one_scene
    picked = pd.DataFrame({"scene": ["a"], "group": [scenes.GROUPS[1, -1]], "group share": [56.0]})
    arrays = scenes.collect(picked, expected, lambda _: sample, scores)
    table = scenes.table_scenes(arrays, picked)
    assert len(table) == len(scenes.FIGURE_MODELS)
    counts = expected.loc[("a", scenes.OURS, "with")].drop("bias").to_numpy(float).reshape(3, 3)
    wanted = 50 * (counts[2, 2] / counts[2].sum() + counts[:2, :2].sum() / counts[:2].sum())
    found = table.loc[("a", scenes.FIGURE_MODELS[scenes.OURS]), "shadow score, with"]
    assert found == pytest.approx(wanted)
    for model in scenes.FIGURE_MODELS:
        texts = [t.get_text() for ax in scenes.figure(arrays, picked, model).axes for t in ax.texts]
        assert "a  Shadow up, mask down\n56.0% of patches" in texts
        assert any(f"Shadow {found:.1f}" in t for t in texts)
