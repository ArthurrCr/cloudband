import types

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.figure import Figure

from cloudband.baselines import families as sources
from cloudband.datasets.cloudsen12 import Sample
from cloudband.eval import operating_point as op
from cloudband.pipelines import boa_price, composite, joint, trade_off
from cloudband.pipelines import families as pipeline
from cloudband.pipelines.phase2_eval import published_name
from cloudband.train.protocol import L1C_BANDS
from tests.unit.test_composite import dates
from tests.unit.test_label_edges import models
from tests.unit.test_operating_point import ENSEMBLES, Store

DRAWS = 200


# ---- the networks ------------------------------------------------------------------------


class Echo(torch.nn.Module):
    """Gives back the first four bands, so that what it was fed can be read."""

    def forward(self, batch):
        self.seen = batch
        return batch[:, :4]


def test_the_padding_is_taken_off_again():
    image = np.random.default_rng(0).integers(1, 9000, (13, 45, 61)).astype(np.uint16)
    network = Echo()
    scores = sources.scorer("echo", network, sources.reflectance, "cpu")(image)["echo"]
    assert network.seen.shape[-2:] == (64, 64)
    expected = torch.log_softmax(torch.from_numpy(image[:4] / 1e4).float(), dim=0)
    assert torch.allclose(scores, expected, atol=1e-5)


def test_each_network_reads_its_own_bands_and_scale():
    image = np.arange(1, 14)[:, None, None] * np.ones((1, 2, 2)) * 1000
    at = [L1C_BANDS.index(b) for b in ("B08", "B04", "B03", "B02")]
    assert np.allclose(sources.four_bands(image)[:, 0, 0], image[at, 0, 0] / 1e4)
    mean = np.array(sources.CLOUDS2MASK_MEAN)[:, None, None] * sources.CLOUDS2MASK_SCALE
    assert np.allclose(sources.clouds2mask_input(mean), 0, atol=1e-5)


def test_scores_that_are_already_probabilities_are_not_softened_again():
    raw = torch.randn(4, 5, 5)
    expected = torch.log_softmax(raw, dim=0)
    assert torch.allclose(sources.log_probabilities(raw), expected)
    assert torch.allclose(sources.log_probabilities(expected.exp()), expected, atol=1e-5)
    with pytest.raises(ValueError, match="expected"):
        sources.log_probabilities(torch.zeros(3, 5, 5))


@pytest.mark.parametrize("wrapped", [False, True])
def test_the_weights_of_the_team_of_cloudsen12_enter_the_network(wrapped):
    smp = pytest.importorskip("segmentation_models_pytorch")
    torch.manual_seed(0)
    network = smp.Unet("mobilenet_v2", encoder_weights=None, in_channels=13, classes=4)
    state = network.state_dict()
    if wrapped:
        state = {"state_dict": {f"model.{k}": v for k, v in state.items()}}
    got = sources.unet_mobilenet(state).eval()
    batch = torch.randn(1, 13, 32, 32)
    with torch.no_grad():
        assert torch.equal(got(batch), network.eval()(batch))


def test_a_file_that_is_not_the_published_one_is_refused(tmp_path):
    path = tmp_path / sources.CLOUDS2MASK_FILE
    path.write_bytes(b"something else")
    with pytest.raises(ValueError, match="not the published file"):
        sources._clouds2mask_weights(tmp_path)


# ---- the ready masks -----------------------------------------------------------------------


def test_the_codes_of_each_product_become_the_three_classes():
    codes = np.array([[0, 1, 2, 3, 4, 8, 9, 10, 11]])
    clear, cloud, shadow = op.CLEAR, op.CLOUD, op.SHADOW
    expected = {
        sources.SEN2COR: [clear, clear, clear, shadow, clear, cloud, cloud, cloud, clear],
        sources.FMASK: [clear, clear, shadow, clear, cloud] + [clear] * 4,
        sources.KAPPAMASK_L1C: [clear, clear, shadow, cloud, cloud] + [clear] * 4,
    }
    for name, wanted in expected.items():
        assert sources.classes_of(name, codes)[0].tolist() == wanted
    assert sources.classes_of(sources.SENSEI, codes[:, :4])[0].tolist() == [
        clear, cloud, cloud, shadow
    ]
    with pytest.raises(ValueError, match="outside 0 to 3"):
        sources.classes_of(sources.SENSEI, codes)


def high_rows(annotations, order, top=1, left=1, fill=-1):
    rows = np.full((len(order), 512, 512), fill, dtype=np.int8)
    for row, patch in enumerate(order):
        rows[row, top : top + 509, left : left + 509] = annotations[patch]
    return rows


def blocky(seed):
    rng = np.random.default_rng(seed)
    return np.kron(rng.integers(0, 4, (64, 64)), np.ones((8, 8), int))[:509, :509].astype(np.uint8)


def test_every_patch_finds_its_row_whatever_the_order_and_the_border():
    annotations = [blocky(s) for s in range(5)] + [np.zeros((509, 509), np.uint8)]
    changed = annotations[2].copy()
    changed[:40] = 1  # an annotation corrected between the two releases
    order = [3, 0, 5, 4, 2, 1]
    rows = high_rows([*annotations[:2], changed, *annotations[3:]], order)
    pairs, start, shares = sources.align(rows, annotations)
    assert start == (1, 1)
    assert pairs == {patch: order.index(patch) for patch in range(5)}  # not the empty one
    assert (shares == 1).sum() == 4 and shares.min() > 0.9


def test_a_patch_that_is_not_there_finds_no_row():
    annotations = [blocky(s) for s in range(4)]
    pairs, _, _ = sources.align(high_rows(annotations, [1, 2, 3]), annotations)
    assert pairs == {1: 0, 2: 1, 3: 2}


def patch(index, annotation):
    return Sample(f"p{index}", np.zeros((13, 2, 2)), annotation, f"ROI_{index}")


def test_the_masks_without_names_are_counted_on_the_patch_they_belong_to(tmp_path):
    annotations = [blocky(s) for s in range(4)]
    order = [2, 0, 3, 1]
    label = high_rows(annotations, order)
    # the codes of Fmask that say what the annotation says
    fmask = np.full_like(label, 0, dtype=np.int16)
    fmask[np.isin(label, (1, 2))], fmask[label == 3] = 4, 2
    kappa = np.ones_like(label)
    files = {}
    for name, data in {
        sources.HIGH_LABEL: label, sources.FMASK: fmask,
        sources.KAPPAMASK_L1C: kappa, sources.KAPPAMASK_L2A: kappa,
    }.items():
        files[name] = tmp_path / f"{name}.dat"
        data.tofile(files[name])
    samples = [patch(i, a) for i, a in enumerate(annotations)]
    found = pipeline.count_high(samples, tmp_path, download=lambda _: files, log=lambda _: None)
    for index, annotation in enumerate(annotations):
        annotated = np.bincount(op.annotated_classes(annotation).ravel(), minlength=3)
        assert np.array_equal(found.of(sources.FMASK)[index, 0], np.diag(annotated))
        assert np.array_equal(
            found.of(sources.KAPPAMASK_L1C)[index, 0][:, op.CLEAR], annotated
        )
    others = [patch(i, blocky(100 + i)) for i in range(4)]
    said = []
    assert pipeline.count_high(others, tmp_path, download=lambda _: files, log=said.append) is None
    assert "left out" in said[-1]


def test_a_product_with_an_unknown_code_is_left_out_and_the_other_stays():
    annotations = [blocky(s) for s in range(5)]
    masks = {
        f"p{i}": {sources.SEN2COR: np.full((509, 509), 8), sources.SENSEI: a.copy()}
        for i, a in enumerate(annotations)
    }
    samples = [patch(i, a) for i, a in enumerate(annotations)]
    quiet = dict(block=2, log=lambda _: None)

    def read(identifier, products):
        return {p: masks[identifier][p] for p in products}

    found = pipeline.count_extra(samples, read, **quiet)
    assert found.models == (sources.SEN2COR, sources.SENSEI) and found.counts.shape[:3] == (2, 5, 1)
    assert np.trace(found.of(sources.SENSEI)[3, 0]) == 509**2
    masks["p3"][sources.SENSEI][0, 0] = 7
    left = pipeline.count_extra(samples, read, **quiet)
    assert left.models == (sources.SEN2COR,)
    assert np.array_equal(left.counts[0], found.counts[0])


def test_the_items_of_a_patch_are_found_by_name_or_by_their_documented_place():
    wanted = sources.EXTRA_ITEMS[sources.SENSEI]
    assert sources._item_position(["a", "cloudmask_sensei_v2"], wanted) == 1
    assert sources._item_position([str(i) for i in range(12)], wanted) == 11


def test_the_rows_of_the_extra_index_are_those_of_the_patches():
    table = pd.DataFrame({
        "tortilla:id": ["a", "b", "b", "c"], "real_proj_shape": [509, 2000, 509, 509],
        "label_type": ["high"] * 4,
    })
    assert sources.extra_table(table, ["b", "a"]).index.tolist() == [0, 1]
    with pytest.raises(ValueError, match="2 patches asked for and 1 found"):
        sources.extra_table(table, ["a", "d"])


def test_the_reader_takes_the_mask_of_each_product_out_of_the_archive(monkeypatch):
    items = pd.DataFrame({"tortilla:id": [f"item{i}" for i in range(12)]})
    items.read = lambda i: f"/vsisubfile/{i * 10}_10,/vsicurl/https://somewhere/part.taco"
    table = pd.DataFrame({"tortilla:id": ["a", "b"]})
    table.read = lambda i: items
    canvas = np.zeros((512, 512), np.uint8)
    canvas[:509, :509] = 2
    monkeypatch.setattr(sources, "decode_first_band", lambda data: canvas + int(data))
    fetcher = types.SimpleNamespace(fetch=lambda found: [str(s.offset // 10) for s in found])
    read = sources.extra_reader(table, fetcher)
    masks = read("b", [sources.SENSEI, sources.SEN2COR])
    assert {k: (v.shape, int(v[0, 0])) for k, v in masks.items()} == {
        sources.SENSEI: ((509, 509), 13), sources.SEN2COR: ((509, 509), 7),
    }


def test_a_read_that_fails_is_tried_again():
    tries, waited = [], []

    def read(identifier, products):
        tries.append(identifier)
        if len(tries) < 3:
            raise RuntimeError("busy")
        return {"x": np.zeros(1)}

    assert list(sources.read_many(read, ["a"], ["x"], 1, waited.append)) == ["a"]
    assert len(tries) == 3 and waited == list(sources.WAITS[:2])


# ---- the pipeline -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("families")
    data = {"validation": dates(3, seed=1), "test": dates(6)}
    cache = types.SimpleNamespace(samples=lambda split, table: iter(data[split]))
    empty = dict.fromkeys(data)

    def scores(version, device):
        network = models(strength=1.0, seed=int(10 * version))["swin"]
        found = torch.log_softmax(network.logits[0], dim=0)
        return lambda image: {published_name(version): found}

    def load(seed):
        return models(strength=1.0, seed=seed)

    loaded, saved = [], []

    def load_family(name, weights_dir, device):
        loaded.append(name)
        network = models(strength=1.0, seed=100 + len(name))["swin"]
        found = torch.log_softmax(network.logits[0], dim=0)
        return lambda image: {name: found}

    def run_families():
        pipeline.run(cache, empty, folder, folder, "cpu", saved=saved.extend, load=load_family,
                     log=lambda _: None)

    run_families()
    quiet = dict(load=load, scores=scores, log=lambda _: None)
    for run in (joint.run, composite.run, pipeline.run_joint):
        run(cache, empty, Store(), folder, "cpu", **quiet)
    trained = {
        ("", seed, split): op.sweep_models(data[split], load(seed), ENSEMBLES)
        for seed in range(5) for split in data
    }
    published = {
        (version, split): op.sweep_scores(
            data[split], scores(version, "cpu"), (published_name(version),)
        ) for version in boa_price.PUBLISHED_VERSIONS for split in data
    }
    networks = pipeline.network_models(folder)
    everyone = joint.models(joint.load_sweeps(folder), trained, published) | networks
    return types.SimpleNamespace(
        folder=folder, data=data, loaded=loaded, saved=saved, run=run_families,
        published=published, networks=networks, models=everyone, load_family=load_family,
        shadow=composite.load(folder)
        | pipeline.network_composites(folder, composite.ENDING),
        joined=pipeline.load_joint(folder)
        | pipeline.network_composites(folder, pipeline.JOINT_ENDING),
    )


def test_each_network_is_loaded_once_and_what_is_saved_is_not_made_again(made):
    assert made.loaded == list(pipeline.NETWORKS) and len(made.saved) == 4 * 4
    assert not pipeline.pending(made.folder) and not pipeline.pending_joint(made.folder)
    made.run()
    assert made.loaded == list(pipeline.NETWORKS)
    made.saved[0].unlink()
    assert pipeline.pending(made.folder) == [made.saved[0]]
    made.run()
    assert made.loaded[4:] == [pipeline.NETWORKS[0]]


def test_the_files_of_a_network_have_names_of_their_own(made):
    everything = [p.name for p in made.folder.rglob("*.npz")]
    assert len(everything) == len(set(everything))
    assert all("UNet" in p.name or "DTACS" in p.name or "CloudS2Mask" in p.name
               for p in pipeline.paths(made.folder).values())


def test_the_joint_threshold_gives_the_mask_of_the_joint_constant():
    scores = torch.log_softmax(
        torch.from_numpy(np.random.default_rng(3).normal(size=(4, 30, 30))).float(), dim=0
    )
    annotated = torch.from_numpy(np.random.default_rng(4).integers(-1, 3, (30, 30)))
    grid = torch.as_tensor(op.BIASES, dtype=torch.float32)
    counts = joint.sweep_mask(scores, annotated, grid, joint.SUM)
    limits = pipeline.joint_threshold(scores)
    for at in pipeline.JOINT_AT[::7]:
        clear = limits >= grid[at]
        for one in range(op.CLASSES):
            assert counts[at, one, op.CLEAR] == int((clear & (annotated == one)).sum())


def test_the_composites_use_the_masks_that_the_sweeps_counted(made):
    assert len(made.models) == len(made.joined) == 12
    for masks, way in ((made.shadow, joint.SHADOW), (made.joined, joint.SUM)):
        table = pipeline.check_composites(masks, made.models, way)
        assert len(table) == 12 and (table == 0).all(axis=None)
    with pytest.raises(AssertionError, match="differ"):
        pipeline.check_composites(made.joined, made.models, joint.SHADOW)


def test_the_networks_are_checked_before_anything_is_read(made):
    sample = made.data["test"][:3]
    masks = {
        s.identifier: {
            name: made.load_family(name, None, "cpu")(s.image)[name].argmax(dim=0).numpy()
            for name in (sources.UNET_V1, sources.UNET_V2)
        } for s in sample
    }
    agreement = pipeline.agreement_with_published(
        sample, masks, lambda name: made.load_family(name, None, "cpu")
    )
    assert agreement == {sources.UNET_V1: 100.0, sources.UNET_V2: 100.0}
    perfect = {
        name: joint.Model(model.units, model.validation, {
            joint.SHADOW: [np.broadcast_to(np.eye(3, dtype=int) * 9, (30, 81, 3, 3))]
        }) for name, model in made.networks.items()
    }
    table = pipeline.table_inference(perfect, agreement)
    assert list(table.index) == list(pipeline.NETWORKS) and table.iloc[2:, 1].isna().all()
    with pytest.raises(AssertionError, match="not read"):
        pipeline.table_inference(perfect, {**agreement, sources.UNET_V2: 80.0})


def test_the_constant_is_read_on_the_test_at_the_place_chosen_on_the_validation(made):
    table = pipeline.table_constant(made.networks, draws=DRAWS)
    assert len(table) == 8 and (table["p holm"] >= table["p"]).all()
    for (name, score), row in table.iterrows():
        model = made.networks[name]
        counts = model.test[joint.SHADOW]
        levels = [
            np.nanmedian(joint._patch_boa(pipeline.READ[score](counts, at))[0])
            for at in ([joint.ZERO], model.at_best)
        ]
        assert np.allclose([row["without"], row["with"]], levels)
        assert np.isclose(row["diff"], levels[1] - levels[0])


def drawn_counts(rng, shadow_recall, clear_recall, patches=120):
    """Patches of 100 clear and 100 shadow pixels, called right with the two recalls."""
    out = np.zeros((patches, 3, 3), dtype=int)
    for one in out:
        hit, kept = rng.binomial(100, shadow_recall), rng.binomial(100, clear_recall)
        one[op.SHADOW] = [0, 100 - hit, hit]
        one[op.CLEAR] = [kept, 100 - kept, 0]
    return out


def test_a_pair_is_opposite_only_when_both_differences_are_supported():
    rng = np.random.default_rng(0)
    rois = [f"r{i // 2}" for i in range(120)]
    counts = {
        "a": drawn_counts(rng, 0.6, 0.95), "b": drawn_counts(rng, 0.9, 0.7),
        "c": drawn_counts(rng, 0.9, 0.99),
    }
    counts["c"][:30] = 0  # patches that the model does not have
    table = pipeline.table_pairs(counts, rois, draws=DRAWS)
    assert table["opposite"].groupby(level=[0, 1]).first().to_dict() == {
        ("a", "b"): True, ("a", "c"): False, ("b", "c"): False,
    }
    shared = np.nanmedian(joint._patch_boa(pipeline._read(counts["a"][30:], "mask"))[0])
    assert np.isclose(table.loc[("a", "c", "mask"), "first"], shared)
    levels = pipeline.table_levels(counts, rois, draws=DRAWS)
    assert levels.loc["c", "patches"] == 90 and levels.loc["a", "place, shadow"] == 3
    assert levels.loc["b", "place, mask"] == 3
    assert isinstance(pipeline.figure_levels(levels), Figure)


def test_a_model_that_wins_by_its_constant_alone_is_told_from_a_better_one():
    rng = np.random.default_rng(0)
    rois = [f"r{i // 2}" for i in range(120)]
    counts = {
        "a": drawn_counts(rng, 0.7, 0.95), "b": drawn_counts(rng, 0.8, 0.97),
        "c": drawn_counts(rng, 0.5, 0.6),
    }
    moved = {"a": drawn_counts(rng, 0.95, 0.75)}
    table = pipeline.table_passes(counts, moved, rois, draws=DRAWS)
    found = table.xs("shadow", level="score")
    assert found["won by shadow alone"].to_dict() == {("a", "b"): True, ("a", "c"): False}
    assert found["was ahead in shadow"].to_dict() == {("a", "b"): False, ("a", "c"): True}
    places = pipeline.table_places(counts, moved).loc["a"]
    assert [places[f"place in shadow, {w}"] for w in ("without", "with")] == [2, 1]
    assert [places[f"place in mask, {w}"] for w in ("without", "with")] == [2, 2]


def test_networks_with_a_constant_each_are_compared_with_each_other():
    rng = np.random.default_rng(0)
    rois = [f"r{i // 2}" for i in range(120)]
    counts = {
        "a": drawn_counts(rng, 0.6, 0.95), "b": drawn_counts(rng, 0.9, 0.7),
        "other": drawn_counts(rng, 0.9, 0.9),
    }
    moved = {"a": drawn_counts(rng, 0.9, 0.95), "b": drawn_counts(rng, 0.8, 0.7)}
    table = pipeline.table_tuned(counts, moved, rois, draws=DRAWS)
    assert table["apart"].groupby(level="networks").first().to_dict() == {
        "as distributed": True, "each with its constant": False,
    }
    assert len(table) == 2 * 2 and "other" not in table.index.get_level_values("second model")


def test_the_other_tables_read_the_networks_as_cases(made):
    cases = pipeline.network_cases(made.networks)
    table = trade_off.table_by_clear(cases, None, draws=DRAWS)
    assert set(table.index.get_level_values("model")) == set(pipeline.NETWORKS)
    assert len(trade_off.table_spent_by_clear(cases, None)) == 4 * 6


def test_the_published_models_are_read_on_the_same_patches(made):
    first = made.published[boa_price.PUBLISHED_VERSIONS[0], "test"]
    ready = op.Sweep(("Sen2Cor",), first.scenes, first.rois, np.zeros(1),
                     np.ones((1, len(first.scenes), 1, 3, 3), int))
    counts, rois = pipeline.as_distributed(made.published, made.networks, [ready, None])
    assert len(counts) == 4 + 4 + 1 and rois == first.rois
    moved = op.Sweep(ready.models, first.scenes[::-1], first.rois, ready.biases, ready.counts)
    with pytest.raises(AssertionError, match="not those"):
        pipeline.as_distributed(made.published, made.networks, [moved])


def test_the_joint_image_is_read_where_it_loses_the_same_clear_pixels(made):
    table = pipeline.table_same_clear(made.shadow, made.joined, made.models, draws=DRAWS)
    assert set(table.index.get_level_values("against")) == {
        pipeline.SHADOW_CONSTANT, pipeline.DILATION
    }
    name = sources.CLOUDS2MASK
    model, other = made.shadow[name], made.joined[name]
    at = made.models[name].at_best[0] - joint.ZERO
    steps = len(pipeline.JOINT_AT)
    wanted = model.errors[0, :, at, 0].sum()
    path = other.errors[0, :, :steps, 0].sum(axis=0)
    values, pixels = composite.measures(other.sums[0, :, :steps])[composite.DISTANCE]
    expected = np.interp(wanted, path, 100 * values.sum(axis=0) / pixels[:, 0].sum(),
                         left=np.nan, right=np.nan)
    row = table.loc[(name, pipeline.SHADOW_CONSTANT, composite.DISTANCE)]
    assert np.allclose(row["joint"], expected, equal_nan=True)
    assert np.allclose(row["diff"], row["joint"] - row["against"], equal_nan=True)
    assert isinstance(pipeline.figure_image(table), Figure)


def test_the_joint_image_against_no_constant_is_tested_once_per_model(made):
    table = pipeline.table_joint_image(made.joined, made.shadow, made.models, draws=DRAWS)
    assert table["p"].notna().sum() == 12 * 2
    main = table.xs("joint constant", level="mask")
    assert (main["p holm"] >= main["p"]).all()
    assert not table.xs(pipeline.SHADOW_CONSTANT, level="mask")["supported"].any()
    assert (table["ci95 low"] <= table["ci95 high"]).all()


def test_the_tables_are_saved_with_the_name_of_the_experiment(tmp_path):
    pipeline.save_tables(tmp_path, {"pairs": pd.DataFrame({"a": [1]})})
    assert (tmp_path / "phase2-v2-families-pairs.csv").exists()
