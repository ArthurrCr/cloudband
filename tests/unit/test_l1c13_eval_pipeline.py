import types

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.figure import Figure

from cloudband.pipelines import l1c13_eval, phase2_eval
from tests.unit.test_phase2_eval_pipeline import (
    Store,
    setting,  # noqa: F401
)
from tests.unit.test_phase2_eval_pipeline import run as run_phase2
from tests.unit.test_phase2_evaluation import Fixed, annotation


def thirteen_band_models():
    """Other fakes than the R-G-NIR ones, so the two experiments differ."""
    truth = annotation(0)
    return {
        "regnety": Fixed(truth, strength=2.0, seed=4),
        "convnext": Fixed(truth, strength=2.5, seed=5),
        "swin": Fixed(truth, strength=1.5, seed=6),
    }


@pytest.fixture
def scored(setting):  # noqa: F811
    run_phase2(setting)
    loads = []

    def load(seed):
        loads.append(seed)
        return thirteen_band_models()

    counts = l1c13_eval.score_trained(
        setting.cache, None, Store(), setting.results, "cpu", load=load, log=lambda m: None
    )
    rgn = l1c13_eval.load_rgn_counts(setting.results, sorted(counts))
    published = l1c13_eval.load_published(setting.results)
    combined = l1c13_eval.combine(counts, rgn, published)
    return types.SimpleNamespace(
        setting=setting, counts=counts, loads=loads, combined=combined,
        report=l1c13_eval.build_report(combined),
    )


def test_the_13_band_seeds_are_scored_once_under_their_own_names(scored):
    assert scored.loads == [0, 1, 2, 3, 4]
    for seed in range(5):
        path = l1c13_eval.seed_counts_path(scored.setting.results, seed)
        assert path.name == f"phase2-v2-crop2-counts-test-l1c13-seed{seed}.csv"
        assert path.exists()
        assert path != phase2_eval.counts_path(scored.setting.results, "test", f"seed{seed}")

    again = l1c13_eval.score_trained(
        scored.setting.cache, None, Store(), scored.setting.results, "cpu",
        load=lambda seed: pytest.fail("a saved seed was scored again"), log=lambda m: None,
    )
    assert sorted(again) == [0, 1, 2, 3, 4]


def test_each_seed_holds_both_experiments_and_every_published_version(scored):
    expected = {*l1c13_eval.TRAINED, *l1c13_eval.RGN, *phase2_eval.PUBLISHED}
    for frame in scored.combined.values():
        assert set(frame["model"]) == expected


def test_the_checkpoints_are_those_of_the_13_band_run_ids():
    names = l1c13_eval.checkpoint_names(2)
    assert names["swin"] == "swin-l1c13-cs12-shared-v2-seed2"
    assert names["regnety"].startswith("ocm-l1c13-cs12-shared-v2-seed2-regnety")
    assert names["convnext"].startswith("ocm-l1c13-cs12-shared-v2-seed2-convnext")


def test_the_report_compares_the_13_band_models_and_the_bands(scored):
    report = scored.report
    for title in (*phase2_eval.VERSUS_SWIN, *l1c13_eval.BANDS_VS_RGN):
        assert set(report[title].index) == {"clear", "cloud", "shadow"}
    bands = report["OCM 13 bands vs OCM R-G-NIR, per ROI"]
    assert bands["mean diff"].to_numpy() == pytest.approx(
        (bands["boa ocm"] - bands["boa ocm rgn"]).to_numpy()
    )

    table = l1c13_eval.table_bands(report)
    assert set(table.index.get_level_values(0)) == {
        "OCM 13 bands vs OCM R-G-NIR", "Swin 13 bands vs Swin R-G-NIR",
    }
    in_points = table.loc["OCM 13 bands vs OCM R-G-NIR", "mean diff"].to_numpy()
    assert in_points == pytest.approx(bands["mean diff"].to_numpy() * 100)

    published = l1c13_eval.table_vs_published(report)
    assert "OCM 13 bands − OmniCloudMask 4.0 (library)" in published.index.get_level_values(0)


def test_every_model_is_named_in_the_all_models_table(scored):
    table = l1c13_eval.table_all_models(scored.report)
    names = list(dict.fromkeys(table.index.get_level_values(0)))
    assert names[:4] == [f"OmniCloudMask {v:.1f} (library)" for v in phase2_eval.PUBLISHED_VERSIONS]
    assert "OCM R-G-NIR (ensemble)" in names and "OCM 13 bands (ensemble)" in names


def test_the_figures_are_built(scored):
    assert isinstance(l1c13_eval.figure_all_models(scored.report), Figure)
    for name in ("clear", "cloud", "shadow"):
        assert isinstance(l1c13_eval.figure_by_share(scored.combined, name), Figure)
    share = l1c13_eval.table_by_share(scored.combined)
    assert list(share.columns) == ["patches", *[l1c13_eval.LABELS[m] for m in l1c13_eval.SHARE_MODELS]]


def test_the_share_figures_show_every_published_version(scored):
    published = [f"OmniCloudMask {v:.1f} (library)" for v in phase2_eval.PUBLISHED_VERSIONS]
    assert l1c13_eval.SHARE_MODELS[: len(published)] == phase2_eval.PUBLISHED
    assert all(model in l1c13_eval.COLORS for model in l1c13_eval.SHARE_MODELS)
    grays = [l1c13_eval.COLORS[m] for m in phase2_eval.PUBLISHED]
    assert len(set(grays)) == len(grays)
    for name in ("clear", "cloud", "shadow"):
        figure = l1c13_eval.figure_by_share(scored.combined, name)
        legend = [t.get_text() for t in figure.axes[0].get_legend().get_texts()]
        assert legend[: len(published)] == published


def test_the_tail_table_and_figures_cover_the_share_models(scored):
    table = l1c13_eval.table_tails(scored.combined)
    experiments = list(dict.fromkeys(table.index.get_level_values("experiment")))
    assert experiments == ["clear", "cloud", "shadow"]
    names = list(dict.fromkeys(table.index.get_level_values("model")))
    assert names == [l1c13_eval.LABELS[m] for m in l1c13_eval.share_models(scored.combined)]
    assert table["n"].dtype.kind == "i"
    for name in ("clear", "cloud", "shadow"):
        figure = l1c13_eval.figure_tails(scored.combined, name)
        whole, tail = figure.axes
        assert whole.get_ylim() == (0, 100) and tail.get_ylim() == (0, 20)
        legend = [t.get_text() for t in tail.get_legend().get_texts()]
        assert legend[:4] == [f"OmniCloudMask {v:.1f} (library)" for v in phase2_eval.PUBLISHED_VERSIONS]


def test_the_class_metric_tables_and_figure_cover_the_share_models(scored):
    expected = [l1c13_eval.LABELS[m] for m in l1c13_eval.share_models(scored.combined)]

    def without_class(frame):
        """The first patch loses every pixel of each class, for every model alike."""
        frame = frame.copy()
        rows = frame["scene"] == frame["scene"].iloc[0]
        frame.loc[rows, "tn"] += frame.loc[rows, "fn"]
        frame.loc[rows, "fp"] += frame.loc[rows, "tp"]
        frame.loc[rows, ["tp", "fn"]] = 0
        return frame

    absent = {seed: without_class(frame) for seed, frame in scored.combined.items()}
    for table in (l1c13_eval.table_class_metrics(scored.combined),
                  l1c13_eval.table_false_alarms(absent)):
        assert list(dict.fromkeys(table.index.get_level_values("experiment"))) == [
            "clear", "cloud", "shadow"]
        assert list(dict.fromkeys(table.index.get_level_values("model"))) == expected
        assert table["n"].dtype.kind == "i"
    figure = l1c13_eval.figure_precision_recall(scored.combined)
    assert [ax.get_title() for ax in figure.axes] == ["clear", "cloud", "shadow"]


def test_the_gallery_picks_the_worst_patches_and_draws_each_model(scored, monkeypatch):
    scores = l1c13_eval.patch_scores(scored.combined, ["ocm", "swin"], "shadow")
    worst = l1c13_eval.worst_patches(scored.combined, "swin", "shadow", count=3)
    assert worst == list(scores["swin"].sort_values(kind="stable").index[:3])
    hardest = l1c13_eval.hardest_patches(scored.combined, "shadow", ["ocm", "swin"], count=2)
    assert hardest == list(scores.mean(axis=1).sort_values(kind="stable").index[:2])

    monkeypatch.setattr(l1c13_eval, "TRUE_COLOR_BANDS", (2, 1, 0))
    predictors = {"ocm": lambda image: np.zeros(image.shape[-2:], np.int64),
                  "swin": lambda image: np.full(image.shape[-2:], 3, np.int64)}
    figure = l1c13_eval.figure_gallery(
        scored.setting.cache, None, scored.combined, predictors, "shadow", worst, "worst",
    )
    assert len(figure.axes) == 3 * 4
    texts = [t.get_text() for ax in figure.axes for t in ax.texts]
    assert "BOA 50.0%" in texts   # predicting no shadow at all, or shadow everywhere
    with pytest.raises(KeyError, match="not in the test cache"):
        l1c13_eval.gallery_samples(scored.setting.cache, None, ["no-such-patch"])


def test_the_gallery_downloads_only_the_first_seed_of_each_model(tmp_path):
    from cloudband.train.regnetz_recipe import RegNetZRecipe
    from cloudband.train.store import RunStore

    store = RunStore(tmp_path / "results", tmp_path / "checkpoints", tmp_path / "models")
    recipe = RegNetZRecipe()
    paths = l1c13_eval.gallery_checkpoints(store, recipe)
    names = [*l1c13_eval.checkpoint_names(0).values(), recipe.checkpoint_name(42)]
    assert paths == [store.checkpoint_path(name) for name in names]


def test_the_report_is_saved_apart_from_the_phase2_one(scored, tmp_path):
    paths = l1c13_eval.save_report(scored.report, tmp_path)
    assert paths and all(p.name.startswith("phase2-v2-report-test-l1c13-") for p in paths)


def test_missing_phase2_counts_name_the_notebook_that_makes_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="score_ocm_cloudsen12"):
        l1c13_eval.load_rgn_counts(tmp_path, [0])
    with pytest.raises(FileNotFoundError, match="published version"):
        l1c13_eval.load_published(tmp_path)


def test_seeds_must_match_between_the_experiments(scored):
    rgn = {seed: frame for seed, frame in scored.counts.items() if seed != 4}
    with pytest.raises(ValueError, match=r"\[4\]"):
        l1c13_eval.combine(scored.counts, rgn, pd.DataFrame())


def regnetz_store(done):
    class DoneStore(Store):
        def is_done(self, name):
            return name in done

        def checkpoint_path(self, name):
            return name

    return DoneStore()


def test_regnetz_reads_the_image_as_in_training_and_is_cut_back_to_the_window():
    import numpy as np

    from cloudband.train.regnetz_recipe import RegNetZRecipe, predict_classes

    seen = []

    class Probe(torch.nn.Module):
        def forward(self, x):
            seen.append(x)
            out = torch.zeros(1, 4, *x.shape[-2:])
            out[:, 2] = 1.0
            return out

    recipe = RegNetZRecipe(canvas=64)
    image = np.full((13, 61, 61), 5000, np.uint16)
    classes = predict_classes(Probe(), image, recipe)
    assert classes.shape == (61, 61) and (classes == 2).all()
    assert seen[0].shape == (1, 13, 64, 64)
    assert torch.allclose(seen[0][0, :, :61, :61], torch.tensor(0.5))
    assert not seen[0][0, :, 61:, :].any() and not seen[0][0, :, :, 61:].any()


def test_regnetz_joins_the_report_once_all_its_seeds_are_scored(scored, monkeypatch):
    from cloudband.train.regnetz_recipe import RegNetZRecipe

    recipe = RegNetZRecipe(seeds=(42, 43, 44, 45, 46))
    names = {recipe.checkpoint_name(s) for s in recipe.seeds}
    truth = annotation(0)
    loads = []

    def load(seed):
        loads.append(seed)
        return Fixed(truth, strength=3.0, seed=seed)

    import cloudband.train.regnetz_recipe as rr

    monkeypatch.setattr(
        rr, "predict_classes",
        lambda model, image, recipe, device: (
            model(torch.zeros(1, 3, *image.shape[-2:])).argmax(1).squeeze(0).numpy()
        ),
    )
    regnetz = l1c13_eval.score_regnetz(
        scored.setting.cache, None, regnetz_store(names), scored.setting.results, "cpu",
        recipe=recipe, load=load, log=lambda m: None,
    )
    assert loads == list(recipe.seeds) and sorted(regnetz) == list(recipe.seeds)
    assert l1c13_eval.regnetz_counts_path(scored.setting.results, 42).name == (
        "phase2-v2-crop2-counts-test-l1c13-regnetz-seed42.csv"
    )

    combined = l1c13_eval.combine(
        scored.counts, l1c13_eval.load_rgn_counts(scored.setting.results, sorted(scored.counts)),
        l1c13_eval.load_published(scored.setting.results), regnetz,
    )
    assert all("regnetz" in set(frame["model"]) for frame in combined.values())
    report = l1c13_eval.build_report(combined)
    table = l1c13_eval.table_regnetz(report)
    assert set(table.index.get_level_values(0)) == {
        "RegNetZ vs OCM 13 bands", "RegNetZ vs Swin 13 bands",
    }
    assert "U-Net + RegNetZ-D8 13 bands (FT)" in l1c13_eval.table_all_models(report).index
    assert l1c13_eval.share_models(combined)[-1] == "regnetz"
    assert isinstance(l1c13_eval.figure_by_share(combined, "shadow"), Figure)
    assert isinstance(l1c13_eval.figure_all_models(report), Figure)


def test_regnetz_stays_out_until_every_seed_is_trained(scored):
    from cloudband.train.regnetz_recipe import RegNetZRecipe

    recipe = RegNetZRecipe()
    some = {recipe.checkpoint_name(42), recipe.checkpoint_name(43)}
    regnetz = l1c13_eval.score_regnetz(
        scored.setting.cache, None, regnetz_store(some), scored.setting.results, "cpu",
        recipe=recipe, load=lambda seed: Fixed(annotation(0)), log=lambda m: None,
    )
    assert regnetz == {}
    assert l1c13_eval.share_models(scored.combined) == l1c13_eval.SHARE_MODELS
    with pytest.raises(ValueError, match="RegNetZ"):
        l1c13_eval.table_regnetz(scored.report)


def test_the_evaluation_starts_from_results_without_the_epoch_states():
    assert l1c13_eval.restored_at_start("results/phase2-v2-crop2-counts-test-seed0.csv")
    assert l1c13_eval.restored_at_start("results/unet-regnetz-d8-l1c13-ft-v1-seed42.json")
    assert not l1c13_eval.restored_at_start("results/progress/run.state.pt")
    assert not l1c13_eval.restored_at_start("checkpoints/ocm-rgn-seed0.pth")


def test_only_the_checkpoints_of_finished_seeds_not_yet_scored_are_fetched(tmp_path):
    from cloudband.train.regnetz_recipe import RegNetZRecipe
    from cloudband.train.store import RunStore

    store = RunStore(tmp_path / "results", tmp_path / "checkpoints", tmp_path / "models")
    recipe = RegNetZRecipe(seeds=(42, 43))
    for seed in (0, 1, 2):
        for name in l1c13_eval.checkpoint_names(seed).values():
            store.manifest_path(name).write_text("{}")
    store.manifest_path(l1c13_eval.checkpoint_names(3)["swin"]).write_text("{}")
    for seed in recipe.seeds:
        store.manifest_path(recipe.checkpoint_name(seed)).write_text("{}")
    l1c13_eval.seed_counts_path(store.results_dir, 0).write_text("")
    l1c13_eval.regnetz_counts_path(store.results_dir, 42).write_text("")

    fetched = l1c13_eval.checkpoints_to_fetch(store, store.results_dir, recipe)

    expected = [
        *l1c13_eval.checkpoint_names(1).values(), *l1c13_eval.checkpoint_names(2).values(),
        recipe.checkpoint_name(43),
    ]
    assert fetched == [store.checkpoint_path(name) for name in expected]


def test_saved_counts_are_read_back_without_their_checkpoints(scored):
    again = l1c13_eval.score_trained(
        scored.setting.cache, None, Store(done=False), scored.setting.results, "cpu",
        load=lambda seed: pytest.fail("a saved seed was scored again"), log=lambda m: None,
    )
    assert sorted(again) == [0, 1, 2, 3, 4]


def test_saved_regnetz_counts_are_read_back_without_their_checkpoints(scored, monkeypatch):
    from cloudband.train.regnetz_recipe import RegNetZRecipe

    recipe = RegNetZRecipe(seeds=(42, 43))
    import cloudband.train.regnetz_recipe as rr

    monkeypatch.setattr(
        rr, "predict_classes",
        lambda model, image, recipe, device: (
            model(torch.zeros(1, 3, *image.shape[-2:])).argmax(1).squeeze(0).numpy()
        ),
    )
    names = {recipe.checkpoint_name(s) for s in recipe.seeds}
    first = l1c13_eval.score_regnetz(
        scored.setting.cache, None, regnetz_store(names), scored.setting.results, "cpu",
        recipe=recipe, load=lambda seed: Fixed(annotation(0), strength=3.0, seed=seed),
        log=lambda m: None,
    )
    again = l1c13_eval.score_regnetz(
        scored.setting.cache, None, regnetz_store(set()), scored.setting.results, "cpu",
        recipe=recipe, load=lambda seed: pytest.fail("a saved seed was scored again"),
        log=lambda m: None,
    )
    assert sorted(again) == sorted(first) == [42, 43]
