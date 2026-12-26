import json
import types
from dataclasses import replace

import numpy as np
import pytest
from matplotlib.figure import Figure

from cloudband.eval import operating_point as op
from cloudband.pipelines import double_epochs as pipeline
from cloudband.pipelines import l1c13_eval, operating_point
from cloudband.train.data import build_dataloaders
from cloudband.train.protocol import LrSearchManifest, LrSearchRun, diverging_fields
from cloudband.train.schedule import Network
from cloudband.train.store import RunStore
from tests.unit.test_operating_point import ENSEMBLES, Store, models
from tests.unit.test_phase2_evaluation import samples
from tests.unit.test_schedule import Tiny, base_protocol, fake_read_sample


def test_a_long_run_differs_from_its_short_run_only_in_the_budget():
    for suffix, chosen in pipeline.LOSSES.items():
        long = pipeline.DOUBLED[suffix]
        for short_protocol, long_protocol in zip(chosen.protocols(), long.protocols(), strict=True):
            assert diverging_fields(short_protocol, long_protocol) == {
                "run_id", "frozen_epochs", "unfrozen_epochs", "seeds",
            }
            assert (long_protocol.frozen_epochs, long_protocol.unfrozen_epochs) == (30, 30)
    names = pipeline.run_names()
    short = [n for c in pipeline.LOSSES.values() for n in l1c13_eval.checkpoint_names(0, c).values()]
    assert len(set(names)) == 6 and not set(names) & set(short)


def test_only_the_long_checkpoints_are_downloaded():
    wanted = pipeline.restored_at_start
    for name in pipeline.run_names():
        assert wanted(f"checkpoints/{name}.pth") and wanted(f"results/progress/{name}.state.pt")
    assert wanted("results/lr-search.json")
    assert not wanted("checkpoints/ocm-l1c13-cs12-shared-v2-seed0-regnety_004.pth")
    assert not wanted("results/progress/swin-l1c13-ft-cs12-shared-v2-seed0.state.pt")


def test_the_long_run_trains_once_at_the_rate_of_the_short_search(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = base_protocol()
    dls = build_dataloaders(train_table=range(8), valid_table=range(4), micro_batch_size=4,
                            read_sample=fake_read_sample, augmentation=base.augmentation)
    long = replace(base, run_id="long", frozen_epochs=2, unfrozen_epochs=2, seeds=(0,))
    pair = (Network("A", base, base, Tiny, dls, "a"), Network("A", long, long, Tiny, dls, "a"))
    store = RunStore(tmp_path / "results", tmp_path / "ckpt", tmp_path / "models")
    with pytest.raises(FileNotFoundError, match="no learning-rate search"):
        pipeline.train([pair], store)
    runs = tuple(LrSearchRun(f"r{r}", r, loss) for r, loss in ((1e-4, 2.0), (3e-3, 1.0), (1e-2, 3.0)))
    store.save_search(base, LrSearchManifest("ocm", runs, (1e-4, 3e-3, 1e-2)))
    assert pipeline.train([pair], store, log=lambda t: None) == {"long-seed0-a": "trained"}
    config = json.loads(store.manifest_path("long-seed0-a").read_text())["config"]
    assert config["learning_rate"] == 3e-3 and len(config["valid_loss_history"]) == 4
    assert pipeline.train([pair], store, log=lambda t: None) == {"long-seed0-a": "skipped"}


def test_another_fastai_or_torch_is_refused_before_training(tmp_path):
    store = types.SimpleNamespace(manifest_path=lambda name: tmp_path / f"{name}.json")
    recorded = {"fastai": "2.8.12", "torch": "2.11.0", "timm": "1.0.31"}
    for chosen in pipeline.LOSSES.values():
        for name in l1c13_eval.checkpoint_names(0, chosen).values():
            store.manifest_path(name).write_text(json.dumps({"package_versions": recorded}))
    same = {"fastai": "2.8.12", "torch": "2.11.0+cu126", "timm": "1.0.32"}
    assert pipeline.check_versions(store, same) == {"fastai": "2.8.12", "torch": "2.11.0"}
    for other in ({"fastai": "2.9.9"}, {"torch": "2.16.0"}):
        with pytest.raises(RuntimeError, match="open it again from its GitHub link"):
            pipeline.check_versions(store, same | other)


@pytest.mark.parametrize("free, compressed", [(1e15, False), (1e6, True)])
def test_the_training_patches_are_copied_whole_with_room_for_the_test(
    tmp_path, monkeypatch, free, compressed
):
    monkeypatch.setattr("cloudband.datasets.fast_read.FastReader", lambda bands: fake_read_sample)
    monkeypatch.setattr("cloudband.pipelines.phase2_eval.check_fast_reader", lambda *args: 3)
    built = []

    class Cache:
        def __init__(self, directory):
            self.directory = directory

        def build(self, split, table, **options):
            built.append((split, len(table), options["compress"], options["bands_selected"]))

    monkeypatch.setattr("cloudband.train.cache.LocalCache", Cache)
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=free))
    tables = {"train": range(8), "validation": range(4)}
    cache = pipeline.build_training_cache(tmp_path, tables, log=lambda t: None)
    assert cache.directory == tmp_path / pipeline.LOSSES[""].cache_dir_name
    assert built == [("train", 8, compressed, True), ("validation", 4, compressed, True)]


def test_a_busy_run_is_tried_again_until_its_lock_expires(monkeypatch):
    protocol = replace(base_protocol(), seeds=(0,))
    pairs = [(Network(n, protocol, protocol, Tiny, None, n),) * 2 for n in ("a", "b")]
    winner = types.SimpleNamespace(learning_rate=1e-3)
    store = types.SimpleNamespace(
        load_search=lambda p: types.SimpleNamespace(winner=lambda: winner))
    calls, waits = [], []

    def after(passes):
        def fake(dls, protocol, search, seed, builder, store, checkpoint_suffix, break_locks):
            calls.append(checkpoint_suffix)
            busy = checkpoint_suffix == "a" and calls.count("a") <= passes
            return "busy" if busy else "trained"
        return fake

    monkeypatch.setattr(pipeline, "train_if_missing", after(3))
    outcome = pipeline.train(pairs, store, log=lambda t: None, sleep=waits.append)
    assert set(outcome.values()) == {"trained"} and calls == ["a", "b", "a", "a", "a"]
    assert waits == [pipeline.BUSY_WAIT_SECONDS] * 2
    calls.clear(), waits.clear()
    monkeypatch.setattr(pipeline, "train_if_missing", after(1000))
    outcome = pipeline.train(pairs, store, log=lambda t: None, sleep=waits.append)
    assert sorted(outcome.values()) == ["busy", "trained"]
    assert sum(waits) > 3600


def test_each_long_network_is_paired_with_the_search_of_its_short_one(tmp_path):
    pairs = pipeline.networks("ocm loaders", "swin loaders", pretrained=False)
    assert len(pairs) == 6
    for short, long in pairs:
        assert short.label == long.label and short.suffix == long.suffix
        assert pipeline.SUFFIX not in short.search_protocol.run_id
        assert pipeline.SUFFIX in long.base_protocol.run_id
        assert short.base_protocol.loss == long.base_protocol.loss
    assert {long.dls for _, long in pairs} == {"ocm loaders", "swin loaders"}
    names = {pipeline.SEED: [f"{n.base_protocol.run_id}-seed0" + (f"-{n.suffix}" if n.suffix else "")
                             for _, n in pairs]}
    assert names[0] == pipeline.run_names()


@pytest.fixture
def swept(tmp_path, monkeypatch):
    monkeypatch.setattr(op.contrast, "__defaults__", (20, 0))
    data = {"validation": samples(count=6), "test": samples(count=7)}
    cache = types.SimpleNamespace(samples=lambda split, table: iter(data[split]))
    article = {
        (suffix, seed, split): op.sweep_models(
            data[split], models(1.0 + 3 * bool(suffix), seed), ENSEMBLES)
        for suffix in ("", " ft") for seed in range(5) for split in data
    }
    before = pipeline.pending_sweeps(tmp_path)
    long = operating_point.run(
        cache, dict.fromkeys(data), Store(), tmp_path, "cpu", log=lambda t: None,
        load=lambda seed, chosen: models(3.0, seed=90 + 5 * ("ft" in chosen.name)),
        experiments=pipeline.DOUBLED,
    )
    assert len(before) == 4 and pipeline.pending_sweeps(tmp_path) == []
    return pipeline.by_budget(article, long), article


def test_every_conclusion_is_read_with_both_budgets(swept):
    budgets, article = swept
    bias, loss = pipeline.table_bias(budgets), pipeline.table_loss(budgets)
    architecture = pipeline.table_architecture(budgets)
    assert len(bias) == 3 * 8
    whole = operating_point.table_loss_at_equal_recall(article)
    assert np.allclose(loss.loc[pipeline.ARTICLE], whole)
    assert not np.allclose(loss.loc[pipeline.SHORT, "diff"], loss.loc[pipeline.LONG, "diff"])
    verdict = pipeline.table_verdict(loss, architecture, bias)
    assert list(verdict) == [pipeline.SHORT, pipeline.LONG, pipeline.ARTICLE]
    assert len(verdict) == 6 and verdict.notna().all().all()


def test_the_epoch_kept_is_the_best_of_the_second_phase(tmp_path):
    store = types.SimpleNamespace(
        manifest_path=lambda name: tmp_path / f"{name}.json", is_done=lambda name: False
    )
    for experiments, epochs in ((pipeline.LOSSES, 15), (pipeline.DOUBLED, 30)):
        for chosen in experiments.values():
            for name in l1c13_eval.checkpoint_names(0, chosen).values():
                losses = list(np.linspace(1, 0.5, 2 * epochs))
                losses[3] = 0.1
                config = {"valid_loss_history": losses, "frozen_epochs": epochs,
                          "learning_rate": 1e-3}
                store.manifest_path(name).write_text(json.dumps({"config": config}))
    table = pipeline.table_convergence(store)
    assert len(table) == 12 and table["kept in the last 3"].all()
    assert set(table["epoch kept"]) == {30, 60}
    assert isinstance(pipeline.figure_convergence(store), Figure)
    assert pipeline.pending_runs(store) == pipeline.run_names()
