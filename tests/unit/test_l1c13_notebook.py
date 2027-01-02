import ast
import json
from pathlib import Path

import pytest

from cloudband.baselines.ocm import PINNED_VERSION

NOTEBOOK = (
    Path(__file__).resolve().parents[2] / "notebooks/05_l1c13_training/train_l1c13_molab.py"
)


def source():
    return NOTEBOOK.read_text()


def test_the_notebook_is_a_marimo_app_without_colab_code():
    text = source()
    tree = ast.parse(text)
    assert any(
        isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "app"
        for node in tree.body
    )
    assert "google.colab" not in text
    assert "mo.md(" not in text


def test_it_trains_the_13_band_experiment_everywhere():
    text = source()
    assert 'options=["rgb", "l1c13-ft", "l1c13"], value="rgb"' in text
    assert "EXPERIMENT_NAME = experiment_choice.value" in text
    assert "EXPERIMENT = experiment(EXPERIMENT_NAME)" in text
    # the weights of every DINOv3 network are checked before anything is trained
    assert "for _protocol in EXPERIMENT.extra_protocols():" in text
    assert text.index("resolve/main/config.json") < text.index("probe_micro_batch_size(")
    assert "FastReader(bands=EXPERIMENT.reader_bands)" in text
    assert "WORK_DIR / EXPERIMENT.cache_dir_name" in text
    assert "store.load_setting(EXPERIMENT.micro_batch_setting)" in text
    assert "ocm_shared_protocol" not in text and '"micro_batch"' not in text


def test_training_starts_by_itself_and_pushes_to_the_drive():
    text = source()
    assert "train_button" not in text and "parallel_button" not in text
    assert "workers as parallel" not in text
    assert "mo.stop(not maintenance_button.value" in text
    assert 'DRIVE_FOLDER = ("cloudband_treino",)' in text
    training = text.index("run_everything(\n")
    assert text.index("drive_mirror.push_all()", training) > training


def test_the_test_split_is_only_audited_never_cached():
    text = source()
    assert '("train", train_table), ("validation", valid_table)' in text
    assert 'cache.build("test"' not in text



EVALUATION = NOTEBOOK.with_name("evaluate_l1c13_colab.ipynb")


def evaluation_code():
    cells = json.loads(EVALUATION.read_text())["cells"]
    return [
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
    ]


def test_the_evaluation_is_a_colab_notebook():
    metadata = json.loads(EVALUATION.read_text())["metadata"]
    assert metadata["accelerator"] == "GPU"
    code = "\n".join(evaluation_code())
    assert "open_shared_folder()" in code and "shared.push()" in code


def test_the_evaluation_notebook_only_calls_the_pipeline_in_order():
    cells = evaluation_code()
    for index, source in enumerate(cells):
        lines = [
            line[: len(line) - len(line.lstrip())] + "pass" if line.lstrip().startswith("!") else line
            for line in source.splitlines()
        ]
        tree = ast.parse("\n".join(lines))
        defined = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        assert not defined, f"cell {index} defines {defined}; move it to src/cloudband"
    steps = [
        "l1c13_eval.load_test_table(", "l1c13_eval.build_test_cache(", "l1c13_eval.score_trained(",
        "l1c13_eval.load_rgn_counts(", "l1c13_eval.load_published(", "l1c13_eval.combine(",
        "l1c13_eval.save_report(", "figure_all_models(report)",
        'figure_by_share(combined, "clear")', 'figure_by_share(combined, "cloud")',
        'figure_by_share(combined, "shadow")', "table_ocm_vs_swin(", "table_bands(",
        "table_vs_published(", "table_tails(combined)", 'figure_tails(combined, "clear")',
        'figure_tails(combined, "cloud")', 'figure_tails(combined, "shadow")',
        "table_class_metrics(combined)", "figure_precision_recall(combined)",
        "table_false_alarms(combined)", "gallery_predictors(store, DEVICE, combined)",
        'worst_patches(combined, focus, "shadow")',
        'worst_patches(combined, focus, "cloud")',
        'worst_patches(combined, focus, "clear")',
        'hardest_patches(combined, "shadow")', "shared.push()",
    ]
    positions = [next(i for i, s in enumerate(cells) if step in s) for step in steps]
    assert positions == sorted(positions)
    figures = [s for s in cells if "figure_" in s and "show(" in s]
    assert len(figures) == 12 and all(s.count("show(") == 1 for s in figures)


MOLAB_EVALUATION = NOTEBOOK.with_name("evaluate_l1c13_molab.py")


def test_the_molab_evaluation_only_calls_the_pipeline_and_sends_its_results():
    text = MOLAB_EVALUATION.read_text()
    tree = ast.parse(text)
    assert any(
        isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "app"
        for node in tree.body
    )
    assert "google.colab" not in text and "mo.md(" not in text
    for call in (
        "l1c13_eval.build_test_cache(", "l1c13_eval.score_trained(", "l1c13_eval.load_rgn_counts(",
        "l1c13_eval.load_published(", "l1c13_eval.combine(", "l1c13_eval.save_report(",
    ):
        assert call in text
    for experiment in ("clear", "cloud", "shadow"):
        assert f'figure_by_share(combined, "{experiment}")' in text
    assert text.index("drive_mirror.push_all()") > text.index('figure_by_share(combined, "shadow")')


def test_the_molab_evaluation_downloads_only_what_it_reads():
    text = MOLAB_EVALUATION.read_text()
    assert "wanted=l1c13_eval.restored_at_start" in text
    assert text.index("l1c13_eval.checkpoints_to_fetch(") < text.index("l1c13_eval.score_trained(")
    assert "drive_mirror.pull(" in text


def test_the_evaluations_give_torch_a_device_it_accepts():
    """Session.device describes the GPU ("cuda:<name>"); torch.load refuses it as a device."""
    for text in (MOLAB_EVALUATION.read_text(), "\n".join(evaluation_code())):
        assert "session.device" not in text
        assert 'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"' in text


def test_both_evaluation_notebooks_show_the_tail_before_sending():
    molab = MOLAB_EVALUATION.read_text()
    colab = EVALUATION.read_text()
    for text, send in ((molab, "drive_mirror.push_all()"), (colab, "shared.push()")):
        assert "l1c13_eval.table_tails(combined)" in text
        for name in ("clear", "cloud", "shadow"):
            assert f'figure_tails(combined, \\"{name}\\")' in text or f'figure_tails(combined, "{name}")' in text
            assert f"tail-{name}" in text
        assert text.index("figure_tails(") < text.index(send)




def test_the_molab_gallery_downloads_only_its_checkpoints_before_predicting():
    text = MOLAB_EVALUATION.read_text()
    assert text.index("l1c13_eval.gallery_checkpoints(store, combined)") < text.index(
        "l1c13_eval.gallery_predictors(store, DEVICE, combined)")
    for name in ("gallery-worst-shadow", "gallery-worst-cloud",
                 "gallery-worst-clear", "gallery-hardest-shadow", "precision-recall"):
        assert f'figure_name("{name}")' in text
    assert text.index("gallery-hardest-shadow") < text.index("drive_mirror.push_all()")



def test_the_molab_send_cell_runs_after_the_last_figures():
    """marimo orders cells by their inputs, so the send cell takes the figures as inputs."""
    import ast

    tree = ast.parse(MOLAB_EVALUATION.read_text())
    send = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and "drive_mirror.push_all()" in ast.unparse(node)
    )
    inputs = {arg.arg for arg in send.args.args}
    assert {"gallery_worst_shadow", "gallery_worst_cloud", "gallery_worst_clear",
            "gallery_hardest_shadow", "precision_recall_figure"} <= inputs

OPERATING_POINT = NOTEBOOK.with_name("operating_point_l1c13_molab.py")
KAPPASET = NOTEBOOK.with_name("kappaset_l1c13_molab.py")
BOA_PRICE = NOTEBOOK.with_name("boa_price_molab.py")
DOUBLE_EPOCHS = NOTEBOOK.with_name("double_epochs_molab.py")
SCENES = NOTEBOOK.with_name("scenes_molab.py")
LABEL_EDGES = NOTEBOOK.with_name("label_edges_molab.py")
DILATION = NOTEBOOK.with_name("dilation_molab.py")
COMPOSITE = NOTEBOOK.with_name("composite_molab.py")
JOINT = NOTEBOOK.with_name("joint_molab.py")
FAMILIES = NOTEBOOK.with_name("families_molab.py")


@pytest.mark.parametrize(
    "notebook",
    [OPERATING_POINT, KAPPASET, BOA_PRICE, DOUBLE_EPOCHS, SCENES, LABEL_EDGES, DILATION,
     COMPOSITE, JOINT, FAMILIES],
    ids=lambda path: path.stem,
)
def test_an_inference_notebook_defines_every_name_once_and_every_name_it_reads(notebook):
    """marimo refuses a name defined by two cells, and a cell reads others' by argument."""
    tree = ast.parse(notebook.read_text())
    cells = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    defined = []
    for cell in cells:
        last = cell.body[-1]
        if isinstance(last, ast.Return) and last.value is not None:
            defined += [name.id for name in last.value.elts]
    assert len(defined) == len(set(defined))
    for cell in cells:
        assert {a.arg for a in cell.args.args} <= set(defined)


def test_the_operating_point_notebook_sends_each_seed_and_checks_the_sweep():
    text = OPERATING_POINT.read_text()
    steps = [
        "operating_point.load_tables()", "operating_point.build_cache(", "operating_point.run(",
        "saved=lambda paths: drive_mirror.push(", "operating_point.check_against_counts(",
        "operating_point.table_matched_recall(sweeps)", "operating_point.table_best_bias(sweeps)",
        "operating_point.figure_curves(sweeps)", "drive_mirror.push_all()",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert "google.colab" not in text and "session.device" not in text


def test_the_kappaset_notebook_checks_the_files_before_the_long_run():
    text = KAPPASET.read_text()
    steps = [
        "kappaset.cloudsen12_sweeps(RESULTS_DIR)", "kappaset.listing(", "kappaset.table_listing(",
        "kappaset_files.check_tiles(fetch, tiles)", "assert len(checked_tiles)",
        "kappaset.score(", "saved=lambda paths: drive_mirror.push(", "kappaset.load(tiles",
        "kappaset.table_bias_transfer(", "kappaset.figure_bias(",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert "google.colab" not in text and "session.device" not in text
    assert "mo.ui.button" not in text and "run_button" not in text
    # the GPU is asked for only when there is something left to score
    assert "require_accelerator" not in text and "turn the GPU on" in text


def test_the_boa_price_notebook_checks_its_sweeps_before_any_table():
    text = BOA_PRICE.read_text()
    steps = [
        "kappaset.cloudsen12_sweeps(RESULTS_DIR)", "kappaset.load(tiles, KAPPASET_DIR, development)",
        "boa_price.pending(RESULTS_DIR)", "boa_price.run_published(", "boa_price.run_cloud(",
        "boa_price.check_against_counts(", "boa_price.table_published(published)",
        "boa_price.figure_published(", "boa_price.table_control(", "boa_price.figure_by_share(",
        "significance.table_gain(", "significance.table_shadow_minus_cloud(",
        "significance.table_equal_recall(", "significance.table_fall_with_share(",
        "kappaset.load(tiles, KAPPASET_DIR, development | near)", "drive_mirror.push_all()",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert f"omnicloudmask[legacy]=={PINNED_VERSION}" in text and "ocm.check_version()" in text
    assert "google.colab" not in text and "session.device" not in text
    assert "mo.ui.button" not in text and "run_button" not in text
    # the GPU and the patches are asked for only when a sweep is left to make
    assert "require_accelerator" not in text and "turn the GPU on" in text


def test_the_double_epochs_notebook_checks_the_overlap_before_it_asks_for_a_gpu():
    text = DOUBLE_EPOCHS.read_text()
    steps = [
        "training_overlap.marks(", "training_overlap.table_versions_without(",
        "double_epochs.pending_runs(store)", "turn the GPU on",
        "double_epochs.build_training_cache(", "double_epochs.train(pairs, store",
        "double_epochs.table_convergence(", "double_epochs.figure_convergence(",
        "operating_point.run(", "double_epochs.table_verdict(", "drive_mirror.push_all()\n    print",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert "wanted=lambda path: double_epochs.restored_at_start(path)" in text
    assert "google.colab" not in text and "session.device" not in text
    assert "mo.ui.button" not in text and "run_button" not in text
    assert "BREAK_LOCKS = False" in text


def test_the_scenes_notebook_checks_the_choice_before_it_reads_a_picture():
    text = SCENES.read_text()
    steps = [
        "scenes.choose(scenes.ranked(changes))", '"docs/results/scene-chosen.csv"',
        "drive_mirror.pull(", "scenes.load_scores(store, DEVICE)", "scenes.collect(",
        "scenes.table_scenes(", "scenes.figure(arrays, picked, scenes.OURS)", "scenes.save(",
        "drive_mirror.push_all()",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert f"omnicloudmask[legacy]=={PINNED_VERSION}" in text and "ocm.check_version()" in text
    assert "google.colab" not in text and "run_button" not in text


def test_the_label_edges_notebook_checks_the_counts_before_any_table():
    text = LABEL_EDGES.read_text()
    steps = [
        "kappaset.cloudsen12_sweeps(RESULTS_DIR)", "scenes.published_sweeps(RESULTS_DIR)",
        "label_edges.pending(RESULTS_DIR)", "turn the GPU on", "label_edges.run(",
        "saved=lambda paths: drive_mirror.push(", "label_edges.load_sweeps(RESULTS_DIR)",
        "label_edges.check_against_saved(", "label_edges.table_scores(edges)",
        "label_edges.table_verdict(", "label_edges.table_where(edges)",
        'label_edges.figure_change(scores_table, "shadow")',
        'label_edges.figure_change(scores_table, "mask")', "drive_mirror.push_all()",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert f"omnicloudmask[legacy]=={PINNED_VERSION}" in text and "ocm.check_version()" in text
    assert "google.colab" not in text and "session.device" not in text
    assert "mo.ui.button" not in text and "run_button" not in text


def test_every_molab_notebook_installs_the_versions_the_models_were_trained_with():
    """fastai 2.9 dropped methods that train/progress.py calls, and a run is compared only
    with runs of the same versions."""
    notebooks = sorted(NOTEBOOK.parents[1].glob("*/*molab*.py"))
    assert len(notebooks) >= 7
    for path in notebooks:
        header = path.read_text().split("# ///")[1]
        for pin in ("fastai==2.8.12", "torch==2.11.0", "numpy==2.4.6", "timm==1.0.32"):
            assert f'"{pin}"' in header, f"{path.name} does not pin {pin}"


def test_the_dilation_notebook_checks_the_counts_before_any_table():
    text = DILATION.read_text()
    steps = [
        "kappaset.cloudsen12_sweeps(RESULTS_DIR)", "scenes.published_sweeps(RESULTS_DIR)",
        "dilation.pending(RESULTS_DIR)", "turn the GPU on", "dilation.run(",
        "saved=lambda paths: drive_mirror.push(", "dilation.load_sweeps(RESULTS_DIR)",
        "dilation.check_against_saved(", "dilation.table_same_clear(dilated)",
        "dilation.table_cost(dilated)", "dilation.table_mask_score(", "dilation.save_tables(",
        "drive_mirror.push_all()",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert f"omnicloudmask[legacy]=={PINNED_VERSION}" in text and "ocm.check_version()" in text
    assert "google.colab" not in text and "session.device" not in text
    assert "mo.ui.button" not in text and "run_button" not in text


def test_the_composite_notebook_checks_the_masks_before_any_table():
    text = COMPOSITE.read_text()
    steps = [
        "kappaset.cloudsen12_sweeps(RESULTS_DIR)", "scenes.published_sweeps(RESULTS_DIR)",
        "composite.recipes(", "composite.pending(RESULTS_DIR)", "turn the GPU on",
        "composite.run(", "saved=lambda paths: drive_mirror.push(", "composite.load(RESULTS_DIR)",
        "composite.check_against_saved(", "composite.table_recipes(",
        "composite.table_same_clear(", "composite.table_best(", "composite.pick_regions(",
        "composite.collect(", "composite.save_tables(", "drive_mirror.push_all()",
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert f"omnicloudmask[legacy]=={PINNED_VERSION}" in text and "ocm.check_version()" in text
    assert "google.colab" not in text and "session.device" not in text
    assert "mo.ui.button" not in text and "run_button" not in text


def test_the_joint_notebook_sends_the_first_part_before_kappaset():
    text = JOINT.read_text()
    steps = [
        "kappaset.cloudsen12_sweeps(RESULTS_DIR)", "scenes.published_sweeps(RESULTS_DIR)",
        "dilation.load_sweeps(RESULTS_DIR)", "joint.pending(RESULTS_DIR)", "turn the GPU on",
        "joint.run(", "saved=lambda paths: drive_mirror.push(", "joint.check_against_saved(",
        "joint.table_same_clear(test_models)", "joint.table_cost(test_models)",
        "joint.table_log_price(test_models)", "joint.table_scores(test_models)",
        "joint.save_tables(", "kappaset.listing(", "kappaset_files.check_tiles(",
        "joint.score_kappaset(", "joint.kappaset_models(", "joint.table_kappaset_scores(",
        "joint.table_same_clear(external_models)", "joint.table_cost(external_models)",
        '"kappaset-scores": kappaset_scores_table',
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert text.count("drive_mirror.push_all()") == 3
    assert f"omnicloudmask[legacy]=={PINNED_VERSION}" in text and "ocm.check_version()" in text
    assert "google.colab" not in text and "session.device" not in text
    assert "mo.ui.button" not in text and "run_button" not in text


def test_the_families_notebook_checks_the_networks_before_the_long_run():
    text = FAMILIES.read_text()
    steps = [
        "kappaset.cloudsen12_sweeps(RESULTS_DIR)", "scenes.published_sweeps(RESULTS_DIR)",
        "joint.load_sweeps(RESULTS_DIR)", "composite.load(RESULTS_DIR)",
        "families.pending(RESULTS_DIR)", "turn the GPU on", "sources.extra_table(",
        "families.agreement_with_published(", "families.run(",
        "saved=lambda paths: drive_mirror.push(", "families.table_inference(",
        "families.table_constant(networks)", "joint.table_same_clear(networks)",
        "families.run_joint(", "families.check_composites(shadow_composites",
        "families.check_composites(joint_composites", "families.table_same_clear(",
        "families.table_joint_image(", "families.count_extra(", "families.count_high(",
        "families.as_distributed(", "families.table_levels(", "families.table_pairs(",
        '"pairs": pairs_table',
    ]
    positions = [text.index(step) for step in steps]
    assert positions == sorted(positions)
    assert text.count("drive_mirror.push_all()") == 3
    assert f"omnicloudmask[legacy]=={PINNED_VERSION}" in text and "ocm.check_version()" in text
    assert "google.colab" not in text and "session.device" not in text
    assert "mo.ui.button" not in text and "run_button" not in text
