# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "fastai==2.8.12",
#     "torch==2.11.0",
#     "numpy==2.4.6",
#     "timm==1.0.32",
#     "transformers",
#     "scipy",
#     "matplotlib",
#     "tacoreader",
#     "rasterio",
#     "pandas",
#     "requests",
#     "h5py",
#     "omnicloudmask[legacy]==1.7.0",
#     "google-api-python-client",
#     "google-auth",
#     "google-auth-oauthlib",
# ]
# ///
import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    from pathlib import Path

    NOTEBOOK_DIR = Path(mo.notebook_dir() or Path.cwd()).resolve()
    return NOTEBOOK_DIR, Path, mo


@app.cell
def _(Path):
    import os
    import subprocess
    import sys

    REPO_URL = "https://github.com/ArthurrCr/cloudband.git"
    BRANCH = "main"
    # Everything big (code, cache, runs) goes under one folder of the session disk.
    WORK_DIR = Path(os.environ.get("CLOUDBAND_WORK_DIR", Path.home() / "cloudband_work"))
    PROJECT_DIR = WORK_DIR / "cloudband"
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    if not (PROJECT_DIR / ".git").exists():
        subprocess.run(
            ["git", "clone", "--quiet", "--branch", BRANCH, REPO_URL, str(PROJECT_DIR)], check=True
        )
    else:
        subprocess.run(["git", "-C", str(PROJECT_DIR), "fetch", "--quiet", "origin"], check=True)
        subprocess.run(
            ["git", "-C", str(PROJECT_DIR), "reset", "--quiet", "--hard", f"origin/{BRANCH}"],
            check=True,
        )

    SRC_DIR = str(PROJECT_DIR / "src")
    os.chdir(PROJECT_DIR)
    if SRC_DIR not in sys.path:
        sys.path.insert(0, SRC_DIR)
    return PROJECT_DIR, WORK_DIR, os


@app.cell
def _(os):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import pandas as pd
    import torch

    from cloudband.colab.session import reload_package, start

    reload_package("cloudband")

    from cloudband.molab.drive_sync import (
        DriveMirror,
        client_config_from,
        drive_service,
        finish_sign_in,
        load_credentials,
        start_sign_in,
    )
    from cloudband.baselines import ocm
    from cloudband.pipelines import (
        composite,
        kappaset,
        l1c13_eval,
        operating_point,
        scenes,
    )
    from cloudband.pipelines.phase2_eval import show
    from cloudband.train.store import RunStore

    pd.set_option("display.precision", 2)
    ocm.check_version()
    return (
        DriveMirror,
        RunStore,
        client_config_from,
        composite,
        drive_service,
        finish_sign_in,
        kappaset,
        l1c13_eval,
        load_credentials,
        operating_point,
        scenes,
        show,
        start,
        start_sign_in,
        torch,
    )


@app.cell
def _(NOTEBOOK_DIR, Path, load_credentials, mo, os):
    GOOGLE_TOKEN_FILE = Path(
        os.environ.get("GDRIVE_TOKEN_FILE", NOTEBOOK_DIR / "gdrive_token.json")
    )
    _saved = (
        GOOGLE_TOKEN_FILE.read_text()
        if GOOGLE_TOKEN_FILE.exists()
        else os.environ.get("GDRIVE_TOKEN", "")
    )
    saved_credentials = load_credentials(_saved) if _saved else None
    _clients = sorted(NOTEBOOK_DIR.glob("client_secret*.json"))
    client_text = (
        _clients[0].read_text() if _clients else os.environ.get("GDRIVE_CLIENT_SECRET_JSON", "")
    )
    client_file = mo.ui.file(filetypes=[".json"], label="client_secret JSON (Google Cloud, Desktop app)")
    if saved_credentials is not None:
        _shown = "Google: signed in with the saved token"
    elif client_text:
        _shown = "Google: OAuth client found, sign in below"
    else:
        _shown = client_file
    _shown
    return GOOGLE_TOKEN_FILE, client_file, client_text, saved_credentials


@app.cell
def _(
    client_config_from,
    client_file,
    client_text,
    mo,
    saved_credentials,
    start_sign_in,
):
    if saved_credentials is not None:
        sign_in_flow, pasted_box, _shown = None, None, None
    else:
        _text = client_text or (client_file.contents() or b"").decode()
        mo.stop(not _text, "Upload the client_secret JSON above to go on.")
        sign_in_flow, _url = start_sign_in(client_config_from(_text))
        pasted_box = mo.ui.text(
            label="After allowing, paste here the whole address of the page that did not load",
            full_width=True,
        )
        _shown = mo.vstack(
            [
                mo.Html(f'<a href="{_url}" target="_blank">1. Open this Google page and allow access to the Drive</a>'),
                pasted_box,
            ]
        )
    _shown
    return pasted_box, sign_in_flow


@app.cell
def _(
    GOOGLE_TOKEN_FILE,
    drive_service,
    finish_sign_in,
    mo,
    pasted_box,
    saved_credentials,
    sign_in_flow,
):
    if saved_credentials is not None:
        google_credentials = saved_credentials
    else:
        mo.stop(not pasted_box.value.strip(), "Waiting for the pasted address.")
        google_credentials = finish_sign_in(sign_in_flow, pasted_box.value)
        try:
            GOOGLE_TOKEN_FILE.write_text(google_credentials.to_json())
            print(f"token saved in {GOOGLE_TOKEN_FILE}; the next session skips the sign-in")
        except OSError as _error:
            print(f"token not saved ({_error}); the next session asks for the sign-in again")
    drive = drive_service(google_credentials)
    _me = drive.about().get(fields="user(emailAddress)").execute()["user"]["emailAddress"]
    print(f"Google Drive of {_me}")
    return drive, google_credentials


@app.cell
def _(DriveMirror, PROJECT_DIR, RunStore, WORK_DIR, drive, l1c13_eval, start):
    # The cloud-free image that each mask gives, with the five dates of every region of the
    # test split (E29), inference only.
    # results/ comes from the Drive with the sweeps of operating_point_l1c13_molab.py and
    # boa_price_molab.py.
    DRIVE_FOLDER = ("cloudband_treino",)
    TRAINING_DIR = WORK_DIR / "cloudband_treino"
    RESULTS_DIR = TRAINING_DIR / "results"
    FIGURES_DIR = RESULTS_DIR / "figures"

    session = start(PROJECT_DIR)
    drive_mirror = DriveMirror(
        drive, TRAINING_DIR, drive_folder=DRIVE_FOLDER,
        mirrored=("results", "checkpoints"), wanted=l1c13_eval.restored_at_start,
    )
    print(f"{drive_mirror.restore()} file(s) restored from {drive_mirror.where}")
    store = RunStore(
        results_dir=RESULTS_DIR,
        checkpoint_dir=TRAINING_DIR / "checkpoints",
        source_dir=PROJECT_DIR / "models",
    )

    def relative(paths):
        return tuple(drive_mirror.relative(path) for path in paths)

    return FIGURES_DIR, RESULTS_DIR, drive_mirror, relative, store


@app.cell
def _(RESULTS_DIR, composite, kappaset, scenes):
    # The sweeps saved before: the two biases of each model come from their validation, and
    # the new masks are checked against their test.
    cloudsen12_sweeps = kappaset.cloudsen12_sweeps(RESULTS_DIR)
    published = scenes.published_sweeps(RESULTS_DIR)
    chosen_masks = composite.recipes(cloudsen12_sweeps, published)
    print(f"{len(cloudsen12_sweeps)} + {len(published)} saved sweeps found")
    return chosen_masks, cloudsen12_sweeps, published


@app.cell
def _(RESULTS_DIR, WORK_DIR, composite, operating_point, torch):
    # The 975 patches of the test split, all 13 bands, are copied to the session disk only if
    # something is left to make.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    EXAMPLES_PATH = RESULTS_DIR / "phase2-v2-composite-examples.npz"
    pending = composite.pending(RESULTS_DIR)
    print(f"{len(pending)} file(s) of composites left to make")
    if pending and DEVICE == "cpu":
        raise RuntimeError("composites are left to make: turn the GPU on and run again")
    tables, cache = None, None
    if pending or not EXAMPLES_PATH.exists():
        tables = {composite.SPLIT: operating_point.load_tables()[composite.SPLIT]}
        cache = operating_point.build_cache(WORK_DIR / "cloudband_test_cache", tables)
    return DEVICE, EXAMPLES_PATH, cache, tables


@app.cell
def _(
    DEVICE,
    RESULTS_DIR,
    cache,
    composite,
    drive_mirror,
    relative,
    store,
    tables,
):
    # OmniCloudMask 1.0 to 4.0 and the 5 seeds of the 13-band cross-entropy networks. Each
    # goes to the Drive as soon as it is done: if the session ends, run the notebook again
    # and it goes on from what is missing.
    composite.run(
        cache, tables, store, RESULTS_DIR, DEVICE,
        fetch=lambda paths: drive_mirror.pull(relative(paths)),
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    composed = composite.load(RESULTS_DIR)
    return (composed,)


@app.cell
def _(cloudsen12_sweeps, composed, composite, published):
    # The masks must be the saved ones. An error here means that other weights, bands or
    # patches were read: send the message before using anything below.
    check_table = composite.check_against_saved(composed, cloudsen12_sweeps, published)
    check_table
    return (check_table,)


@app.cell
def _(check_table, chosen_masks, composed, composite):
    # The distance to the image made with the mask of the annotator, and what the two biases
    # change in it. A negative "diff" is an image closer to the reference. "no mask" gives
    # the scale. No GPU from here on, but for the examples.
    assert len(check_table)
    recipes_table = composite.table_recipes(composed, chosen_masks)
    recipes_table.xs(composite.DISTANCE, level="measure")
    return (recipes_table,)


@app.cell
def _(FIGURES_DIR, composite, recipes_table, show):
    # The main reading. Left of 0, the bias gives a better image.
    distance_figure = composite.figure_recipes(recipes_table)
    show(distance_figure, FIGURES_DIR, "composite-distance", lambda _f: None)
    distance_figure
    return (distance_figure,)


@app.cell
def _(recipes_table):
    # Where the change comes from: dates lost, contamination let in, both or empty pixels.
    recipes_table["diff"].astype(float).unstack("measure")
    return


@app.cell
def _(FIGURES_DIR, composite, recipes_table, show):
    # Pixels left with no clear date.
    empty_figure = composite.figure_recipes(recipes_table, composite.EMPTY)
    show(empty_figure, FIGURES_DIR, "composite-empty", lambda _f: None)
    empty_figure
    return (empty_figure,)


@app.cell
def _(check_table, composed, composite):
    # The bias and the dilation that lose the same clear pixels. It takes a few minutes.
    assert len(check_table)
    same_clear_table = composite.table_same_clear(composed)
    same_clear_table.xs(composite.DISTANCE, level="measure")
    return (same_clear_table,)


@app.cell
def _(FIGURES_DIR, composite, same_clear_table, show):
    # Against 20 m of dilation. Left of 0, the bias gives a better image.
    same_clear_figure = composite.figure_same_clear(same_clear_table)
    show(same_clear_figure, FIGURES_DIR, "composite-same-clear", lambda _f: None)
    same_clear_figure
    return (same_clear_figure,)


@app.cell
def _(FIGURES_DIR, composite, same_clear_table, show):
    # The same comparison in the pixels left with no clear date.
    same_clear_empty_figure = composite.figure_same_clear(same_clear_table, composite.EMPTY)
    show(same_clear_empty_figure, FIGURES_DIR, "composite-same-clear-empty", lambda _f: None)
    same_clear_empty_figure
    return (same_clear_empty_figure,)


@app.cell
def _(check_table, cloudsen12_sweeps, composed, composite, published):
    # The bias of lowest distance, beside the two chosen on the validation.
    assert len(check_table)
    path_table = composite.table_path(composed)
    best_table = composite.table_best(composed, cloudsen12_sweeps, published)
    best_table
    return best_table, path_table


@app.cell
def _(FIGURES_DIR, best_table, composite, path_table, show):
    # The distance along the bias and along the dilation, for each model.
    path_figure = composite.figure_path(path_table, best_table)
    show(path_figure, FIGURES_DIR, "composite-path", lambda _f: None)
    path_figure
    return (path_figure,)


@app.cell
def _(check_table, chosen_masks, composed, composite):
    # The change with the bias of best shadow score, by the number of dates that are clear
    # for the annotator.
    assert len(check_table)
    views_table = composite.table_by_views(composed, chosen_masks)
    views_table
    return (views_table,)


@app.cell
def _(check_table, chosen_masks, composed, composite):
    # The regions of the figure, picked by the rule written before the run.
    assert len(check_table)
    picked_table = composite.pick_regions(composed, chosen_masks)
    picked_table
    return (picked_table,)


@app.cell
def _(
    DEVICE,
    EXAMPLES_PATH,
    cache,
    chosen_masks,
    composite,
    drive_mirror,
    l1c13_eval,
    picked_table,
    relative,
    scenes,
    store,
    tables,
):
    # Their composites, with the ensemble of seed 0.
    if not EXAMPLES_PATH.exists():
        drive_mirror.pull(relative(scenes.checkpoints(store)))
        scenes.save(
            composite.collect(
                picked_table,
                cache.samples(composite.SPLIT, tables[composite.SPLIT]),
                composite.example_scores(store, DEVICE),
                chosen_masks[l1c13_eval.LABELS[composite.EXAMPLE_MODEL]],
                DEVICE,
            ),
            EXAMPLES_PATH,
        )
    examples = scenes.load(EXAMPLES_PATH)
    return (examples,)


@app.cell
def _(FIGURES_DIR, composite, examples, picked_table, show):
    # Blue is closer to the reference with the constant, red is farther.
    examples_figure = composite.figure_examples(examples, picked_table)
    show(examples_figure, FIGURES_DIR, "composite-examples", lambda _f: None)
    examples_figure
    return (examples_figure,)


@app.cell
def _(
    RESULTS_DIR,
    best_table,
    check_table,
    composite,
    distance_figure,
    drive_mirror,
    empty_figure,
    examples_figure,
    path_figure,
    path_table,
    picked_table,
    recipes_table,
    same_clear_empty_figure,
    same_clear_figure,
    same_clear_table,
    views_table,
):
    # Sends the tables, the examples and the figures to the shared folder.
    assert None not in (
        distance_figure, empty_figure, same_clear_figure, same_clear_empty_figure, path_figure,
        examples_figure,
    )
    composite.save_tables(RESULTS_DIR, {
        "check": check_table, "recipes": recipes_table, "same-clear": same_clear_table,
        "path": path_table, "best": best_table, "views": views_table, "picked": picked_table,
    })
    _report = drive_mirror.push_all()
    print(f"{len(_report.uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
