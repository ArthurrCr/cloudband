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
    from cloudband.acquisition.remote_zip import content_length, range_fetcher
    from cloudband.baselines import ocm
    from cloudband.datasets import cloudsen12
    from cloudband.datasets import kappaset as kappaset_files
    from cloudband.pipelines import (
        dilation,
        joint,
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
        cloudsen12,
        content_length,
        dilation,
        drive_service,
        finish_sign_in,
        joint,
        kappaset,
        kappaset_files,
        l1c13_eval,
        load_credentials,
        operating_point,
        range_fetcher,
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
def _(
    DriveMirror,
    PROJECT_DIR,
    RunStore,
    WORK_DIR,
    drive,
    joint,
    l1c13_eval,
    start,
):
    # Moving the whole mask against moving only the shadow (E32), inference only.
    # results/ comes from the Drive with the sweeps of the earlier notebooks. The counts of
    # KappaSet go to cloudband_treino/kappaset_masks.
    DRIVE_FOLDER = ("cloudband_treino",)
    TRAINING_DIR = WORK_DIR / "cloudband_treino"
    RESULTS_DIR = TRAINING_DIR / "results"
    MASKS_DIR = TRAINING_DIR / joint.FOLDER
    FIGURES_DIR = RESULTS_DIR / "figures"

    session = start(PROJECT_DIR)
    drive_mirror = DriveMirror(
        drive, TRAINING_DIR, drive_folder=DRIVE_FOLDER,
        mirrored=("results", "checkpoints", joint.FOLDER),
        wanted=lambda path: l1c13_eval.restored_at_start(path)
        or path.startswith(f"{joint.FOLDER}/"),
    )
    print(f"{drive_mirror.restore()} file(s) restored from {drive_mirror.where}")
    store = RunStore(
        results_dir=RESULTS_DIR,
        checkpoint_dir=TRAINING_DIR / "checkpoints",
        source_dir=PROJECT_DIR / "models",
    )

    def relative(paths):
        return tuple(drive_mirror.relative(path) for path in paths)

    return FIGURES_DIR, MASKS_DIR, RESULTS_DIR, drive_mirror, relative, store


@app.cell
def _(RESULTS_DIR, dilation, kappaset, scenes):
    # What the earlier notebooks saved. Read first: the new sweeps are checked against them.
    cloudsen12_sweeps = kappaset.cloudsen12_sweeps(RESULTS_DIR)
    published = scenes.published_sweeps(RESULTS_DIR)
    dilated = dilation.load_sweeps(RESULTS_DIR)
    print(f"{len(cloudsen12_sweeps)} + {len(published)} saved sweeps found")
    return cloudsen12_sweeps, dilated, published


@app.cell
def _(RESULTS_DIR, WORK_DIR, joint, operating_point, torch):
    # The patches (all 13 bands of the validation and test splits, about 10 GB) are copied
    # to the session disk only if there is a sweep left to make.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    pending = joint.pending(RESULTS_DIR)
    print(f"{len(pending)} sweep(s) of CloudSEN12+ left to make")
    if pending and DEVICE == "cpu":
        raise RuntimeError("sweeps are left to make: turn the GPU on and run again")
    tables, cache = None, None
    if pending:
        tables = operating_point.load_tables()
        cache = operating_point.build_cache(WORK_DIR / "cloudband_test_cache", tables)
    return DEVICE, cache, tables


@app.cell
def _(DEVICE, RESULTS_DIR, cache, drive_mirror, joint, relative, store, tables):
    # OmniCloudMask 1.0 to 4.0 and the 5 seeds of the 13-band cross-entropy networks. Each
    # goes to the Drive as soon as it is done: if the session ends, run the notebook again
    # and it goes on from what is missing.
    joint.run(
        cache, tables, store, RESULTS_DIR, DEVICE,
        fetch=lambda paths: drive_mirror.pull(relative(paths)),
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    joint_sweeps = joint.load_sweeps(RESULTS_DIR)
    return (joint_sweeps,)


@app.cell
def _(cloudsen12_sweeps, dilated, joint, joint_sweeps, published):
    # With no constant the masks must be the saved ones. An error here means that other
    # weights, bands or patches were read: send the message before using anything below.
    check_table = joint.check_against_saved(joint_sweeps, cloudsen12_sweeps, published)
    test_models = joint.models(joint_sweeps, cloudsen12_sweeps, published, dilated)
    check_table
    return check_table, test_models


@app.cell
def _(joint, test_models):
    # The main reading. Every way of masking more removes the clear pixels that the shadow
    # constant removes; "diff" is the contamination it leaves minus what that one leaves. A
    # negative value is a better way. "equivalent" is an interval inside half a point.
    same_clear_table = joint.table_same_clear(test_models)
    same_clear_table
    return (same_clear_table,)


@app.cell
def _(FIGURES_DIR, joint, same_clear_table, show):
    # Left of 0, the way leaves less contamination than the constant on shadow.
    same_clear_figure = joint.figure_same_clear(same_clear_table)
    show(same_clear_figure, FIGURES_DIR, "joint-same-clear", lambda _f: None)
    same_clear_figure
    return (same_clear_figure,)


@app.cell
def _(joint, test_models):
    # Cost when one accepts to lose 1, 2 or 3 clear pixels to remove a contaminated one, each
    # way chosen on the validation.
    cost_table = joint.table_cost(test_models)
    cost_table
    return (cost_table,)


@app.cell
def _(joint, test_models):
    # The constant of lowest cost against the log of the price. For the sum of the
    # probabilities they are equal when the network is calibrated.
    log_price_table = joint.table_log_price(test_models)
    log_price_table
    return (log_price_table,)


@app.cell
def _(FIGURES_DIR, joint, log_price_table, show):
    # Above the dashed line, the network is too sure of clear sky (right panel only).
    log_price_figure = joint.figure_log_price(log_price_table)
    show(log_price_figure, FIGURES_DIR, "joint-log-price", lambda _f: None)
    log_price_figure
    return (log_price_figure,)


@app.cell
def _(joint, test_models):
    # The two scores with each way, at the constant that removes the same clear pixels on the
    # validation.
    scores_table = joint.table_scores(test_models)
    scores_table
    return (scores_table,)


@app.cell
def _(
    RESULTS_DIR,
    check_table,
    cost_table,
    drive_mirror,
    joint,
    log_price_table,
    same_clear_table,
    scores_table,
):
    # The tables of CloudSEN12+ are sent before the longer part, KappaSet.
    joint.save_tables(RESULTS_DIR, {
        "check": check_table, "same-clear": same_clear_table, "cost": cost_table,
        "log-price": log_price_table, "scores": scores_table,
    })
    print(f"{len(drive_mirror.push_all().uploaded)} file(s) sent to the Drive")
    first_part = True
    return (first_part,)


@app.cell
def _(
    MASKS_DIR,
    cloudsen12,
    content_length,
    drive_mirror,
    first_part,
    kappaset,
    kappaset_files,
    range_fetcher,
):
    # KappaSet (Zenodo 7100327, CC BY 4.0): the list of files of the 56 GB archive, a check of
    # a few sub-tiles, and the products that CloudSEN12+ also has, which are left out.
    assert first_part
    fetch = range_fetcher(kappaset_files.URL)
    tiles = kappaset.listing(MASKS_DIR, fetch, content_length(kappaset_files.URL))
    drive_mirror.push_all()
    development = kappaset.development_products(cloudsen12.load_remote(cloudsen12.REMOTE_L1C))
    checked_tiles = kappaset_files.check_tiles(fetch, tiles)
    checked_tiles
    return checked_tiles, development, fetch, tiles


@app.cell
def _(
    DEVICE,
    MASKS_DIR,
    checked_tiles,
    drive_mirror,
    fetch,
    joint,
    kappaset_files,
    relative,
    store,
    tiles,
):
    # The 15 networks trained here and OmniCloudMask 1.0 and 2.0 on every sub-tile, read from
    # Zenodo as they are needed. Each shard of 128 goes to the Drive as soon as it is done: if
    # the session ends, run the notebook again and it goes on from the next shard.
    assert len(checked_tiles)

    def _load():
        if DEVICE == "cpu":
            raise RuntimeError("shards are left to score: turn the GPU on and run again")
        drive_mirror.pull(relative(joint.checkpoint_paths(store)))
        return joint.load_scores(store, DEVICE)

    joint.score_kappaset(
        tiles, MASKS_DIR,
        read=lambda block: kappaset_files.read_tiles(fetch, block),
        load=_load,
        device=DEVICE,
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    scored = True
    return (scored,)


@app.cell
def _(
    MASKS_DIR,
    cloudsen12_sweeps,
    development,
    dilated,
    joint,
    joint_sweeps,
    published,
    scored,
    tiles,
):
    # Everything used here was chosen on the validation split of CloudSEN12+.
    assert scored
    external_models = joint.kappaset_models(
        tiles, MASKS_DIR, development, cloudsen12_sweeps, published, joint_sweeps, dilated
    )
    kappaset_scores_table = joint.table_kappaset_scores(external_models)
    kappaset_scores_table
    return external_models, kappaset_scores_table


@app.cell
def _(external_models, joint):
    # The same clear pixels lost, on KappaSet, with the dilation too.
    kappaset_same_clear_table = joint.table_same_clear(external_models)
    kappaset_same_clear_table
    return (kappaset_same_clear_table,)


@app.cell
def _(FIGURES_DIR, joint, kappaset_same_clear_table, show):
    kappaset_figure = joint.figure_same_clear(kappaset_same_clear_table)
    show(kappaset_figure, FIGURES_DIR, "joint-kappaset-same-clear", lambda _f: None)
    kappaset_figure
    return (kappaset_figure,)


@app.cell
def _(external_models, joint):
    # Cost on KappaSet, with the constants chosen on CloudSEN12+.
    kappaset_cost_table = joint.table_cost(external_models)
    kappaset_cost_table
    return (kappaset_cost_table,)


@app.cell
def _(
    RESULTS_DIR,
    drive_mirror,
    joint,
    kappaset_cost_table,
    kappaset_figure,
    kappaset_same_clear_table,
    kappaset_scores_table,
    log_price_figure,
    same_clear_figure,
):
    # Sends the tables and the figures to the shared folder.
    assert None not in (same_clear_figure, log_price_figure, kappaset_figure)
    joint.save_tables(RESULTS_DIR, {
        "kappaset-scores": kappaset_scores_table,
        "kappaset-same-clear": kappaset_same_clear_table,
        "kappaset-cost": kappaset_cost_table,
    })
    print(f"{len(drive_mirror.push_all().uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
