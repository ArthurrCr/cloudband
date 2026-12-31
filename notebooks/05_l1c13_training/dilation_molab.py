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
        dilation,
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
        dilation,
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
    # The bias on the shadow score against widening the mask (E27), inference only.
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
def _(RESULTS_DIR, kappaset, scenes):
    # The sweeps with every pixel, saved before. Read first: the new ones are checked
    # against them.
    cloudsen12_sweeps = kappaset.cloudsen12_sweeps(RESULTS_DIR)
    published = scenes.published_sweeps(RESULTS_DIR)
    print(f"{len(cloudsen12_sweeps)} + {len(published)} saved sweeps found")
    return cloudsen12_sweeps, published


@app.cell
def _(RESULTS_DIR, WORK_DIR, dilation, operating_point, torch):
    # The patches (all 13 bands of the validation and test splits, about 10 GB) are copied
    # to the session disk only if there is a sweep left to make.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    pending = dilation.pending(RESULTS_DIR)
    print(f"{len(pending)} sweep(s) left to make")
    if pending and DEVICE == "cpu":
        raise RuntimeError("sweeps are left to make: turn the GPU on and run again")
    tables, cache = None, None
    if pending:
        tables = operating_point.load_tables()
        cache = operating_point.build_cache(WORK_DIR / "cloudband_test_cache", tables)
    return DEVICE, cache, tables


@app.cell
def _(
    DEVICE,
    RESULTS_DIR,
    cache,
    dilation,
    drive_mirror,
    relative,
    store,
    tables,
):
    # OmniCloudMask 1.0 to 4.0 and the 5 seeds of the 13-band cross-entropy networks. Each
    # goes to the Drive as soon as it is done: if the session ends, run the notebook again
    # and it goes on from what is missing.
    dilation.run(
        cache, tables, store, RESULTS_DIR, DEVICE,
        fetch=lambda paths: drive_mirror.pull(relative(paths)),
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    dilated = dilation.load_sweeps(RESULTS_DIR)
    return (dilated,)


@app.cell
def _(cloudsen12_sweeps, dilated, dilation, published):
    # With no dilation the masks must be the saved ones. An error here means that other
    # weights, bands or patches were read: send the message before using anything below.
    check_table = dilation.check_against_saved(dilated, cloudsen12_sweeps, published)
    check_table
    return (check_table,)


@app.cell
def _(check_table, dilated, dilation):
    # For each radius, the contamination that the dilation leaves in the mask and the one
    # that the bias leaves when it removes the same clear pixels. A negative "diff" is a
    # bias that leaves less. No GPU from here on.
    assert len(check_table)
    same_clear_table = dilation.table_same_clear(dilated)
    same_clear_table
    return (same_clear_table,)


@app.cell
def _(FIGURES_DIR, dilation, same_clear_table, show):
    # The main reading, 20 m of dilation. Left of 0, the bias leaves less contamination.
    same_clear_figure = dilation.figure_same_clear(same_clear_table)
    show(same_clear_figure, FIGURES_DIR, "dilation-same-clear", lambda _f: None)
    same_clear_figure
    return (same_clear_figure,)


@app.cell
def _(check_table, dilated, dilation):
    # Cost when one accepts to lose 1, 2 or 3 clear pixels to remove a contaminated one:
    # only the bias, only the dilation, or both, each chosen on the validation.
    assert len(check_table)
    cost_table = dilation.table_cost(dilated)
    cost_table
    return (cost_table,)


@app.cell
def _(FIGURES_DIR, cost_table, dilation, show):
    # Only the bias against only the dilation. Left of 0, the bias costs less.
    cost_figure = dilation.figure_cost(cost_table, dilation.PAIRS[0])
    show(cost_figure, FIGURES_DIR, "dilation-cost", lambda _f: None)
    cost_figure
    return (cost_figure,)


@app.cell
def _(FIGURES_DIR, cost_table, dilation, show):
    # Both against only the dilation. Left of 0, the bias still adds something.
    both_figure = dilation.figure_cost(cost_table, dilation.PAIRS[1])
    show(both_figure, FIGURES_DIR, "dilation-cost-both", lambda _f: None)
    both_figure
    return (both_figure,)


@app.cell
def _(check_table, dilated, dilation):
    # What the dilation adds to the bias. This comparison is not in the rule written before
    # the run.
    assert len(check_table)
    sum_table = dilation.table_cost(dilated, pairs=dilation.SUM)
    sum_table
    return (sum_table,)


@app.cell
def _(check_table, cloudsen12_sweeps, dilated, dilation, published):
    # Does the bias still lower the median BOA of the mask after it was widened? It takes a
    # few minutes on two CPU cores.
    assert len(check_table)
    mask_score_table = dilation.table_mask_score(dilated, cloudsen12_sweeps, published)
    mask_score_table
    return (mask_score_table,)


@app.cell
def _(FIGURES_DIR, dilation, mask_score_table, show):
    # That change with no dilation, with 20 m and with 120 m.
    mask_score_figure = dilation.figure_mask_score(mask_score_table)
    show(mask_score_figure, FIGURES_DIR, "dilation-mask-score", lambda _f: None)
    mask_score_figure
    return (mask_score_figure,)


@app.cell
def _(
    RESULTS_DIR,
    both_figure,
    check_table,
    cost_figure,
    cost_table,
    dilation,
    drive_mirror,
    mask_score_figure,
    mask_score_table,
    same_clear_figure,
    same_clear_table,
    sum_table,
):
    # Sends the tables and the figures to the shared folder.
    assert None not in (same_clear_figure, cost_figure, both_figure, mask_score_figure)
    dilation.save_tables(RESULTS_DIR, {
        "check": check_table, "same-clear": same_clear_table, "cost": cost_table,
        "mask-score": mask_score_table, "sum": sum_table,
    })
    _report = drive_mirror.push_all()
    print(f"{len(_report.uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
