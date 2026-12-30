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
        kappaset,
        l1c13_eval,
        label_edges,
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
        drive_service,
        finish_sign_in,
        kappaset,
        l1c13_eval,
        label_edges,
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
    # The two scores without the pixels near an annotated edge (E25), inference only.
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
def _(RESULTS_DIR, WORK_DIR, label_edges, operating_point, torch):
    # The patches (all 13 bands of the validation and test splits, about 10 GB) are copied
    # to the session disk only if there is a sweep left to make.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    pending = label_edges.pending(RESULTS_DIR)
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
    drive_mirror,
    label_edges,
    relative,
    store,
    tables,
):
    # OmniCloudMask 1.0 to 4.0 and the 5 seeds of the 13-band cross-entropy networks. Each
    # goes to the Drive as soon as it is done: if the session ends, run the notebook again
    # and it goes on from what is missing.
    label_edges.run(
        cache, tables, store, RESULTS_DIR, DEVICE,
        fetch=lambda paths: drive_mirror.pull(relative(paths)),
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    edges = label_edges.load_sweeps(RESULTS_DIR)
    return (edges,)


@app.cell
def _(cloudsen12_sweeps, edges, label_edges, published):
    # With no pixel dropped the counts must be the saved ones. An error here means that
    # other weights, bands or patches were read: send the message before using anything below.
    check_table = label_edges.check_against_saved(edges, cloudsen12_sweeps, published)
    check_table
    return (check_table,)


@app.cell
def _(check_table, edges, label_edges):
    # What the bias changes in the two scores, in points, without the pixels within 1, 2 and
    # 5 pixels of an annotated edge. The main reading is 2 pixels (20 m on each side) with
    # the bias chosen on all pixels. No GPU; it takes about 4 minutes on two CPU cores.
    assert len(check_table)
    scores_table = label_edges.table_scores(edges)
    scores_table
    return (scores_table,)


@app.cell
def _(label_edges, scores_table):
    # In how many of the eight models the shadow score rises, the one of the mask falls, and
    # both happen at once. "supported": the 95% interval leaves out 0 and the test, adjusted
    # with Holm over the 16 of a width, is under 5%.
    verdict_table = label_edges.table_verdict(scores_table)
    verdict_table
    return (verdict_table,)


@app.cell
def _(check_table, edges, label_edges):
    # Where the bias acts: % of the clear pixels it makes the mask remove, and of the cloud
    # and shadow it recovers, that lie near an edge, beside the % of all pixels that do.
    assert len(check_table)
    where_table = label_edges.table_where(edges)
    where_table
    return (where_table,)


@app.cell
def _(FIGURES_DIR, label_edges, scores_table, show):
    # The change in the shadow score, with every pixel and without the edges.
    shadow_figure = label_edges.figure_change(scores_table, "shadow")
    show(shadow_figure, FIGURES_DIR, "label-edges-shadow", lambda _f: None)
    shadow_figure
    return (shadow_figure,)


@app.cell
def _(FIGURES_DIR, label_edges, scores_table, show):
    # The change in the score of the mask of cloud and shadow. If the squares stay below 0,
    # the contradiction does not come from the edges alone.
    mask_figure = label_edges.figure_change(scores_table, "mask")
    show(mask_figure, FIGURES_DIR, "label-edges-mask", lambda _f: None)
    mask_figure
    return (mask_figure,)


@app.cell
def _(
    RESULTS_DIR,
    check_table,
    drive_mirror,
    mask_figure,
    scores_table,
    shadow_figure,
    verdict_table,
    where_table,
):
    # Sends the tables and the figures to the shared folder.
    assert shadow_figure is not None and mask_figure is not None
    for _name, _table in (
        ("check", check_table), ("scores", scores_table), ("verdict", verdict_table),
        ("where", where_table),
    ):
        _table.to_csv(RESULTS_DIR / f"phase2-v2-label-edges-{_name}.csv")
    _report = drive_mirror.push_all()
    print(f"{len(_report.uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
