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

    from cloudband.acquisition.remote_zip import content_length, range_fetcher
    from cloudband.datasets import cloudsen12
    from cloudband.datasets import kappaset as kappaset_files
    from cloudband.molab.drive_sync import (
        DriveMirror,
        DriveRunStore,
        client_config_from,
        drive_service,
        finish_sign_in,
        load_credentials,
        start_sign_in,
    )
    from cloudband.pipelines import (
        boa_price,
        double_epochs,
        kappaset,
        operating_point,
        training_overlap,
    )
    from cloudband.pipelines.phase2_eval import show
    from cloudband.train.experiments import load_tables

    pd.set_option("display.precision", 2)
    return (
        DriveMirror,
        DriveRunStore,
        boa_price,
        client_config_from,
        cloudsen12,
        content_length,
        double_epochs,
        drive_service,
        finish_sign_in,
        kappaset,
        kappaset_files,
        load_credentials,
        load_tables,
        operating_point,
        range_fetcher,
        show,
        start,
        start_sign_in,
        torch,
        training_overlap,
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
def _(mo):
    hf_token_box = mo.ui.text(
        kind="password",
        label="Hugging Face token, type Read (optional: a larger download quota)",
        full_width=True,
    )
    hf_token_box
    return (hf_token_box,)


@app.cell
def _(hf_token_box, os):
    import requests

    _token = hf_token_box.value.strip() or os.environ.get("HF_TOKEN", "").strip()
    os.environ.pop("HF_TOKEN", None)
    if _token:
        _reply = requests.get(
            "https://huggingface.co/api/whoami-v2",
            headers={"Authorization": f"Bearer {_token}"},
            timeout=30,
        )
        if _reply.status_code == 200:
            os.environ["HF_TOKEN"] = _token
            print(f"token accepted for the account {_reply.json().get('name', '?')}")
        else:
            print(f"token refused (HTTP {_reply.status_code}); going on without it")
    else:
        print("no token: requests use the shared anonymous quota")
    hf_checked = True
    return (hf_checked,)


@app.cell
def _(
    DriveMirror,
    DriveRunStore,
    PROJECT_DIR,
    WORK_DIR,
    double_epochs,
    drive,
    hf_checked,
    kappaset,
    start,
):
    # Items 1 and 2 of the article plan. First, without a GPU: do the published OmniCloudMask
    # weights share ground or images with our test split? Then six runs with twice the epochs,
    # and the conclusions of the article read again with them.
    assert hf_checked
    TRAINING_DIR = WORK_DIR / "cloudband_treino"
    RESULTS_DIR = TRAINING_DIR / "results"
    KAPPASET_DIR = TRAINING_DIR / kappaset.FOLDER
    FIGURES_DIR = RESULTS_DIR / "figures"

    session = start(PROJECT_DIR)
    drive_mirror = DriveMirror(
        drive, TRAINING_DIR, drive_folder=("cloudband_treino",),
        mirrored=("results", "checkpoints", kappaset.FOLDER),
        wanted=lambda path: double_epochs.restored_at_start(path)
        or path == f"{kappaset.FOLDER}/listing.csv",
    )
    print(f"{drive_mirror.restore()} file(s) restored from {drive_mirror.where}")
    drive_mirror.start_background(interval_seconds=300)
    store = DriveRunStore(
        results_dir=RESULTS_DIR,
        checkpoint_dir=TRAINING_DIR / "checkpoints",
        source_dir=PROJECT_DIR / "models",
        mirror=drive_mirror,
    )

    def relative(paths):
        return tuple(drive_mirror.relative(path) for path in paths)

    def send_table(table, name):
        path = RESULTS_DIR / f"phase2-v2-{name}.csv"
        table.to_csv(path)
        drive_mirror.push(settle_seconds=0, relative_paths=relative([path]))

    return (
        FIGURES_DIR,
        KAPPASET_DIR,
        RESULTS_DIR,
        drive_mirror,
        relative,
        send_table,
        store,
    )


@app.cell
def _(
    KAPPASET_DIR,
    cloudsen12,
    content_length,
    kappaset,
    kappaset_files,
    range_fetcher,
    send_table,
    training_overlap,
):
    # Test patches (975) that share a place, an image or a 110 km square of the Sentinel-2
    # grid with the data that OmniCloudMask 3.0 and 4.0 added. "expected" is the size of the
    # source in the authors' card: if it differs, another set was read.
    _index = cloudsen12.load_remote(cloudsen12.REMOTE_L1C)
    _others = training_overlap.sources(_index)
    _tiles = kappaset.listing(
        KAPPASET_DIR, range_fetcher(kappaset_files.URL), content_length(kappaset_files.URL)
    )
    marked = training_overlap.marks(cloudsen12.select(_index, split="test"), _others, _tiles)
    overlap_table = training_overlap.table_marks(marked, _others)
    send_table(overlap_table, "training-overlap")
    overlap_table
    return marked, overlap_table


@app.cell
def _(RESULTS_DIR, boa_price, marked, send_table, training_overlap):
    # The published versions compared again without the marked patches. The conclusion holds if
    # 3.0 - 2.0 keeps its gain of precision at 80% of recall. The sweeps come from
    # boa_price_molab.py; nothing is run here.
    versions_table = training_overlap.table_versions_without(
        boa_price.run_published(None, None, RESULTS_DIR, "cpu"), marked
    )
    send_table(versions_table, "training-overlap-versions")
    versions_table
    return (versions_table,)


@app.cell
def _(WORK_DIR, cloudsen12, double_epochs, load_tables, operating_point, store, torch):
    # The training patches (about 60 GB) are copied to the session disk only if there is a
    # run left to train.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    runs_left = double_epochs.pending_runs(store)
    print(f"{len(runs_left)} of 6 run(s) left to train")
    if runs_left and DEVICE == "cpu":
        raise RuntimeError("runs are left to train: turn the GPU on and run again")
    pairs = None
    if runs_left:
        print("same versions as the short runs:", double_epochs.check_versions(store))
        _by_level = load_tables(operating_point.EXPERIMENT, cloudsen12)
        _tables = {split: levels["L1C"] for split, levels in _by_level.items()}
        _cache = double_epochs.build_training_cache(WORK_DIR, _tables)
        pairs = double_epochs.networks(*double_epochs.build_loaders(store, _cache, _tables))
    return DEVICE, pairs


@app.cell
def _(double_epochs, drive_mirror, pairs, store):
    # Cross entropy first (the two OCM networks and Swin), then Focal Tversky. Every epoch is
    # saved: if the session ends, run the notebook again and it goes on from that epoch. A
    # second session takes the runs that this one is not training.
    # BREAK_LOCKS: True only when a run is "busy" and the session that held it is gone.
    BREAK_LOCKS = False
    if pairs:
        try:
            print(double_epochs.train(pairs, store, break_locks=BREAK_LOCKS))
        finally:
            drive_mirror.push_all()
    still_left = double_epochs.pending_runs(store)
    print("every run is trained" if not still_left else f"still to finish: {still_left}")
    return (still_left,)


@app.cell
def _(double_epochs, mo, send_table, still_left, store):
    # Seed 0 with each budget: the epoch kept and its validation loss. "kept in the last 3"
    # means that the loss was still falling when training stopped.
    mo.stop(bool(still_left), "Waiting for the runs above. Run the notebook again to go on.")
    convergence_table = double_epochs.table_convergence(store)
    send_table(convergence_table, "double-epochs-convergence")
    convergence_table
    return (convergence_table,)


@app.cell
def _(FIGURES_DIR, convergence_table, double_epochs, show, store):
    # Validation loss by epoch, 30 against 60 epochs.
    assert len(convergence_table)
    convergence_figure = double_epochs.figure_convergence(store)
    show(convergence_figure, FIGURES_DIR, "double-epochs-convergence", lambda _f: None)
    convergence_figure
    return (convergence_figure,)


@app.cell
def _(
    DEVICE,
    RESULTS_DIR,
    WORK_DIR,
    convergence_table,
    double_epochs,
    drive_mirror,
    kappaset,
    operating_point,
    relative,
    store,
):
    # The long runs on the validation and test patches, at every bias of the shadow score.
    assert len(convergence_table)
    _tables, _cache = None, None
    if double_epochs.pending_sweeps(RESULTS_DIR):
        if DEVICE == "cpu":
            raise RuntimeError("the runs are left to score: turn the GPU on and run again")
        _tables = operating_point.load_tables()
        _cache = operating_point.build_cache(WORK_DIR / "cloudband_test_cache", _tables)
    long_sweeps = operating_point.run(
        _cache, _tables, store, RESULTS_DIR, DEVICE,
        fetch=lambda paths: drive_mirror.pull(relative(paths)),
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
        experiments=double_epochs.DOUBLED,
    )
    budgets = double_epochs.by_budget(kappaset.cloudsen12_sweeps(RESULTS_DIR), long_sweeps)
    return (budgets,)


@app.cell
def _(budgets, double_epochs, send_table):
    # Shadow on the test, as trained and with the bias of best median BOA.
    bias_table = double_epochs.table_bias(budgets)
    send_table(bias_table, "double-epochs-bias")
    bias_table
    return (bias_table,)


@app.cell
def _(budgets, double_epochs, send_table):
    # Focal Tversky minus cross entropy, as trained and at the same shadow recall.
    loss_table = double_epochs.table_loss(budgets)
    send_table(loss_table, "double-epochs-loss")
    loss_table
    return (loss_table,)


@app.cell
def _(budgets, double_epochs, send_table):
    # OCM minus Swin, as trained and at 80% of shadow recall.
    architecture_table = double_epochs.table_architecture(budgets)
    send_table(architecture_table, "double-epochs-architecture")
    architecture_table
    return (architecture_table,)


@app.cell
def _(architecture_table, bias_table, double_epochs, loss_table, send_table):
    # The numbers that the article leans on, with 30 and with 60 epochs. Compare the two
    # columns of seed 0; the last one is the article's.
    verdict_table = double_epochs.table_verdict(loss_table, architecture_table, bias_table)
    send_table(verdict_table, "double-epochs-verdict")
    verdict_table
    return (verdict_table,)


@app.cell
def _(convergence_figure, drive_mirror, overlap_table, verdict_table, versions_table):
    # Sends what is left, the figure included, to the shared folder.
    assert convergence_figure and all(map(len, (overlap_table, verdict_table, versions_table)))
    _report = drive_mirror.push_all()
    print(f"{len(_report.uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
