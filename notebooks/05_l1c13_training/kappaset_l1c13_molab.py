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

    from cloudband.molab.drive_sync import (
        DriveMirror,
        client_config_from,
        drive_service,
        finish_sign_in,
        load_credentials,
        start_sign_in,
    )
    from cloudband.acquisition.remote_zip import content_length, range_fetcher
    from cloudband.datasets import cloudsen12
    from cloudband.datasets import kappaset as kappaset_files
    from cloudband.pipelines import kappaset, l1c13_eval
    from cloudband.pipelines.phase2_eval import show
    from cloudband.train.store import RunStore

    pd.set_option("display.precision", 2)
    return (
        DriveMirror,
        RunStore,
        client_config_from,
        cloudsen12,
        content_length,
        drive_service,
        finish_sign_in,
        kappaset,
        kappaset_files,
        l1c13_eval,
        load_credentials,
        range_fetcher,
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
    kappaset,
    l1c13_eval,
    start,
):
    # External validation on KappaSet (Zenodo 7100327, CC BY 4.0): inference only. What is
    # saved goes to cloudband_treino/kappaset on the Drive; results/ brings the CloudSEN12+
    # sweeps of operating_point_l1c13_molab.py.
    DRIVE_FOLDER = ("cloudband_treino",)
    TRAINING_DIR = WORK_DIR / "cloudband_treino"
    RESULTS_DIR = TRAINING_DIR / "results"
    KAPPASET_DIR = TRAINING_DIR / kappaset.FOLDER
    FIGURES_DIR = RESULTS_DIR / "figures"

    session = start(PROJECT_DIR)
    drive_mirror = DriveMirror(
        drive, TRAINING_DIR, drive_folder=DRIVE_FOLDER,
        mirrored=("results", "checkpoints", kappaset.FOLDER),
        wanted=lambda path: l1c13_eval.restored_at_start(path)
        or path.startswith(f"{kappaset.FOLDER}/"),
    )
    print(f"{drive_mirror.restore()} file(s) restored from {drive_mirror.where}")
    store = RunStore(
        results_dir=RESULTS_DIR,
        checkpoint_dir=TRAINING_DIR / "checkpoints",
        source_dir=PROJECT_DIR / "models",
    )

    def relative(paths):
        return tuple(drive_mirror.relative(path) for path in paths)

    return FIGURES_DIR, KAPPASET_DIR, RESULTS_DIR, drive_mirror, relative, store


@app.cell
def _(RESULTS_DIR, kappaset):
    # The CloudSEN12+ sweeps, read first: without them the tables below cannot be made.
    cloudsen12_sweeps = kappaset.cloudsen12_sweeps(RESULTS_DIR)
    print(f"{len(cloudsen12_sweeps)} CloudSEN12+ sweeps found")
    return (cloudsen12_sweeps,)


@app.cell
def _(
    KAPPASET_DIR,
    cloudsen12,
    content_length,
    drive_mirror,
    kappaset,
    kappaset_files,
    range_fetcher,
):
    # The list of files of the 56 GB archive, read from its end, and the products it shares
    # with the CloudSEN12+ training and validation splits, which are left out below.
    fetch = range_fetcher(kappaset_files.URL)
    tiles = kappaset.listing(KAPPASET_DIR, fetch, content_length(kappaset_files.URL))
    drive_mirror.push_all()
    development = kappaset.development_products(cloudsen12.load_remote(cloudsen12.REMOTE_L1C))
    listing_table = kappaset.table_listing(tiles, development).to_frame()
    print("first files:", *[tile.path for tile in tiles[:3]], sep="\n  ")
    if listing_table.loc["products named in the files", "KappaSet"] == 0:
        print("The files do not name their product: the overlap with CloudSEN12+ is NOT checked.")
    listing_table
    return development, fetch, listing_table, tiles


@app.cell
def _(fetch, kappaset_files, tiles):
    # A few sub-tiles, to see that bands and labels are what the README says. An error here
    # stops the notebook before the long run.
    checked_tiles = kappaset_files.check_tiles(fetch, tiles)
    checked_tiles
    return (checked_tiles,)


@app.cell
def _(
    KAPPASET_DIR,
    checked_tiles,
    drive_mirror,
    fetch,
    kappaset,
    kappaset_files,
    relative,
    store,
    tiles,
    torch,
):
    # The 30 networks on every sub-tile, read from Zenodo as they are needed. Each shard of
    # 128 goes to the Drive as soon as it is done: if the session ends, run the notebook
    # again and it goes on from the next shard. The first shard stops the run if the models
    # do not even find clouds. With every shard saved, nothing here needs the GPU.
    assert len(checked_tiles)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def _load():
        if DEVICE == "cpu":
            raise RuntimeError("shards are left to score: turn the GPU on and run again")
        drive_mirror.pull(relative(kappaset.checkpoint_paths(store)))
        return kappaset.load_all(store, DEVICE)

    kappaset.score(
        tiles, KAPPASET_DIR,
        read=lambda block: kappaset_files.read_tiles(fetch, block),
        load=_load,
        device=DEVICE,
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    scored = True
    return (scored,)


@app.cell
def _(KAPPASET_DIR, development, kappaset, scored, tiles):
    assert scored
    external = kappaset.load(tiles, KAPPASET_DIR, development)
    classes_table = kappaset.table_classes(external)
    classes_table
    return classes_table, external


@app.cell
def _(external, kappaset):
    # Every model as trained, shadow and cloud: mean and standard deviation of the 5 seeds.
    trained_table = kappaset.table_as_trained(external)
    trained_table
    return (trained_table,)


@app.cell
def _(cloudsen12_sweeps, external, kappaset):
    # Shadow at the biases chosen on the CloudSEN12+ validation. Question 1: does the one
    # chosen by median BOA raise median BOA here while precision and F1 fall? Question 2:
    # how far is it from the best that any bias reaches here ("on KappaSet")?
    transfer_table = kappaset.table_bias_transfer(external, cloudsen12_sweeps)
    transfer_table
    return (transfer_table,)


@app.cell
def _(external, kappaset):
    # Focal Tversky minus cross entropy: as trained, and at the same shadow recall. Points,
    # with a 95% interval over products and seeds.
    loss_table = kappaset.table_loss_at_equal_recall(external)
    loss_table
    return (loss_table,)


@app.cell
def _(external, kappaset):
    # OCM minus Swin with each loss: as trained, and both at 80% of shadow recall. Read the
    # recall row first: a model that cannot reach 80% stays at its closest point.
    architecture_table = kappaset.table_architecture_at_equal_recall(external)
    architecture_table
    return (architecture_table,)


@app.cell
def _(FIGURES_DIR, external, kappaset, show):
    # Shadow precision against recall along the bias on KappaSet, mean of the seeds; the
    # marker is the model as trained.
    curves_figure = kappaset.figure_curves(external)
    show(curves_figure, FIGURES_DIR, "kappaset-operating-point-shadow", lambda _f: None)
    curves_figure
    return (curves_figure,)


@app.cell
def _(FIGURES_DIR, cloudsen12_sweeps, external, kappaset, show):
    # The OCM ensemble trained with cross entropy: median BOA, F1 and precision of the shadow
    # along the bias, on the CloudSEN12+ test split and on KappaSet.
    bias_figure = kappaset.figure_bias(external, cloudsen12_sweeps)
    show(bias_figure, FIGURES_DIR, "kappaset-bias-ocm", lambda _f: None)
    bias_figure
    return (bias_figure,)


@app.cell
def _(
    RESULTS_DIR,
    architecture_table,
    bias_figure,
    checked_tiles,
    classes_table,
    curves_figure,
    drive_mirror,
    listing_table,
    loss_table,
    trained_table,
    transfer_table,
):
    # Sends the tables and the figures to the shared folder.
    assert curves_figure and bias_figure
    for _name, _table in (
        ("listing", listing_table),
        ("checked-tiles", checked_tiles),
        ("classes", classes_table),
        ("as-trained", trained_table),
        ("bias-transfer", transfer_table),
        ("loss-at-equal-recall", loss_table),
        ("architecture-at-equal-recall", architecture_table),
    ):
        _table.to_csv(RESULTS_DIR / f"phase2-v2-kappaset-{_name}.csv")
    _report = drive_mirror.push_all()
    print(f"{len(_report.uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
