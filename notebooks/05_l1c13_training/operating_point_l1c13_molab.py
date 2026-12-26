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
    from cloudband.pipelines import l1c13_eval, operating_point
    from cloudband.pipelines.phase2_eval import show
    from cloudband.train.store import RunStore

    pd.set_option("display.precision", 2)
    return (
        DriveMirror,
        RunStore,
        client_config_from,
        drive_service,
        finish_sign_in,
        l1c13_eval,
        load_credentials,
        operating_point,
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
    # Only results/ comes down at first (saved sweeps and counts); the checkpoints of a
    # seed come just before it is swept. No training here: inference only.
    DRIVE_FOLDER = ("cloudband_treino",)
    TRAINING_DIR = WORK_DIR / "cloudband_treino"
    RESULTS_DIR = TRAINING_DIR / "results"
    FIGURES_DIR = RESULTS_DIR / "figures"

    session = start(PROJECT_DIR, require_accelerator=True)
    drive_mirror = DriveMirror(
        drive, TRAINING_DIR, drive_folder=DRIVE_FOLDER, wanted=l1c13_eval.restored_at_start
    )
    print(f"{drive_mirror.restore()} file(s) of results/ restored from {drive_mirror.where}")
    store = RunStore(
        results_dir=RESULTS_DIR,
        checkpoint_dir=TRAINING_DIR / "checkpoints",
        source_dir=PROJECT_DIR / "models",
    )
    return FIGURES_DIR, RESULTS_DIR, drive_mirror, store


@app.cell
def _(WORK_DIR, operating_point):
    # All 13 bands of the L1C validation (535) and test (975) patches, about 10 GB, copied
    # once to the session disk.
    tables = operating_point.load_tables()
    cache = operating_point.build_cache(WORK_DIR / "cloudband_test_cache", tables)
    return cache, tables


@app.cell
def _(RESULTS_DIR, cache, drive_mirror, operating_point, store, tables, torch):
    # The bias sweep of the 5 seeds of each loss, on validation and test. Each seed goes to
    # the Drive as soon as it is done: if the session ends, run the notebook again and it
    # goes on from the next seed.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def _relative(paths):
        return tuple(drive_mirror.relative(path) for path in paths)

    sweeps = operating_point.run(
        cache, tables, store, RESULTS_DIR, DEVICE,
        fetch=lambda paths: drive_mirror.pull(_relative(paths)),
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=_relative(paths)),
    )
    _gap = operating_point.check_against_counts(sweeps, RESULTS_DIR)
    print(f"{len(sweeps)} sweeps; without a bias they match the saved test counts ({_gap:.1e})")
    return (sweeps,)


@app.cell
def _(operating_point, sweeps):
    # Cross entropy moved to the shadow recall of Focal Tversky, the bias chosen on the
    # validation: if "cross entropy, moved" and "Focal Tversky" have the same precision,
    # the loss only moved the operating point.
    operating_point.table_matched_recall(sweeps)
    return


@app.cell
def _(operating_point, sweeps):
    # Every model as trained and at its best bias (chosen on the validation by median BOA
    # or by F1), read on the test.
    operating_point.table_best_bias(sweeps)
    return


@app.cell
def _(operating_point, sweeps):
    # Focal Tversky minus cross entropy, per network: as trained, and with cross entropy
    # moved to the same shadow recall. Points, with a 95% interval over ROIs and seeds.
    operating_point.table_loss_at_equal_recall(sweeps)
    return


@app.cell
def _(operating_point, sweeps):
    # OCM minus Swin with each loss: as trained, and both at 80% of shadow recall.
    operating_point.table_architecture_at_equal_recall(sweeps)
    return


@app.cell
def _(FIGURES_DIR, operating_point, show, sweeps):
    # Shadow precision against recall along the bias, test split, mean of the seeds; the
    # marker is the model as trained. Curves on top of each other: same separation.
    _figure = operating_point.figure_curves(sweeps)
    show(_figure, FIGURES_DIR, "operating-point-shadow", lambda _f: None)
    curves_figure = _figure
    curves_figure
    return (curves_figure,)


@app.cell
def _(RESULTS_DIR, curves_figure, drive_mirror, operating_point, sweeps):
    # Sends the tables and the figure to the shared folder.
    assert curves_figure
    for _name, _table in (
        ("matched-recall", operating_point.table_matched_recall(sweeps)),
        ("best-bias", operating_point.table_best_bias(sweeps)),
        ("loss-at-equal-recall", operating_point.table_loss_at_equal_recall(sweeps)),
        ("architecture-at-equal-recall", operating_point.table_architecture_at_equal_recall(sweeps)),
    ):
        _table.to_csv(RESULTS_DIR / f"phase2-v2-operating-point-{_name}.csv")
    _report = drive_mirror.push_all()
    print(f"{len(_report.uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
