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
    from cloudband.pipelines import kappaset, l1c13_eval, scenes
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
        load_credentials,
        pd,
        scenes,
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
    # The real scenes of article 1 (E24), inference only, on three patches. results/ comes
    # from the Drive with the sweeps of operating_point_l1c13_molab.py and boa_price_molab.py.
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
    return FIGURES_DIR, RESULTS_DIR, drive_mirror, store


@app.cell
def _(PROJECT_DIR, RESULTS_DIR, kappaset, pd, scenes):
    # The rule of E24, applied to the saved counts. It was written before any picture was
    # seen, and its answer is in the repository: the two must agree.
    cloudsen12_sweeps = kappaset.cloudsen12_sweeps(RESULTS_DIR)
    published = scenes.published_sweeps(RESULTS_DIR)
    changes = scenes.patch_changes(cloudsen12_sweeps, published)
    picked = scenes.choose(scenes.ranked(changes))
    _registered = pd.read_csv(PROJECT_DIR / "docs/results/scene-chosen.csv")
    assert list(picked["scene"]) == list(_registered["scene"]), "other scenes were chosen"
    expected = scenes.table_expected(cloudsen12_sweeps, published, picked)
    picked
    return expected, picked


@app.cell
def _(drive_mirror, scenes, store, torch):
    # OCM of seed 0 (its checkpoints come from the Drive) and OmniCloudMask 4.0 (its weights
    # come from the library). Three patches: the CPU is enough.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    drive_mirror.pull(tuple(drive_mirror.relative(path) for path in scenes.checkpoints(store)))
    scores = scenes.load_scores(store, DEVICE)
    print(f"models ready on {DEVICE}")
    return (scores,)


@app.cell
def _(expected, l1c13_eval, picked, scenes, scores):
    # Reads each scene and runs both models. An error about pixels "counted otherwise" means
    # that other weights, bands or patches were read: send the message before going on.
    arrays = scenes.collect(
        picked, expected, scenes.reader(l1c13_eval.load_test_table()), scores
    )
    print(f"largest gap to the saved counts: {arrays['gap'].max():.4%} of a patch")
    return (arrays,)


@app.cell
def _(arrays, picked, scenes):
    # The two scores of each scene, in %, and what the constant changed, in % of the patch.
    scenes_table = scenes.table_scenes(arrays, picked)
    scenes_table
    return (scenes_table,)


@app.cell
def _(arrays, picked, scenes):
    # The figure of the article: OCM trained here, seed 0.
    ours_figure = scenes.figure(arrays, picked, scenes.OURS)
    ours_figure
    return (ours_figure,)


@app.cell
def _(arrays, picked, scenes):
    # The same scenes with OmniCloudMask 4.0, for the supplement.
    published_figure = scenes.figure(arrays, picked, scenes.PUBLISHED)
    published_figure
    return (published_figure,)


@app.cell
def _(
    FIGURES_DIR,
    RESULTS_DIR,
    arrays,
    drive_mirror,
    ours_figure,
    published_figure,
    scenes,
    scenes_table,
):
    # Sends the pictures, the maps, the table and the figures to the shared folder.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ours_figure.savefig(FIGURES_DIR / "scenes-ocm.pdf", dpi=600)
    published_figure.savefig(FIGURES_DIR / "scenes-omnicloudmask-4.pdf", dpi=600)
    scenes_table.to_csv(RESULTS_DIR / "phase2-v2-scenes.csv")
    scenes.save(arrays, RESULTS_DIR / "phase2-v2-scenes.npz")
    _report = drive_mirror.push_all()
    print(f"{len(_report.uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
