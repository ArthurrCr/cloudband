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
    from cloudband.pipelines import l1c13_eval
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
        pd,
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
    # The shared folder of the training, read through the Drive API. Only results/
    # (without the epoch states) comes down at first: the counts of the R-G-NIR models
    # and of the OmniCloudMask library versions, and the manifests of the finished runs. Then only
    # the checkpoints of the seeds not scored yet. What this notebook writes goes back
    # in the last cell.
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
    _needed = l1c13_eval.checkpoints_to_fetch(store, RESULTS_DIR)
    drive_mirror.pull(tuple(drive_mirror.relative(_path) for _path in _needed))
    print(f"{len(_needed)} checkpoint(s) still to score downloaded")
    return FIGURES_DIR, RESULTS_DIR, drive_mirror, session, store


@app.cell
def _(WORK_DIR, l1c13_eval):
    # All 13 bands of the 975 L1C test patches, about 7 GB, copied once to the session disk.
    import shutil

    test_table = l1c13_eval.load_test_table()
    _free = shutil.disk_usage(WORK_DIR).free
    print(f"L1C test: {len(test_table)} patches; {_free / 1e9:.0f} GB free on the disk")
    cache = l1c13_eval.build_test_cache(WORK_DIR / "cloudband_test_cache", test_table)
    return cache, test_table


@app.cell
def _(RESULTS_DIR, cache, l1c13_eval, store, test_table, torch):
    # Counts: the 13-band seeds, with cross entropy and with Focal Tversky (l1c13-ft, once
    # its five seeds are trained), are scored here or read back if already saved; the
    # R-G-NIR seeds and the OmniCloudMask library versions come from phase 2.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    counts = l1c13_eval.score_trained(cache, test_table, store, RESULTS_DIR, DEVICE)
    rgn = l1c13_eval.load_rgn_counts(RESULTS_DIR, sorted(counts))
    published = l1c13_eval.load_published(RESULTS_DIR)
    ft = l1c13_eval.score_loss_experiment(cache, test_table, store, RESULTS_DIR, DEVICE)
    combined = l1c13_eval.combine(counts, rgn, published, ft)
    report = l1c13_eval.build_report(combined)
    _saved = l1c13_eval.save_report(report, RESULTS_DIR)
    print(f"seeds: {sorted(counts)}; {len(_saved)} tables saved to {RESULTS_DIR}")
    return DEVICE, combined, report


@app.cell
def _(l1c13_eval, report):
    # Median BOA per patch (%) of every model: the five seeds, their mean and SD.
    l1c13_eval.table_all_models(report)
    return


@app.cell
def _(l1c13_eval, report):
    # The comparison of the experiment: OCM (and each backbone) minus Swin, both at 13
    # bands, per ROI, in BOA points, with the 95% interval and the Holm-adjusted p-value.
    l1c13_eval.table_ocm_vs_swin(report)
    return


@app.cell
def _(l1c13_eval, report):
    # 13 bands minus R-G-NIR, per architecture, per ROI, in BOA points. Informative only:
    # the R-G-NIR models also trained on L2A, with the old crop (LIMITATIONS L2).
    l1c13_eval.table_bands(report)
    return


@app.cell
def _(l1c13_eval, report):
    # The loss experiment (D21): each network with Focal Tversky minus the same network
    # with cross entropy, then OCM minus Swin both with Focal Tversky, per ROI, in BOA
    # points. Fails until the five seeds of l1c13-ft are trained and scored.
    l1c13_eval.table_loss(report)
    return


@app.cell
def _(l1c13_eval, report):
    # OCM and Swin at 13 bands minus each OmniCloudMask library version, per ROI.
    l1c13_eval.table_vs_published(report)
    return


@app.cell
def _(FIGURES_DIR, l1c13_eval, report, show):
    # Where every model stands, per experiment: OmniCloudMask library versions, R-G-NIR,
    # 13 bands.
    _figure = l1c13_eval.figure_all_models(report)
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("all-models"), lambda _f: None)
    _figure
    return


@app.cell
def _(combined, l1c13_eval):
    # Median BOA per patch (%) by share of the class in the patch, with the patch count.
    l1c13_eval.table_by_share(combined)
    return


@app.cell
def _(FIGURES_DIR, combined, l1c13_eval, show):
    # clear: BOA by share of clear pixels, the OmniCloudMask library versions 1.0 to 4.0, each
    # architecture at R-G-NIR and at 13 bands, and with Focal Tversky once scored.
    _figure = l1c13_eval.figure_by_share(combined, "clear")
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("by-share-clear"), lambda _f: None)
    _figure
    return


@app.cell
def _(FIGURES_DIR, combined, l1c13_eval, show):
    # cloud: BOA by share of cloud (thick + thin) pixels, same models.
    _figure = l1c13_eval.figure_by_share(combined, "cloud")
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("by-share-cloud"), lambda _f: None)
    _figure
    return


@app.cell
def _(FIGURES_DIR, combined, l1c13_eval, show):
    # shadow: BOA by share of cloud shadow pixels, same models.
    _figure = l1c13_eval.figure_by_share(combined, "shadow")
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("by-share-shadow"), lambda _f: None)
    _figure
    return


@app.cell
def _(combined, l1c13_eval):
    # Lower tail of the BOA per patch (%): P50 is the median of the tables above; P25,
    # P10, P5 and the minimum show how badly the worst patches go, "% < 90" and "% < 80"
    # how often. Mean over the seeds.
    l1c13_eval.table_tails(combined)
    return


@app.cell
def _(FIGURES_DIR, combined, l1c13_eval, show):
    # clear: cumulative distribution of the BOA per patch (clear). The lower
    # left is the tail: the curve further right and lower fails less.
    _figure = l1c13_eval.figure_tails(combined, "clear")
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("tail-clear"), lambda _f: None)
    _figure
    return


@app.cell
def _(FIGURES_DIR, combined, l1c13_eval, show):
    # cloud: cumulative distribution of the BOA per patch (cloud (thick + thin)), same models.
    _figure = l1c13_eval.figure_tails(combined, "cloud")
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("tail-cloud"), lambda _f: None)
    _figure
    return


@app.cell
def _(FIGURES_DIR, combined, l1c13_eval, show):
    # shadow: cumulative distribution of the BOA per patch (cloud shadow), same models.
    _figure = l1c13_eval.figure_tails(combined, "shadow")
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("tail-shadow"), lambda _f: None)
    _figure
    return


@app.cell
def _(combined, l1c13_eval):
    # Recall (100 - omission error), precision (100 - commission error), F1 and IoU of
    # each class over the whole split; F1 and IoU per patch (median); "% missed": the
    # patches where the model predicts none of the class (BOA of exactly 50 %).
    l1c13_eval.table_class_metrics(combined)
    return


@app.cell
def _(FIGURES_DIR, combined, l1c13_eval, show):
    # Recall against precision of each class: which models trade one for the other.
    _figure = l1c13_eval.figure_precision_recall(combined)
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("precision-recall"), lambda _f: None)
    precision_recall_figure = _figure
    precision_recall_figure
    return (precision_recall_figure,)


@app.cell
def _(combined, l1c13_eval):
    # False alarms: on the patches without a class (left out of its BOA), how often and
    # how much of it each model invents.
    l1c13_eval.table_false_alarms(combined)
    return


@app.cell
def _(combined, l1c13_eval):
    # One seed per model instead of five: how often the winner of the median BOA changes.
    l1c13_eval.table_seed_flips(combined)
    return


@app.cell
def _(combined, l1c13_eval):
    # Do the metrics rank the networks alike in shadow? Kendall's tau: 1 the same order,
    # 0 no relation, -1 the opposite order.
    l1c13_eval.table_metric_agreement(combined, "shadow")
    return


@app.cell
def _(combined, l1c13_eval):
    # OCM minus Swin with each loss and how much the loss changes it, per ROI, in BOA
    # points; the second interval also resamples the seeds. Needs l1c13-ft scored.
    l1c13_eval.table_loss_by_architecture(combined)
    return


@app.cell
def _(DEVICE, combined, drive_mirror, l1c13_eval, store):
    # Gallery models: OCM (ensemble) and Swin at 13 bands, seed 0, and the same two with
    # Focal Tversky once that experiment is scored. Only their checkpoints are downloaded.
    _paths = l1c13_eval.gallery_checkpoints(store, combined)
    drive_mirror.pull(tuple(drive_mirror.relative(_path) for _path in _paths))
    predictors = l1c13_eval.gallery_predictors(store, DEVICE, combined)
    return (predictors,)


@app.cell
def _(FIGURES_DIR, cache, combined, l1c13_eval, predictors, show, test_table):
    # The 6 patches where the focus model (OCM with Focal Tversky once scored, otherwise
    # OCM) does worst in shadow (mean BOA over its seeds): picture, annotation and the
    # prediction of each model.
    _focus = l1c13_eval.gallery_focus(combined)
    _scenes = l1c13_eval.worst_patches(combined, _focus, "shadow")
    _figure = l1c13_eval.figure_gallery(
        cache, test_table, combined, predictors, "shadow", _scenes,
        f"shadow: the patches where {l1c13_eval.LABELS[_focus]} does worst",
    )
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("gallery-worst-shadow"), lambda _f: None)
    gallery_worst_shadow = _figure
    gallery_worst_shadow
    return (gallery_worst_shadow,)


@app.cell
def _(FIGURES_DIR, cache, combined, l1c13_eval, predictors, show, test_table):
    # The 6 patches where the focus model (OCM with Focal Tversky once scored, otherwise
    # OCM) does worst in cloud (mean BOA over its seeds): picture, annotation and the
    # prediction of each model.
    _focus = l1c13_eval.gallery_focus(combined)
    _scenes = l1c13_eval.worst_patches(combined, _focus, "cloud")
    _figure = l1c13_eval.figure_gallery(
        cache, test_table, combined, predictors, "cloud", _scenes,
        f"cloud: the patches where {l1c13_eval.LABELS[_focus]} does worst",
    )
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("gallery-worst-cloud"), lambda _f: None)
    gallery_worst_cloud = _figure
    gallery_worst_cloud
    return (gallery_worst_cloud,)


@app.cell
def _(FIGURES_DIR, cache, combined, l1c13_eval, predictors, show, test_table):
    # The 6 patches where the focus model (OCM with Focal Tversky once scored, otherwise
    # OCM) does worst in clear (mean BOA over its seeds): picture, annotation and the
    # prediction of each model.
    _focus = l1c13_eval.gallery_focus(combined)
    _scenes = l1c13_eval.worst_patches(combined, _focus, "clear")
    _figure = l1c13_eval.figure_gallery(
        cache, test_table, combined, predictors, "clear", _scenes,
        f"clear: the patches where {l1c13_eval.LABELS[_focus]} does worst",
    )
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("gallery-worst-clear"), lambda _f: None)
    gallery_worst_clear = _figure
    gallery_worst_clear
    return (gallery_worst_clear,)


@app.cell
def _(FIGURES_DIR, cache, combined, l1c13_eval, predictors, show, test_table):
    # The 6 patches hardest in shadow for all the gallery models (mean BOA over the seeds):
    # picture, annotation and the prediction of each model.
    _scenes = l1c13_eval.hardest_patches(combined, "shadow")
    _figure = l1c13_eval.figure_gallery(
        cache, test_table, combined, predictors, "shadow", _scenes,
        "shadow: the patches hardest for all the gallery models",
    )
    show(_figure, FIGURES_DIR, l1c13_eval.figure_name("gallery-hardest-shadow"), lambda _f: None)
    gallery_hardest_shadow = _figure
    gallery_hardest_shadow
    return (gallery_hardest_shadow,)


@app.cell
def _(
    combined,
    drive_mirror,
    gallery_hardest_shadow,
    gallery_worst_clear,
    gallery_worst_cloud,
    gallery_worst_shadow,
    precision_recall_figure,
    report,
):
    # Sends the counts, tables and figures this notebook wrote to the shared folder.
    # It takes the last figures as inputs, so it always runs after them.
    assert combined and report
    assert gallery_worst_shadow and gallery_worst_cloud and gallery_worst_clear
    assert gallery_hardest_shadow and precision_recall_figure
    _report = drive_mirror.push_all()
    print(f"{len(_report.uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
