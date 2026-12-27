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
        boa_price,
        kappaset,
        l1c13_eval,
        operating_point,
        significance,
    )
    from cloudband.pipelines.phase2_eval import show
    from cloudband.train.store import RunStore

    pd.set_option("display.precision", 2)
    ocm.check_version()
    return (
        DriveMirror,
        RunStore,
        boa_price,
        client_config_from,
        cloudsen12,
        content_length,
        drive_service,
        finish_sign_in,
        kappaset,
        kappaset_files,
        l1c13_eval,
        load_credentials,
        operating_point,
        range_fetcher,
        show,
        significance,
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
    # Item 1 of the article plan, inference only. results/ and kappaset/ come from the Drive
    # with what operating_point_l1c13_molab.py and kappaset_l1c13_molab.py saved there.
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
    # The shadow sweeps of the 13-band models on CloudSEN12+, saved by
    # operating_point_l1c13_molab.py. Read first: without them the tables cannot be made.
    cloudsen12_sweeps = kappaset.cloudsen12_sweeps(RESULTS_DIR)
    print(f"{len(cloudsen12_sweeps)} CloudSEN12+ sweeps found")
    return (cloudsen12_sweeps,)


@app.cell
def _(
    KAPPASET_DIR,
    cloudsen12,
    content_length,
    kappaset,
    kappaset_files,
    range_fetcher,
):
    # The KappaSet sweeps, saved by kappaset_l1c13_molab.py; nothing is scored again there.
    # "near" are the products on ground that CloudSEN12+ also has in training or validation.
    tiles = kappaset.listing(
        KAPPASET_DIR, range_fetcher(kappaset_files.URL), content_length(kappaset_files.URL)
    )
    development = kappaset.development_products(cloudsen12.load_remote(cloudsen12.REMOTE_L1C))
    near = kappaset.neighbour_products(tiles, development)
    external = kappaset.load(tiles, KAPPASET_DIR, development)
    print(f"{len(external.products)} sub-tiles of {len(set(external.products))} products")
    return development, external, near, tiles


@app.cell
def _(RESULTS_DIR, WORK_DIR, boa_price, operating_point, torch):
    # The patches (all 13 bands of the validation and test splits, about 10 GB) are copied
    # to the session disk only if there is a sweep left to make.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    pending = boa_price.pending(RESULTS_DIR)
    print(f"{len(pending)} sweep(s) left to make")
    if pending and DEVICE == "cpu":
        raise RuntimeError("sweeps are left to make: turn the GPU on and run again")
    tables, cache = None, None
    if pending:
        tables = operating_point.load_tables()
        cache = operating_point.build_cache(WORK_DIR / "cloudband_test_cache", tables)
    return DEVICE, cache, tables


@app.cell
def _(DEVICE, RESULTS_DIR, boa_price, cache, drive_mirror, relative, tables):
    # OmniCloudMask 1.0 to 4.0: a bias on the shadow score, on validation and test. Each
    # version and split goes to the Drive as soon as it is done: if the session ends, run
    # the notebook again and it goes on from what is missing.
    published = boa_price.run_published(
        cache, tables, RESULTS_DIR, DEVICE,
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    return (published,)


@app.cell
def _(DEVICE, RESULTS_DIR, boa_price, cache, drive_mirror, relative, store, tables):
    # The 13-band cross-entropy models: a bias on the cloud score, 5 seeds.
    cloud_sweeps = boa_price.run_cloud(
        cache, tables, store, RESULTS_DIR, DEVICE,
        fetch=lambda paths: drive_mirror.pull(relative(paths)),
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    return (cloud_sweeps,)


@app.cell
def _(RESULTS_DIR, boa_price, cloud_sweeps, published):
    # Without a bias the sweeps must count what the evaluation has saved. An error here means
    # that other weights, bands or patches were read: send the message before using anything
    # below.
    gaps_table = boa_price.check_against_counts(published, cloud_sweeps, RESULTS_DIR).to_frame()
    gaps_table
    return (gaps_table,)


@app.cell
def _(boa_price, gaps_table, published):
    # Published versions in shadow, on the test: as published, and at the bias chosen on the
    # validation by median BOA or by F1. Does median BOA rise while precision falls?
    assert len(gaps_table)
    published_table = boa_price.table_published(published)
    published_table
    return (published_table,)


@app.cell
def _(boa_price, gaps_table, published):
    # A version minus an older one, as published and at 80% of shadow recall. Points, with a
    # 95% interval over ROIs. Read the recall row first.
    assert len(gaps_table)
    versions_table = boa_price.table_published_at_equal_recall(published)
    versions_table
    return (versions_table,)


@app.cell
def _(FIGURES_DIR, boa_price, gaps_table, published, show):
    # Shadow median BOA, F1 and precision of each published version along the bias, test.
    assert len(gaps_table)
    published_figure = boa_price.figure_published(published)
    show(published_figure, FIGURES_DIR, "boa-price-published", lambda _f: None)
    published_figure
    return (published_figure,)


@app.cell
def _(boa_price, cloud_sweeps, cloudsen12_sweeps, gaps_table):
    # The control. Shadow is rare and cloud is not: the explanation holds if the bias chosen
    # for cloud is near 0 and gains almost no median BOA.
    assert len(gaps_table)
    control_table = boa_price.table_control(cloudsen12_sweeps, cloud_sweeps)
    control_table
    return (control_table,)


@app.cell
def _(boa_price, cloud_sweeps, cloudsen12_sweeps, external, gaps_table):
    # Patches in five groups, from the rarest to the most common share of the class: the bias
    # that the share asks for, log((1 - share) / share), and the one of highest median BOA.
    assert len(gaps_table)
    share_table = boa_price.table_by_share(cloudsen12_sweeps, cloud_sweeps, external)
    share_table
    return (share_table,)


@app.cell
def _(FIGURES_DIR, boa_price, share_table, show):
    # The same as a figure: the closer to the dashed line, the better the share of the class
    # explains the best bias.
    share_figure = boa_price.figure_by_share(share_table)
    show(share_figure, FIGURES_DIR, "boa-price-by-share", lambda _f: None)
    share_figure
    return (share_figure,)


@app.cell
def _(cloud_sweeps, cloudsen12_sweeps, external, gaps_table, published, significance):
    # How sure the gain of the bias is, on every model and on KappaSet. "supported": the 95%
    # interval leaves out 0 and the test, adjusted with Holm, is under 5%. "under 1 point":
    # the whole interval is within 1 point of 0. No GPU; this cell and the next three took
    # 13 minutes on two CPU cores.
    assert len(gaps_table)
    gain_table = significance.table_gain(
        cloudsen12_sweeps, cloud_sweeps, published, external
    )
    gain_table
    return (gain_table,)


@app.cell
def _(cloud_sweeps, cloudsen12_sweeps, gaps_table, significance):
    # The gain in shadow minus the gain in cloud, of the same networks on the same ROIs.
    assert len(gaps_table)
    minus_cloud_table = significance.table_shadow_minus_cloud(cloudsen12_sweeps, cloud_sweeps)
    minus_cloud_table
    return (minus_cloud_table,)


@app.cell
def _(cloudsen12_sweeps, external, gaps_table, published, significance):
    # Two models at the same shadow recall: versions, networks and losses. Read recall first.
    assert len(gaps_table)
    equal_recall_table = significance.table_equal_recall(cloudsen12_sweeps, published, external)
    equal_recall_table
    return (equal_recall_table,)


@app.cell
def _(cloud_sweeps, cloudsen12_sweeps, external, gaps_table, significance):
    # How much the best bias falls from the patches where the class is rarest to those where
    # it is most common.
    assert len(gaps_table)
    fall_table = significance.table_fall_with_share(cloudsen12_sweeps, cloud_sweeps, external)
    fall_table
    return (fall_table,)


@app.cell
def _(KAPPASET_DIR, development, kappaset, near, tiles):
    # KappaSet again, without the products on ground that CloudSEN12+ also has.
    apart = kappaset.load(tiles, KAPPASET_DIR, development | near)
    apart_classes_table = kappaset.table_classes(apart)
    print(f"{len(apart.products)} sub-tiles of {len(set(apart.products))} products")
    apart_classes_table
    return apart, apart_classes_table


@app.cell
def _(apart, cloudsen12_sweeps, kappaset):
    # Shadow at the biases chosen on the CloudSEN12+ validation.
    apart_transfer_table = kappaset.table_bias_transfer(apart, cloudsen12_sweeps)
    apart_transfer_table
    return (apart_transfer_table,)


@app.cell
def _(apart, kappaset):
    # Focal Tversky minus cross entropy, as trained and at the same shadow recall.
    apart_loss_table = kappaset.table_loss_at_equal_recall(apart)
    apart_loss_table
    return (apart_loss_table,)


@app.cell
def _(apart, kappaset):
    # OCM minus Swin with each loss, as trained and both at 80% of shadow recall.
    apart_architecture_table = kappaset.table_architecture_at_equal_recall(apart)
    apart_architecture_table
    return (apart_architecture_table,)


@app.cell
def _(
    RESULTS_DIR,
    apart_architecture_table,
    apart_classes_table,
    apart_loss_table,
    apart_transfer_table,
    control_table,
    drive_mirror,
    equal_recall_table,
    fall_table,
    gain_table,
    gaps_table,
    minus_cloud_table,
    published_figure,
    published_table,
    share_figure,
    share_table,
    versions_table,
):
    # Sends the tables and the figures to the shared folder.
    assert published_figure and share_figure
    for _name, _table in (
        ("check", gaps_table),
        ("published", published_table),
        ("published-at-equal-recall", versions_table),
        ("control", control_table),
        ("by-share", share_table),
        ("kappaset-apart-classes", apart_classes_table),
        ("kappaset-apart-bias-transfer", apart_transfer_table),
        ("kappaset-apart-loss-at-equal-recall", apart_loss_table),
        ("kappaset-apart-architecture-at-equal-recall", apart_architecture_table),
    ):
        _table.to_csv(RESULTS_DIR / f"phase2-v2-boa-price-{_name}.csv")
    for _name, _table in (
        ("gain", gain_table),
        ("shadow-minus-cloud", minus_cloud_table),
        ("equal-recall", equal_recall_table),
        ("fall-with-share", fall_table),
    ):
        _table.to_csv(RESULTS_DIR / f"phase2-v2-significance-{_name}.csv")
    _report = drive_mirror.push_all()
    print(f"{len(_report.uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
