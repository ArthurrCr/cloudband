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
#     "segmentation-models-pytorch==0.6.0",
#     "huggingface-hub",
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
    from cloudband.baselines import families as sources
    from cloudband.baselines import ocm
    from cloudband.datasets import cloudsen12
    from cloudband.eval.operating_point import Sweep
    from cloudband.pipelines import (
        composite,
        families,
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
        Sweep,
        client_config_from,
        cloudsen12,
        composite,
        drive_service,
        families,
        finish_sign_in,
        joint,
        kappaset,
        l1c13_eval,
        load_credentials,
        operating_point,
        pd,
        scenes,
        show,
        sources,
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
    # Other published models, and the joint constant in the cloud-free image (E34), inference
    # only. results/ comes from the Drive with the sweeps of the earlier notebooks.
    DRIVE_FOLDER = ("cloudband_treino",)
    TRAINING_DIR = WORK_DIR / "cloudband_treino"
    RESULTS_DIR = TRAINING_DIR / "results"
    FIGURES_DIR = RESULTS_DIR / "figures"
    WEIGHTS_DIR = WORK_DIR / "published_weights"
    READY_DIR = WORK_DIR / "cloudsen12_high"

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

    return (
        FIGURES_DIR,
        READY_DIR,
        RESULTS_DIR,
        WEIGHTS_DIR,
        drive_mirror,
        relative,
        store,
    )


@app.cell
def _(RESULTS_DIR, composite, joint, kappaset, scenes):
    # What the earlier notebooks saved: the constants come from their validation, and the
    # composites with the shadow constant are not made again.
    cloudsen12_sweeps = kappaset.cloudsen12_sweeps(RESULTS_DIR)
    published = scenes.published_sweeps(RESULTS_DIR)
    joint_sweeps = joint.load_sweeps(RESULTS_DIR)
    article_models = joint.models(joint_sweeps, cloudsen12_sweeps, published)
    article_composites = composite.load(RESULTS_DIR)
    print(f"{len(article_models)} models and their composites found")
    return article_composites, article_models, published


@app.cell
def _(RESULTS_DIR, WORK_DIR, families, operating_point, torch):
    # The patches (all 13 bands of the validation and test splits, about 10 GB) are copied
    # to the session disk only if there is something left to make.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    AGREEMENT_PATH = RESULTS_DIR / "phase2-v2-families-agreement.csv"
    EXTRA_PATH = families.ready_path(RESULTS_DIR, "extra")
    HIGH_PATH = families.ready_path(RESULTS_DIR, "high")
    pending = families.pending(RESULTS_DIR) + families.pending_joint(RESULTS_DIR)
    print(f"{len(pending)} file(s) left to make")
    if pending and DEVICE == "cpu":
        raise RuntimeError("files are left to make: turn the GPU on and run again")
    tables, cache = None, None
    if pending or not all(p.exists() for p in (AGREEMENT_PATH, EXTRA_PATH, HIGH_PATH)):
        tables = operating_point.load_tables()
        cache = operating_point.build_cache(WORK_DIR / "cloudband_test_cache", tables)
    return AGREEMENT_PATH, DEVICE, EXTRA_PATH, HIGH_PATH, cache, tables


@app.cell
def _(AGREEMENT_PATH, EXTRA_PATH, cloudsen12, sources, tables):
    # The index of cloudsen12-extra, which carries masks that other models made of the same
    # patches.
    extra_read = None
    if not (AGREEMENT_PATH.exists() and EXTRA_PATH.exists()):
        _ids = tables["test"][cloudsen12.ID_COLUMN].astype(str).tolist()
        extra_read = sources.extra_reader(
            sources.extra_table(cloudsen12.load_remote(cloudsen12.REMOTE_EXTRA), _ids)
        )
    return (extra_read,)


@app.cell
def _(
    AGREEMENT_PATH,
    DEVICE,
    WEIGHTS_DIR,
    cache,
    extra_read,
    families,
    pd,
    sources,
    tables,
):
    # Before the long part: the two UNetMobV2 run here against the masks that their authors
    # published, on about 60 patches. Under 95% of equal pixels the input is wrong.
    if not AGREEMENT_PATH.exists():
        _step = len(tables["test"]) // families.CHECKED
        _some = [
            s for i, s in enumerate(cache.samples("test", tables["test"])) if i % _step == 0
        ]
        _names = (sources.UNET_V1, sources.UNET_V2)
        _masks = sources.read_many(extra_read, [s.identifier for s in _some], _names)
        pd.Series(
            families.agreement_with_published(
                _some, _masks, lambda name: sources.load(name, WEIGHTS_DIR, DEVICE)
            ),
            name="equal pixels (%)",
        ).rename_axis("model").to_csv(AGREEMENT_PATH)
    agreement = pd.read_csv(AGREEMENT_PATH, index_col="model")["equal pixels (%)"].to_dict()
    print(agreement)
    if min(agreement.values()) < families.AGREEMENT:
        raise AssertionError("the networks do not repeat the published masks: send this message")
    return (agreement,)


@app.cell
def _(
    DEVICE,
    RESULTS_DIR,
    WEIGHTS_DIR,
    agreement,
    cache,
    drive_mirror,
    families,
    relative,
    tables,
):
    # UNetMobV2 V1 and V2, DTACSNet and CloudS2Mask: the sweeps of the constants and the
    # composites. Each goes to the Drive as soon as it is done: if the session ends, run the
    # notebook again and it goes on from what is missing.
    assert agreement
    families.run(
        cache, tables, WEIGHTS_DIR, RESULTS_DIR, DEVICE,
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    networks = families.network_models(RESULTS_DIR)
    inference_table = families.table_inference(networks, agreement)
    inference_table
    return inference_table, networks


@app.cell
def _(families, networks):
    # (a) The constant of best shadow score, chosen on the validation, in the networks of
    # other families. No GPU from here to the last part.
    constant_table = families.table_constant(networks)
    constant_table
    return (constant_table,)


@app.cell
def _(joint, networks):
    # The joint constant against the shadow one with the same clear pixels lost, as in E32.
    network_same_clear_table = joint.table_same_clear(networks)
    network_same_clear_table
    return (network_same_clear_table,)


@app.cell
def _(
    RESULTS_DIR,
    constant_table,
    drive_mirror,
    families,
    inference_table,
    network_same_clear_table,
):
    families.save_tables(RESULTS_DIR, {
        "inference": inference_table, "constant": constant_table,
        "same-clear": network_same_clear_table,
    })
    print(f"{len(drive_mirror.push_all().uploaded)} file(s) sent to the Drive")
    return


@app.cell
def _(
    DEVICE,
    RESULTS_DIR,
    WEIGHTS_DIR,
    article_composites,
    article_models,
    cache,
    composite,
    drive_mirror,
    families,
    inference_table,
    joint,
    networks,
    relative,
    store,
    tables,
):
    # (c) The composites with the joint constant, of OmniCloudMask 1.0 to 4.0 and the 5 seeds
    # of the networks trained here. The longest part, saved file by file. The masks must be
    # those that the sweeps counted: an error here means that other weights were read.
    assert len(inference_table) and WEIGHTS_DIR
    families.run_joint(
        cache, tables, store, RESULTS_DIR, DEVICE,
        fetch=lambda paths: drive_mirror.pull(relative(paths)),
        saved=lambda paths: drive_mirror.push(settle_seconds=0, relative_paths=relative(paths)),
    )
    every_model = article_models | networks
    shadow_composites = article_composites | families.network_composites(
        RESULTS_DIR, composite.ENDING
    )
    joint_composites = families.load_joint(RESULTS_DIR) | families.network_composites(
        RESULTS_DIR, families.JOINT_ENDING
    )
    families.check_composites(shadow_composites, every_model, joint.SHADOW)
    composites_check = families.check_composites(joint_composites, every_model, joint.SUM)
    composites_check
    return composites_check, every_model, joint_composites, shadow_composites


@app.cell
def _(
    composite,
    composites_check,
    every_model,
    families,
    joint_composites,
    shadow_composites,
):
    # The main reading of (c): with the same clear pixels lost, the distance to the reference
    # of the joint constant minus that of the shadow constant and of 20 m of dilation. A
    # negative "diff" is a better image. It takes a few minutes.
    assert len(composites_check)
    image_table = families.table_same_clear(shadow_composites, joint_composites, every_model)
    image_table.xs(composite.DISTANCE, level="measure")
    return (image_table,)


@app.cell
def _(FIGURES_DIR, families, image_table, show):
    # Left of 0, the joint constant gives the better image.
    image_figure = families.figure_image(image_table)
    show(image_figure, FIGURES_DIR, "families-image", lambda _f: None)
    image_figure
    return (image_figure,)


@app.cell
def _(every_model, families, joint_composites, shadow_composites):
    # Each constant chosen on the validation against no constant at all.
    joint_image_table = families.table_joint_image(
        joint_composites, shadow_composites, every_model
    )
    joint_image_table
    return (joint_image_table,)


@app.cell
def _(
    RESULTS_DIR,
    composites_check,
    drive_mirror,
    families,
    image_figure,
    image_table,
    joint_image_table,
):
    assert image_figure is not None
    families.save_tables(RESULTS_DIR, {
        "composites-check": composites_check, "image-same-clear": image_table,
        "image-joint": joint_image_table,
    })
    print(f"{len(drive_mirror.push_all().uploaded)} file(s) sent to the Drive")
    return


@app.cell
def _(EXTRA_PATH, Sweep, cache, extra_read, families, tables):
    # (b) Sen2Cor and SEnSeIv2, whose masks come with cloudsen12-extra.
    if not EXTRA_PATH.exists():
        families.count_extra(cache.samples("test", tables["test"]), extra_read).save(EXTRA_PATH)
    extra_counts = Sweep.load(EXTRA_PATH)
    print(f"masks of {', '.join(extra_counts.models)} counted")
    return (extra_counts,)


@app.cell
def _(DEVICE, HIGH_PATH, READY_DIR, Sweep, cache, families, tables):
    # Fmask 4 and the two KappaMask, whose masks come with CloudSEN12-high (about 1.3 GB). Its
    # arrays carry no names, so each row is paired with the patch of the same annotation.
    high_counts = None
    if not HIGH_PATH.exists():
        high_counts = families.count_high(
            cache.samples("test", tables["test"]), READY_DIR, DEVICE
        )
        if high_counts is not None:
            high_counts.save(HIGH_PATH)
    else:
        high_counts = Sweep.load(HIGH_PATH)
    return (high_counts,)


@app.cell
def _(extra_counts, families, high_counts, networks, published):
    # Every published model as distributed: its two scores and its place in each.
    published_counts, published_rois = families.as_distributed(
        published, networks, [extra_counts, high_counts]
    )
    levels_table = families.table_levels(published_counts, published_rois)
    levels_table
    return levels_table, published_counts, published_rois


@app.cell
def _(FIGURES_DIR, families, levels_table, show):
    levels_figure = families.figure_levels(levels_table)
    show(levels_figure, FIGURES_DIR, "families-levels", lambda _f: None)
    levels_figure
    return (levels_figure,)


@app.cell
def _(families, published_counts, published_rois):
    # The main reading of (b): the pairs whose two scores name different winners, both
    # differences supported. It takes a few minutes.
    pairs_table = families.table_pairs(published_counts, published_rois)
    print(f"{int(pairs_table['opposite'].sum()) // 2} opposite pair(s) of {len(pairs_table) // 2}")
    pairs_table[pairs_table["opposite"]]
    return (pairs_table,)


@app.cell
def _(
    RESULTS_DIR,
    drive_mirror,
    families,
    levels_figure,
    levels_table,
    pairs_table,
):
    assert levels_figure is not None
    families.save_tables(RESULTS_DIR, {"levels": levels_table, "pairs": pairs_table})
    print(f"{len(drive_mirror.push_all().uploaded)} file(s) sent to the Drive")
    return


if __name__ == "__main__":
    app.run()
