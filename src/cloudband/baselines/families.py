"""Published cloud and shadow models other than OmniCloudMask, as their authors run them.

Four networks give the scores of the four classes of CloudSEN12 (clear, thick cloud, thin
cloud, shadow), so a constant can be added to them:

- UNetMobV2 V1 and V2 and DTACSNet, from the team of CloudSEN12 (package cloudsen12_models,
  Aybar et al., 2022 and 2024; weights under CC BY-NC 4.0). They read reflectance;
- CloudS2Mask (Wright et al., 2024; MIT), at 10 m, one network and no augmentation at test
  time, which are its defaults. The file is a pickled network, so it is read only if its
  SHA-256 is the one published in the repository of the authors.

Five others are known only by the mask they made of the same patches, which two releases of
CloudSEN12 carry: Sen2Cor and SEnSeIv2 (cloudsen12-extra), Fmask 4 and KappaMask L1C and L2A
(CloudSEN12-high).
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

from cloudband.datasets import cloudsen12 as dataset
from cloudband.datasets.fast_read import RangeFetcher, decode_first_band, parse_subfile
from cloudband.eval import operating_point as sweep
from cloudband.train.protocol import L1C_BANDS

SCALE = 10_000  # the stored number of a reflectance of 1
DIVISOR = 32
CLASSES = 4  # the outputs: clear, thick cloud, thin cloud, shadow

Scores = Callable[[np.ndarray], dict[str, torch.Tensor]]

# ---- networks --------------------------------------------------------------------------

CLOUDSEN12_REPO = "isp-uv-es/cloudsen12_models"
UNET_V1, UNET_V2, DTACS = "UNetMobV2 V1", "UNetMobV2 V2", "DTACSNet 4 bands"
CLOUDS2MASK = "CloudS2Mask"
NETWORKS = (UNET_V1, UNET_V2, DTACS, CLOUDS2MASK)
FILES = {UNET_V1: "UNetMobV2_V1.pt", UNET_V2: "UNetMobV2_V2.pt", DTACS: "dtacs4bands.pt"}
DTACS_BANDS = ("B08", "B04", "B03", "B02")

CLOUDS2MASK_FILE = "v3.44_regnety_006_4C_Dice_1_10m.pkl"
CLOUDS2MASK_URL = (
    "https://media.githubusercontent.com/media/DPIRD-DMA/CloudS2Mask/"
    f"7819f2adcf7f5dacef77f3b8d7c85443cb28cbe8/clouds2mask/models/{CLOUDS2MASK_FILE}"
)
CLOUDS2MASK_SHA256 = "025d1d6163b0e977c55d8e545dfb9158cf780bc1dcb2c30c34b946e632cb2d94"
CLOUDS2MASK_SCALE = 32_767
# processing_settings.py of clouds2mask 1.1.4, for L1C, in the order of L1C_BANDS
CLOUDS2MASK_MEAN = (
    0.072623697227855, 0.06608867585127501, 0.061940767467830685, 0.06330473795822207,
    0.06858655023065205, 0.08539433443008514, 0.09401670610922229, 0.09006412206990828,
    0.09915093732164396, 0.035429756513690985, 0.003632839439909688, 0.06855744750648961,
    0.0486043830034996,
)
CLOUDS2MASK_STD = (
    0.020152047138155018, 0.022698212883948143, 0.023073879486441455, 0.02668270641026416,
    0.0263763340626224, 0.027439342904551974, 0.02896087163616576, 0.028661147214616267,
    0.0301365958005653, 0.013482676031864258, 0.0019204000834290252, 0.023938917594669776,
    0.020069414811037536,
)


def padding(side: int) -> tuple[int, int]:
    """What padded_predict of cloudsen12_models adds before and after a side."""
    extra = -side % DIVISOR
    return extra // 2, extra - extra // 2


def log_probabilities(outputs: torch.Tensor) -> torch.Tensor:
    """(4, H, W) log-probabilities from the output of a network, whether or not it ends in a
    softmax."""
    if outputs.ndim != 3 or len(outputs) != CLASSES:
        raise ValueError(f"expected ({CLASSES}, H, W) scores, got {tuple(outputs.shape)}")
    total = outputs.sum(dim=0)
    if bool((outputs >= 0).all()) and torch.allclose(total, torch.ones_like(total), atol=1e-3):
        return outputs.clamp(min=1e-12).log()
    return torch.log_softmax(outputs, dim=0)


def scorer(
    name: str,
    network: torch.nn.Module,
    prepare: Callable[[np.ndarray], np.ndarray],
    device: str,
) -> Scores:
    """From a patch of 13 bands to its scores. prepare gives what the network reads."""
    network.to(device).eval()

    def score(image: np.ndarray) -> dict[str, torch.Tensor]:
        ready = prepare(image.astype(np.float32))
        rows, columns = (padding(side) for side in ready.shape[-2:])
        batch = torch.from_numpy(np.pad(ready, ((0, 0), rows, columns), "reflect"))
        with torch.no_grad():
            found = network(batch[None].to(device))[0].as_subclass(torch.Tensor).float()
        height, width = ready.shape[-2:]
        inside = found[:, rows[0] : rows[0] + height, columns[0] : columns[0] + width]
        return {name: log_probabilities(inside)}

    return score


def reflectance(image: np.ndarray) -> np.ndarray:
    return image / SCALE


def four_bands(image: np.ndarray) -> np.ndarray:
    return reflectance(image[[L1C_BANDS.index(band) for band in DTACS_BANDS]])


def clouds2mask_input(image: np.ndarray) -> np.ndarray:
    mean, std = (
        np.asarray(values, dtype=np.float32)[:, None, None]
        for values in (CLOUDS2MASK_MEAN, CLOUDS2MASK_STD)
    )
    return (image / CLOUDS2MASK_SCALE - mean) / std


def unet_mobilenet(state: dict, bands: int = len(L1C_BANDS)) -> torch.nn.Module:
    import segmentation_models_pytorch as smp

    network = smp.Unet(
        encoder_name="mobilenet_v2", encoder_weights=None, in_channels=bands, classes=CLASSES
    )
    state = state.get("state_dict", state)
    network.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    return network


def _clouds2mask_weights(folder: Path) -> Path:
    path = Path(folder) / CLOUDS2MASK_FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with requests.get(CLOUDS2MASK_URL, stream=True, timeout=120) as reply:
            reply.raise_for_status()
            with partial.open("wb") as handle:
                for block in reply.iter_content(1 << 20):
                    handle.write(block)
        partial.replace(path)
    check_sha256(path, CLOUDS2MASK_SHA256)
    return path


def check_sha256(path: Path, expected: str) -> None:
    found = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if found != expected:
        raise ValueError(f"{path} is not the published file: its SHA-256 is {found}")


def load(name: str, folder: Path, device: str) -> Scores:
    """The published network, downloaded to folder if it is not there."""
    if name == CLOUDS2MASK:
        network = torch.load(
            _clouds2mask_weights(folder), map_location=device, weights_only=False
        ).float()
        return scorer(name, network, clouds2mask_input, device)
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CLOUDSEN12_REPO, FILES[name], local_dir=str(folder))
    if name == DTACS:
        return scorer(name, torch.jit.load(path, map_location=device), four_bands, device)
    state = torch.load(path, map_location=device, weights_only=True)
    return scorer(name, unet_mobilenet(state), reflectance, device)


# ---- masks that come with the data -----------------------------------------------------

SEN2COR, SENSEI, FMASK = "Sen2Cor", "SEnSeIv2", "Fmask 4"
KAPPAMASK_L1C, KAPPAMASK_L2A = "KappaMask L1C", "KappaMask L2A"
# the codes of cloud and of shadow in each product; any other is clear
CODES = {
    SEN2COR: ((8, 9, 10), (3,)),
    SENSEI: ((1, 2), (3,)),
    FMASK: ((4,), (2,)),
    KAPPAMASK_L1C: ((3, 4), (2,)),
    KAPPAMASK_L2A: ((3, 4), (2,)),
    UNET_V1: ((1, 2), (3,)),
    UNET_V2: ((1, 2), (3,)),
}
LIKE_CLOUDSEN12 = (SENSEI, UNET_V1, UNET_V2)
# name and position of each mask among the items of a patch of cloudsen12-extra
EXTRA_ITEMS = {
    SEN2COR: ("cloudmask_sen2cor", 5),
    UNET_V1: ("cloudmask_unetmobv2_v1", 9),
    UNET_V2: ("cloudmask_unetmobv2_v2", 10),
    SENSEI: ("cloudmask_sensei_v2", 11),
}
# the end of the file name of each mask in the test folder of CloudSEN12-high
HIGH_REPO = "csaybar/CloudSEN12-high"
HIGH_LABEL = "manual_hq"
HIGH_FILES = {
    FMASK: "fmask", KAPPAMASK_L1C: "kappamask_l1c", KAPPAMASK_L2A: "kappamask_l2a",
}


def classes_of(name: str, mask: np.ndarray) -> np.ndarray:
    """The mask of a product in the classes of the evaluation."""
    if name in LIKE_CLOUDSEN12 and not np.isin(mask, range(CLASSES)).all():
        raise ValueError(f"{name}: codes outside 0 to 3: {np.unique(mask).tolist()}")
    cloud, shadow = CODES[name]
    out = np.full(mask.shape, sweep.CLEAR, dtype=np.int64)
    out[np.isin(mask, cloud)] = sweep.CLOUD
    out[np.isin(mask, shadow)] = sweep.SHADOW
    return out


def confusion(annotated: np.ndarray, called: np.ndarray) -> np.ndarray:
    """counts[annotated, called], without the pixels that have no annotation."""
    keep = annotated >= 0
    return np.bincount(
        annotated[keep] * sweep.CLASSES + called[keep], minlength=sweep.CLASSES**2
    ).reshape(sweep.CLASSES, sweep.CLASSES)


def _item_position(names: Sequence[str], wanted: tuple[str, int]) -> int:
    name, documented = wanted
    return list(names).index(name) if name in names else documented


def extra_table(table: pd.DataFrame, identifiers: Sequence[str]) -> pd.DataFrame:
    """The rows of cloudsen12-extra of these patches, one each."""
    kept = table[table[dataset.ID_COLUMN].astype(str).isin(set(identifiers))]
    for column, value in ((dataset.PATCH_SHAPE_COLUMN, dataset.PATCH_509),
                          (dataset.LABEL_TYPE_COLUMN, dataset.HIGH_QUALITY)):
        if column in kept:
            kept = kept[kept[column] == value]
    if sorted(kept[dataset.ID_COLUMN].astype(str)) != sorted(identifiers):
        raise ValueError(
            f"{len(identifiers)} patches asked for and {len(kept)} found in cloudsen12-extra"
        )
    return kept.reset_index(drop=True)


def extra_reader(
    table: pd.DataFrame, fetcher: RangeFetcher | None = None
) -> Callable[[str, Sequence[str]], dict[str, np.ndarray]]:
    """read(patch, products) gives the masks of cloudsen12-extra, in their own codes."""
    fetcher = fetcher or RangeFetcher()
    at = {identifier: i for i, identifier in enumerate(table[dataset.ID_COLUMN].astype(str))}

    def read(identifier: str, products: Sequence[str]) -> dict[str, np.ndarray]:
        row = table.read(at[identifier])
        names = row[dataset.ID_COLUMN].astype(str).tolist() if dataset.ID_COLUMN in row else []
        segments = [
            parse_subfile(row.read(_item_position(names, EXTRA_ITEMS[p]))) for p in products
        ]
        out = {}
        for product, data in zip(products, fetcher.fetch(segments), strict=True):
            mask = decode_first_band(data)
            if mask.shape == (dataset.CANVAS_SIZE, dataset.CANVAS_SIZE):
                mask = dataset.valid_window(mask)
            out[product] = mask
        return out

    return read


WAITS = (2.0, 10.0, 60.0, 300.0)  # seconds; the server counts requests in windows of 300


def read_many(
    read: Callable[[str, Sequence[str]], dict[str, np.ndarray]],
    identifiers: Sequence[str],
    products: Sequence[str],
    workers: int = 16,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, dict[str, np.ndarray]]:
    """{patch: {product: mask}}, read in parallel. A patch that fails is tried again after
    each of WAITS, since the archive is read through libraries with errors of their own."""

    def patiently(identifier: str) -> dict[str, np.ndarray]:
        for wait in WAITS:
            try:
                return read(identifier, products)
            except Exception:  # noqa: BLE001
                sleep(wait)
        return read(identifier, products)

    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(identifiers, pool.map(patiently, identifiers), strict=True))


# ---- CloudSEN12-high, whose arrays carry no names ----------------------------------------


def high_paths(folder: Path, split: str = "test") -> dict[str, Path]:
    """Downloads the label and the masks of a split; about 1.3 GB for the test."""
    from huggingface_hub import hf_hub_download, list_repo_files

    files = [f for f in list_repo_files(HIGH_REPO, repo_type="dataset")
             if f.startswith(f"{split}/")]
    out = {}
    for name, ending in {HIGH_LABEL: HIGH_LABEL, **HIGH_FILES}.items():
        found = [f for f in files if Path(f).stem.lower().endswith(ending)]
        if len(found) != 1:
            raise FileNotFoundError(f"{name}: {len(found)} files of {HIGH_REPO} fit: {found}")
        out[name] = Path(hf_hub_download(
            HIGH_REPO, found[0], repo_type="dataset", local_dir=str(folder)
        ))
    return out


def open_high(path: Path, patches: int) -> np.ndarray:
    """The array of one file, [patch, 512, 512]; its type follows from its size."""
    pixels = patches * dataset.CANVAS_SIZE**2
    size = Path(path).stat().st_size
    kinds = {pixels: np.int8, 2 * pixels: np.int16}
    if size not in kinds:
        raise ValueError(f"{path}: {size} bytes do not hold {patches} patches")
    return np.memmap(
        path, dtype=kinds[size], mode="r",
        shape=(patches, dataset.CANVAS_SIZE, dataset.CANVAS_SIZE),
    )


STEP = 4  # pixels between the ones compared to find a pair
SAME = 0.9  # share of equal pixels below which two annotations are not of one patch


def align(
    rows: np.ndarray, annotations: Sequence[np.ndarray], device: str = "cpu"
) -> tuple[dict[int, int], tuple[int, int], np.ndarray]:
    """Which row of CloudSEN12-high is each patch, by its annotation.

    Returns {patch: row}, where the 509 pixels start in the canvas, and the share of equal
    pixels of every pair. Only patches whose annotation has two classes or more can be told
    apart, and only these have a score. A pair is kept when each is the best of the other and
    at least SAME of their pixels are equal.
    """
    side = dataset.VALID_SIZE
    places = [i for i, a in enumerate(annotations) if len(np.unique(a)) > 1]
    if not places:
        return {}, (0, 0), np.zeros(0)
    ours = _one_hot(np.stack([annotations[i][::STEP, ::STEP] for i in places]), device)
    best = None
    for top in range(dataset.CANVAS_SIZE - side + 1):
        for left in range(dataset.CANVAS_SIZE - side + 1):
            seen = np.asarray(rows[:, top : top + side : STEP, left : left + side : STEP])
            equal = (ours @ _one_hot(seen, device).T).cpu().numpy()
            level = equal.max(axis=1).mean()
            if best is None or level > best[0]:
                best = (level, (top, left), equal.argmax(axis=1), equal.argmax(axis=0))
    _, (top, left), of_patch, of_row = best
    pairs, shares = {}, []
    for position, (patch, row) in enumerate(zip(places, of_patch, strict=True)):
        if of_row[row] != position:
            continue
        window = rows[row, top : top + side, left : left + side]
        share = float((np.asarray(window) == annotations[patch]).mean())
        if share >= SAME:
            pairs[patch] = int(row)
            shares.append(share)
    return pairs, (top, left), np.array(shares)


def _one_hot(codes: np.ndarray, device: str) -> torch.Tensor:
    """[patch, class * pixel] with a 1 where the patch has the class, 0 for other codes."""
    flat = torch.from_numpy(np.array(codes, dtype=np.int16)).to(device).flatten(1)
    return torch.cat([(flat == one).float() for one in range(CLASSES)], dim=1)
