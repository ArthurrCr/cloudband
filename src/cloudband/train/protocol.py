"""Shared training protocol for the OCM vs Swin+UPerNet comparison."""

from dataclasses import dataclass, field, fields, replace

from cloudband.datasets.cloudsen12 import VALID_SIZE
from cloudband.pipelines.phase0 import RGN_BANDS, RGN_INDICES

NATIVE_GSD_M = 10.0
PATCH_EXTENT_M = VALID_SIZE * NATIVE_GSD_M
SWIN_WINDOW_SIZE = 7
SWIN_STAGE_DOWNSAMPLE = 32
MIN_SWIN_PATCH_SIZE_PX = SWIN_WINDOW_SIZE * SWIN_STAGE_DOWNSAMPLE

SHARED_MIN_GSD_M = 9.0
SHARED_MAX_GSD_M = 22.0
NATIVE_MIN_GSD_M = 9.0
NATIVE_MAX_GSD_M = 50.0

# Learning-rate search grid: six points about half a decade apart in log10 (the
# usual 1 and 3 per decade, so the steps are 0.48 and 0.52 rather than exactly 0.5).
#
# Protocol. Each architecture is searched on the same space with the same budget,
# the winner is chosen on the validation split only, and it is then retrained with
# several seeds. This is the GEO-Bench-2 protocol (Simumba et al., 2025, arXiv:
# 2511.15658, sections 3.1 and 6.2), which includes CloudSEN12+ with the same
# 535-patch validation and 975-patch test splits. It allows up to 16 trials per
# model; five is what the cost of a proxy run affords here.
#
# Range. GEO-Bench-2 searches 1e-6 to 1e-3 for fine-tuning pretrained backbones on
# Earth-observation segmentation (AdamW, weight decay 0.01). Swin + UPerNet is
# published at 6e-5 (Liu et al., 2021, ICCV, ADE20K), and OCM's own training uses
# base_lr = 1e-3 in the same fastai fine_tune call. The Learner here, like OCM's, has
# no splitter, so its optimiser has a single group of parameters: the learning rate
# is one value for the whole network (base_lr at the peak of the first phase and
# base_lr / 2 at the peak of the second) and nothing is frozen, which makes it
# directly comparable with those published rates. The grid contains OCM's 1e-3, and
# 1e-4 sits beside Swin's 6e-5. The points above 1e-3 are a choice of this project,
# not of the literature, and the edge rule below is what checks them.
#
# Whether the optimum falls inside is checked, not assumed:
# LrSearchManifest.winner_at_edge flags a winner on either end of the grid, and the
# search then has to be extended for both architectures and run again.
#
# History. The first grid ended at 3e-3. The OCM proxy search found its lowest
# validation loss there (0.406, 0.357, 0.338, 0.299 and 0.283 at 3e-5, 1e-4, 3e-4,
# 1e-3 and 3e-3), so the edge rule fired and 1e-2 was added, for both architectures.
# The candidates already run are kept. A candidate whose loss turns NaN or infinite
# is recorded with an infinite loss and so cannot win.
LR_SEARCH_GRID = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
# Epoch budget, the same for both architectures (ADR-0023 D5). The full run
# follows the OmniCloudMask training notebook (training/Train OCM models.ipynb,
# the non-demo branch: freeze_epochs = 15, unfrozen_epochs = 15). A proxy run is a
# third of that, so the search costs less than the runs it serves; it has not
# been checked against how the final ranking of learning rates would come out.
# The validation loss is recorded every epoch so convergence can be checked
# afterwards instead of assumed.
PROXY_FROZEN_EPOCHS = 5
PROXY_UNFROZEN_EPOCHS = 5
FULL_FROZEN_EPOCHS = 15
FULL_UNFROZEN_EPOCHS = 15

COUPLED_FIELDS = frozenset({"run_id", "architecture", "learning_rate"})


def patch_size_px(gsd_m: float) -> int:
    return int(PATCH_EXTENT_M / gsd_m)


def is_swin_viable(gsd_m: float) -> bool:
    return patch_size_px(gsd_m) >= MIN_SWIN_PATCH_SIZE_PX


@dataclass(frozen=True)
class AugmentationConfig:
    """OmniCloudMask paper, section 2.9; the shape parameters are the ones the authors'
    training notebook passes to their transforms (training/augs.py)."""

    image_tear_prob: float = 0.10
    random_rectangle_prob: float = 0.60
    scene_edge_prob: float = 0.10
    rotation_flip_prob: float = 1.00
    tear_displacement: int = 10
    rectangle_min_area: float = 0.1
    rectangle_max_area: float = 0.5
    rectangle_min_aspect: float = 0.3
    rectangle_max_fill: int = 10000


@dataclass(frozen=True)
class TrainProtocol:
    run_id: str
    architecture: str
    learning_rate: float
    min_gsd_m: float = SHARED_MIN_GSD_M
    max_gsd_m: float = SHARED_MAX_GSD_M
    bands: tuple = RGN_BANDS
    band_indices: tuple = RGN_INDICES
    train_patches: int = 8490
    val_patches: int = 535
    test_patches: int = 975
    processing_levels: tuple = ("L1C", "L2A")
    loss: str = "cross_entropy"
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    effective_batch_size: int = 128
    checkpoint_metric: str = "val_cross_entropy"
    weight_decay: float = 0.01
    normalization: str = "dynamic_z_score"
    pretrained_source: str = "imagenet"
    seeds: tuple = (0, 1, 2, 3, 4)
    scheduler: str = "one_cycle"
    frozen_epochs: int = FULL_FROZEN_EPOCHS
    unfrozen_epochs: int = FULL_UNFROZEN_EPOCHS
    # fp16 autocast with loss scaling, used only when a GPU is present. Measured
    # about 2.3x faster per step on a T4. It is a systems choice, identical for
    # both architectures, and it changes the numerics slightly.
    mixed_precision: bool = True
    # Whether `augmentation` is applied. Protocol revision 1 declared the
    # augmentations without applying them; its runs record False here.
    augment: bool = False
    # Validate at the native 10 m instead of at a resolution drawn per batch, so the
    # learning rate and the checkpoint are chosen at the resolution the test uses.
    native_validation: bool = False
    # Layer-wise learning rates, for an encoder whose optimiser has one group of
    # parameters per block (DINOv3, DIVERGENCES D22): the searched rate is the
    # decoder's, the encoder's last block gets backbone_lr_ratio times it, and each
    # block below the one above times layer_decay. 1.0 and 1.0 mean one rate for the
    # whole network, as for OCM and Swin.
    layer_decay: float = 1.0
    backbone_lr_ratio: float = 1.0


# Revision 2 of the protocol (ADR-0023, "Revision 2"): the augmentations are applied
# and validation runs at 10 m. The run ids change with it, so no file of revision 1
# (ids without the suffix) can be read back as a result of this one.
PROTOCOL_REVISION = "v2"


def ocm_shared_protocol(learning_rate: float) -> TrainProtocol:
    return TrainProtocol(
        run_id=f"ocm-rgn-cs12-shared-{PROTOCOL_REVISION}",
        architecture="ocm",
        learning_rate=learning_rate,
        augment=True,
        native_validation=True,
    )


def swin_shared_protocol(learning_rate: float) -> TrainProtocol:
    return TrainProtocol(
        run_id=f"swin-rgn-cs12-shared-{PROTOCOL_REVISION}",
        architecture="swin",
        learning_rate=learning_rate,
        augment=True,
        native_validation=True,
    )


# Every band of the L1C product, in the order the files store them (dataset card of
# CloudSEN12+). L2A has no B10, so the 13-band experiment trains and tests on L1C only.
L1C_BANDS: tuple = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
)
L1C_BAND_INDICES: tuple = tuple(range(len(L1C_BANDS)))


def ocm_l1c13_protocol(learning_rate: float) -> TrainProtocol:
    """OCM on all 13 L1C bands, L1C only; otherwise the shared protocol unchanged."""
    return replace(
        ocm_shared_protocol(learning_rate),
        run_id=f"ocm-l1c13-cs12-shared-{PROTOCOL_REVISION}",
        bands=L1C_BANDS,
        band_indices=L1C_BAND_INDICES,
        processing_levels=("L1C",),
    )


def swin_l1c13_protocol(learning_rate: float) -> TrainProtocol:
    """Swin+UPerNet on all 13 L1C bands, L1C only; otherwise the shared protocol."""
    return replace(
        swin_shared_protocol(learning_rate),
        run_id=f"swin-l1c13-cs12-shared-{PROTOCOL_REVISION}",
        bands=L1C_BANDS,
        band_indices=L1C_BAND_INDICES,
        processing_levels=("L1C",),
    )


# The loss experiment: the 13-band protocols with Focal Tversky in place of cross entropy,
# nothing else changed. The learning rate is searched again, since the scale of the loss
# moves the optimum, and the checkpoint is the epoch of lowest validation Focal Tversky,
# as the cross-entropy runs keep the epoch of lowest validation cross entropy.
def ocm_l1c13_ft_protocol(learning_rate: float) -> TrainProtocol:
    """OCM on all 13 L1C bands, trained with the Focal Tversky loss."""
    return replace(
        ocm_l1c13_protocol(learning_rate),
        run_id=f"ocm-l1c13-ft-cs12-shared-{PROTOCOL_REVISION}",
        loss="focal_tversky",
        checkpoint_metric="val_focal_tversky",
    )


def swin_l1c13_ft_protocol(learning_rate: float) -> TrainProtocol:
    """Swin+UPerNet on all 13 L1C bands, trained with the Focal Tversky loss."""
    return replace(
        swin_l1c13_protocol(learning_rate),
        run_id=f"swin-l1c13-ft-cs12-shared-{PROTOCOL_REVISION}",
        loss="focal_tversky",
        checkpoint_metric="val_focal_tversky",
    )


# Red, green and blue of the L1C product, in that order, for the comparison with an
# encoder pretrained on RGB only (DINOv3, DIVERGENCES D22). Indices into the 13 L1C bands.
RGB_BANDS: tuple = ("B04", "B03", "B02")
RGB_INDICES: tuple = (3, 2, 1)


def ocm_rgb_protocol(learning_rate: float) -> TrainProtocol:
    """OCM on red, green and blue, L1C only; otherwise the shared protocol unchanged."""
    return replace(
        ocm_shared_protocol(learning_rate),
        run_id=f"ocm-rgb-cs12-shared-{PROTOCOL_REVISION}",
        bands=RGB_BANDS,
        band_indices=RGB_INDICES,
        processing_levels=("L1C",),
    )


def swin_rgb_protocol(learning_rate: float) -> TrainProtocol:
    """Swin+UPerNet on red, green and blue, L1C only."""
    return replace(
        swin_shared_protocol(learning_rate),
        run_id=f"swin-rgb-cs12-shared-{PROTOCOL_REVISION}",
        bands=RGB_BANDS,
        band_indices=RGB_INDICES,
        processing_levels=("L1C",),
    )


DINOV3_LAYER_DECAY = 0.8
DINOV3_BACKBONE_LR_RATIO = 0.1


def dinov3_rgb_protocol(learning_rate: float) -> TrainProtocol:
    """DINOv3 ViT-L/16 (SAT-493M) + UPerNet on red, green and blue, every layer trained.

    learning_rate is the decoder's; the encoder's blocks get the layer-wise rates.
    """
    return replace(
        swin_rgb_protocol(learning_rate),
        run_id=f"dinov3-rgb-cs12-shared-{PROTOCOL_REVISION}",
        architecture="dinov3",
        pretrained_source="dinov3_sat493m",
        layer_decay=DINOV3_LAYER_DECAY,
        backbone_lr_ratio=DINOV3_BACKBONE_LR_RATIO,
    )


def dinov3_convnext_rgb_protocol(learning_rate: float) -> TrainProtocol:
    """DINOv3 ConvNeXt-L (LVD-1689M) + UPerNet, otherwise as dinov3_rgb_protocol."""
    return replace(
        dinov3_rgb_protocol(learning_rate),
        run_id=f"dinov3-convnext-rgb-cs12-shared-{PROTOCOL_REVISION}",
        architecture="dinov3_convnext",
        pretrained_source="dinov3_lvd1689m",
    )


def ocm_native_protocol() -> TrainProtocol:
    return TrainProtocol(
        run_id=f"ocm-rgn-cs12-native-{PROTOCOL_REVISION}",
        architecture="ocm",
        learning_rate=0.005,
        min_gsd_m=NATIVE_MIN_GSD_M,
        max_gsd_m=NATIVE_MAX_GSD_M,
        augment=True,
        native_validation=True,
    )


def diverging_fields(left: TrainProtocol, right: TrainProtocol) -> set:
    return {
        f.name
        for f in fields(TrainProtocol)
        if getattr(left, f.name) != getattr(right, f.name)
    }


@dataclass(frozen=True)
class LrSearchRun:
    run_id: str
    learning_rate: float
    val_loss: float
    split: str = "validation"

    def __post_init__(self):
        if self.split != "validation":
            raise ValueError("lr search runs must only use the validation split")


@dataclass(frozen=True)
class LrSearchManifest:
    architecture: str
    runs: tuple = ()
    grid: tuple = LR_SEARCH_GRID

    def winner(self) -> LrSearchRun:
        return min(self.runs, key=lambda run: run.val_loss)

    def winner_at_edge(self) -> bool:
        """True when the best candidate is the lowest or the highest of the grid.

        The best rate may then lie outside the range searched. A grid with fewer
        than three points has no interior, so nothing can be said and this is
        False.
        """
        if len(self.grid) < 3:
            return False
        return self.winner().learning_rate in (min(self.grid), max(self.grid))