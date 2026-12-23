"""DINOv3 encoders + UPerNet, every layer trained: ViT-L/16 satellite and ConvNeXt-L web.

The first encoder is the DINOv3 ViT-L/16 distilled on SAT-493M, Maxar RGB imagery at 0.6 m
(timm `vit_large_patch16_dinov3.sat493m`, the weights Meta publishes under the DINOv3
license). It reads three bands, red, green and blue, in that order.

A plain ViT has one scale, 1/16 of the input. The UPerNet decoder, the same one the
Swin-T + UPerNet of the comparison uses (transformers `UperNetHead`), wants four. As in
ViTDet and BEiT, four evenly spaced blocks (6, 12, 18 and 24 of the 24) are taken with
the encoder's final norm and turned into a pyramid at 1/4, 1/8, 1/16 and 1/32 by two
transposed convolutions, one, none and a max-pool.

Nothing is frozen. The optimiser has one group of parameters per block (`dinov3_splitter`)
and `lr_multipliers` says the learning rate of each, relative to the rate the protocol
searches, which is the decoder's (DIVERGENCES D22):

- decoder (pyramid and UPerNet): 1;
- the encoder's last block and its final norm: `backbone_lr_ratio` (0.1);
- each block below: the rate of the block above times `layer_decay` (0.8);
- the patch embedding and the class and register tokens: the rate below the first block.

The second encoder is the DINOv3 ConvNeXt-L distilled on LVD-1689M, web images (timm
`convnext_large.dinov3_lvd1689m`). It has four scales of its own, 1/4 to 1/32, so there is
no pyramid: each stage goes to the same decoder through a new LayerNorm, as in ConvNeXt's
own UPerNet. Its rates fall by the same rule over the 12 groups that ConvNeXt's authors
decay over (`get_num_layer_layer_wise` in their repository) instead of its 36 blocks:
the first stage, the second, the 27 blocks of the third in threes, and the fourth; each
downsampling layer goes with the first group of its stage, and the stem comes below.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import UperNetConfig
from transformers.models.upernet.modeling_upernet import UperNetHead

DINOV3_SAT_MODEL = "vit_large_patch16_dinov3.sat493m"
DINOV3_LAYERS = (5, 11, 17, 23)
DINOV3_CONVNEXT_WEB_MODEL = "convnext_large.dinov3_lvd1689m"
# Blocks of the third ConvNeXt stage that share a learning rate.
CONVNEXT_BLOCKS_PER_GROUP = 3
INPUT_CHANNELS = 3
OUTPUT_CLASSES = 4
UPERNET_POOL_SCALES = (1, 2, 3, 6)
# Side of the input in pixels must divide by the patch (16) and by the 1/32 level of
# the pyramid, so the input is padded to a multiple of 32 and the logits cut back.
INPUT_MULTIPLE = 32
LAYER_DECAY = 0.8
BACKBONE_LR_RATIO = 0.1


def build_dinov3_encoder(pretrained: bool = True, model_name: str = DINOV3_SAT_MODEL):
    """The DINOv3 ViT without its classifier, taking images of any size."""
    import timm

    return timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=0,
        dynamic_img_size=True,
    )


def _upernet_head(channels: list[int], num_classes: int) -> UperNetHead:
    config = UperNetConfig(
        pool_scales=list(UPERNET_POOL_SCALES),
        use_auxiliary_head=False,
        num_labels=num_classes,
    )
    return UperNetHead(config, in_channels=channels)


def _pad(x: torch.Tensor) -> torch.Tensor:
    """Pad right and bottom to a multiple of 32 with zero, the mean after the dynamic
    Z-score and the value no-data gets."""
    pad_h = -x.shape[-2] % INPUT_MULTIPLE
    pad_w = -x.shape[-1] % INPUT_MULTIPLE
    return F.pad(x, (0, pad_w, 0, pad_h)) if pad_h or pad_w else x


def _to_size(logits: torch.Tensor, padded: torch.Size, original: torch.Size) -> torch.Tensor:
    logits = F.interpolate(logits, size=padded[-2:], mode="bilinear", align_corners=False)
    return logits[..., : original[-2], : original[-1]]


def _pyramid(dim: int) -> nn.ModuleList:
    """From the single 1/16 scale of the ViT to 1/4, 1/8, 1/16 and 1/32."""
    return nn.ModuleList([
        nn.Sequential(
            nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2),
        ),
        nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2),
        nn.Identity(),
        nn.MaxPool2d(kernel_size=2, stride=2),
    ])


class Dinov3UperNet(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        layers: tuple[int, ...] = DINOV3_LAYERS,
        num_classes: int = OUTPUT_CLASSES,
        layer_decay: float = LAYER_DECAY,
        backbone_lr_ratio: float = BACKBONE_LR_RATIO,
    ) -> None:
        super().__init__()
        if len(layers) != 4:
            raise ValueError("the UPerNet decoder takes four levels")
        self.encoder = encoder
        self.layers = tuple(layers)
        self.layer_decay = layer_decay
        self.backbone_lr_ratio = backbone_lr_ratio
        dim = encoder.embed_dim
        self.pyramid = _pyramid(dim)
        self.head = _upernet_head([dim] * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = _pad(x)
        features = self.encoder.forward_intermediates(
            padded,
            indices=list(self.layers),
            norm=True,
            output_fmt="NCHW",
            intermediates_only=True,
        )
        levels = [step(feature) for step, feature in zip(self.pyramid, features)]
        return _to_size(self.head(levels), padded.shape, x.shape)

    def parameter_groups(self) -> list[list[nn.Parameter]]:
        """Embedding, the blocks from first to last, final norm, decoder: in that order."""
        encoder = self.encoder
        blocks = list(encoder.blocks)
        in_blocks = {id(p) for block in blocks for p in block.parameters()}
        in_norm = {id(p) for p in encoder.norm.parameters()}
        embedding = [
            p for p in encoder.parameters() if id(p) not in in_blocks and id(p) not in in_norm
        ]
        groups = [embedding]
        groups += [list(block.parameters()) for block in blocks]
        groups.append(list(encoder.norm.parameters()))
        groups.append(list(self.pyramid.parameters()) + list(self.head.parameters()))
        return groups

    @property
    def lr_multipliers(self) -> list[float]:
        """The learning rate of each group of parameter_groups, relative to the decoder's."""
        depth = len(self.encoder.blocks)
        top = self.backbone_lr_ratio
        blocks = [top * self.layer_decay ** (depth - 1 - i) for i in range(depth)]
        embedding = blocks[0] * self.layer_decay
        return [embedding, *blocks, top, 1.0]


class Dinov3ConvNextUperNet(nn.Module):
    """A ConvNeXt with DINOv3 weights and the UPerNet decoder on its four stages."""

    def __init__(
        self,
        encoder: nn.Module,
        num_classes: int = OUTPUT_CLASSES,
        layer_decay: float = LAYER_DECAY,
        backbone_lr_ratio: float = BACKBONE_LR_RATIO,
    ) -> None:
        super().__init__()
        from timm.layers import LayerNorm2d

        encoder.head = nn.Identity()  # pooling and final norm of the classifier, unused here
        self.encoder = encoder
        self.layer_decay = layer_decay
        self.backbone_lr_ratio = backbone_lr_ratio
        channels = [stage["num_chs"] for stage in encoder.feature_info]
        if len(channels) != 4:
            raise ValueError("the UPerNet decoder takes four levels")
        self.norms = nn.ModuleList([LayerNorm2d(width) for width in channels])
        self.head = _upernet_head(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = _pad(x)
        features = self.encoder.forward_intermediates(padded, intermediates_only=True)
        levels = [norm(feature) for norm, feature in zip(self.norms, features, strict=True)]
        return _to_size(self.head(levels), padded.shape, x.shape)

    def parameter_groups(self) -> list[list[nn.Parameter]]:
        """Stem, the encoder's groups from first to last, decoder: in that order."""
        first, second, third, fourth = self.encoder.stages
        groups = [list(self.encoder.stem.parameters())]
        groups += [list(first.parameters()), list(second.parameters())]
        for start in range(0, len(third.blocks), CONVNEXT_BLOCKS_PER_GROUP):
            blocks = third.blocks[start : start + CONVNEXT_BLOCKS_PER_GROUP]
            groups.append([p for block in blocks for p in block.parameters()])
            if start == 0:
                groups[-1] += list(third.downsample.parameters())
        groups.append(list(fourth.parameters()))
        groups.append(list(self.norms.parameters()) + list(self.head.parameters()))
        return groups

    @property
    def lr_multipliers(self) -> list[float]:
        """The learning rate of each group of parameter_groups, relative to the decoder's."""
        depth = len(self.parameter_groups()) - 1
        encoder = [
            self.backbone_lr_ratio * self.layer_decay ** (depth - 1 - i) for i in range(depth)
        ]
        return [*encoder, 1.0]


def dinov3_splitter(model: nn.Module) -> list[list[nn.Parameter]]:
    """fastai splitter: one optimiser group per entry of the model's lr_multipliers."""
    return model.parameter_groups()


def build_dinov3_upernet(
    pretrained: bool = True,
    in_chans: int = INPUT_CHANNELS,
    layer_decay: float = LAYER_DECAY,
    backbone_lr_ratio: float = BACKBONE_LR_RATIO,
) -> Dinov3UperNet:
    """DINOv3 ViT-L/16 (SAT-493M) + UPerNet over red, green and blue."""
    if in_chans != INPUT_CHANNELS:
        raise ValueError("the DINOv3 encoders read three bands: red, green, blue")
    return Dinov3UperNet(
        build_dinov3_encoder(pretrained=pretrained),
        layer_decay=layer_decay,
        backbone_lr_ratio=backbone_lr_ratio,
    )


def build_dinov3_convnext_upernet(
    pretrained: bool = True,
    in_chans: int = INPUT_CHANNELS,
    layer_decay: float = LAYER_DECAY,
    backbone_lr_ratio: float = BACKBONE_LR_RATIO,
) -> Dinov3ConvNextUperNet:
    """DINOv3 ConvNeXt-L (LVD-1689M, web images) + UPerNet over red, green and blue."""
    import timm

    if in_chans != INPUT_CHANNELS:
        raise ValueError("the DINOv3 encoders read three bands: red, green, blue")
    return Dinov3ConvNextUperNet(
        timm.create_model(DINOV3_CONVNEXT_WEB_MODEL, pretrained=pretrained, num_classes=0),
        layer_decay=layer_decay,
        backbone_lr_ratio=backbone_lr_ratio,
    )


# By TrainProtocol.architecture: the timm weights and the function that builds the model.
DINOV3_NETWORKS = {
    "dinov3": (DINOV3_SAT_MODEL, build_dinov3_upernet),
    "dinov3_convnext": (DINOV3_CONVNEXT_WEB_MODEL, build_dinov3_convnext_upernet),
}


def build_from_protocol(protocol, pretrained: bool = True) -> nn.Module:
    """The DINOv3 network of a protocol, with the protocol's layer-wise rates."""
    _, build = DINOV3_NETWORKS[protocol.architecture]
    return build(
        pretrained=pretrained,
        in_chans=len(protocol.bands),
        layer_decay=protocol.layer_decay,
        backbone_lr_ratio=protocol.backbone_lr_ratio,
    )
