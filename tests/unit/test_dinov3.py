import numpy as np
import pytest
import timm
import torch

from cloudband.models.dinov3_upernet import (
    DINOV3_CONVNEXT_WEB_MODEL,
    DINOV3_NETWORKS,
    DINOV3_SAT_MODEL,
    Dinov3ConvNextUperNet,
    Dinov3UperNet,
    dinov3_splitter,
)
from cloudband.train import experiments
from cloudband.train.loop import build_learner, fit_protocol, group_multipliers
from cloudband.train.protocol import (
    L1C_BANDS,
    PROTOCOL_REVISION,
    RGB_BANDS,
    RGB_INDICES,
    TrainProtocol,
    dinov3_convnext_rgb_protocol,
    dinov3_rgb_protocol,
    ocm_l1c13_protocol,
    ocm_rgb_protocol,
    swin_l1c13_protocol,
    swin_rgb_protocol,
)


def tiny_model(layer_decay=0.8, backbone_lr_ratio=0.1):
    """The architecture of the real model at a size a test can train: 4 blocks of 64."""
    encoder = timm.create_model(
        "vit_small_patch16_dinov3", pretrained=False, num_classes=0,
        dynamic_img_size=True, depth=4, embed_dim=64, num_heads=2,
    )
    return Dinov3UperNet(
        encoder, layers=(0, 1, 2, 3), layer_decay=layer_decay,
        backbone_lr_ratio=backbone_lr_ratio,
    )


def test_the_encoder_is_the_satellite_dinov3_vit_large():
    config = timm.models.get_pretrained_cfg(DINOV3_SAT_MODEL)
    assert config.hf_hub_id == "timm/vit_large_patch16_dinov3.sat493m"
    assert DINOV3_SAT_MODEL.startswith("vit_large_patch16_dinov3")


@pytest.mark.parametrize("size", [64, 72, 231])
def test_the_output_has_the_input_size_even_when_it_is_not_a_multiple_of_32(size):
    model = tiny_model().eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, size, size)).shape == (2, 4, size, size)


def test_every_parameter_is_in_exactly_one_group_and_every_group_has_a_rate():
    model = tiny_model()
    groups = dinov3_splitter(model)
    ids = [id(p) for group in groups for p in group]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    assert len(groups) == len(model.lr_multipliers) == 1 + 4 + 1 + 1


def test_the_rate_falls_by_the_decay_from_the_last_block_down_to_the_embedding():
    model = tiny_model(layer_decay=0.8, backbone_lr_ratio=0.1)
    embedding, *blocks, norm, decoder = model.lr_multipliers
    assert decoder == 1.0
    assert blocks[-1] == pytest.approx(0.1) and norm == pytest.approx(0.1)
    for lower, upper in zip(blocks, blocks[1:]):
        assert lower == pytest.approx(0.8 * upper)
    assert embedding == pytest.approx(0.8 * blocks[0])
    assert embedding == pytest.approx(0.1 * 0.8 ** 4)


def test_the_rgb_protocols_change_only_the_input_from_the_13_band_ones():
    for rgb, l1c13 in ((ocm_rgb_protocol, ocm_l1c13_protocol), (swin_rgb_protocol, swin_l1c13_protocol)):
        new, old = rgb(3e-4), l1c13(3e-4)
        differ = {name for name in vars(old) if getattr(old, name) != getattr(new, name)}
        assert differ == {"run_id", "bands", "band_indices"}
        assert new.run_id.endswith(PROTOCOL_REVISION)
    assert RGB_BANDS == ("B04", "B03", "B02")
    assert tuple(L1C_BANDS[i] for i in RGB_INDICES) == RGB_BANDS


def test_the_dinov3_protocol_is_the_swin_rgb_one_with_layer_wise_rates():
    dinov3, swin = dinov3_rgb_protocol(1e-3), swin_rgb_protocol(1e-3)
    differ = {name for name in vars(swin) if getattr(swin, name) != getattr(dinov3, name)}
    assert differ == {"run_id", "architecture", "pretrained_source", "layer_decay", "backbone_lr_ratio"}
    assert (dinov3.layer_decay, dinov3.backbone_lr_ratio) == (0.8, 0.1)


def tiny_convnext(layer_decay=0.8, backbone_lr_ratio=0.1, depths=(1, 1, 4, 1)):
    """The ConvNeXt network at a size a test can train."""
    encoder = timm.create_model(
        "convnext_tiny.dinov3_lvd1689m", pretrained=False, num_classes=0,
        depths=depths, dims=(8, 16, 32, 64),
    )
    return Dinov3ConvNextUperNet(
        encoder, layer_decay=layer_decay, backbone_lr_ratio=backbone_lr_ratio
    )


def test_the_second_encoder_is_the_web_dinov3_convnext_large():
    config = timm.models.get_pretrained_cfg(DINOV3_CONVNEXT_WEB_MODEL)
    assert config.hf_hub_id == "timm/convnext_large.dinov3_lvd1689m"
    assert DINOV3_NETWORKS["dinov3_convnext"][0] == DINOV3_CONVNEXT_WEB_MODEL


@pytest.mark.parametrize("size", [64, 72, 231])
def test_the_convnext_output_has_the_input_size(size):
    model = tiny_convnext().eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, size, size)).shape == (2, 4, size, size)


def test_the_convnext_large_decays_over_the_12_groups_of_its_authors():
    model = tiny_convnext(depths=(3, 3, 27, 3))
    groups = dinov3_splitter(model)
    ids = [id(p) for group in groups for p in group]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    # stem, 12 groups, decoder
    assert len(groups) == len(model.lr_multipliers) == 1 + 12 + 1
    *encoder, decoder = model.lr_multipliers
    assert decoder == 1.0 and encoder[-1] == pytest.approx(0.1)
    for lower, upper in zip(encoder, encoder[1:]):
        assert lower == pytest.approx(0.8 * upper)
    owner = {id(p): i for i, group in enumerate(groups) for p in group}
    stages = model.encoder.stages
    for stage, group in ((stages[1], 2), (stages[2], 3), (stages[3], 12)):
        assert {owner[id(p)] for p in stage.downsample.parameters()} == {group}
    found = [{owner[id(p)] for p in block.parameters()} for block in stages[2].blocks]
    assert found == [{3 + i // 3} for i in range(27)]


def test_the_convnext_protocol_changes_only_the_encoder():
    convnext, vit = dinov3_convnext_rgb_protocol(1e-3), dinov3_rgb_protocol(1e-3)
    differ = {name for name in vars(vit) if getattr(vit, name) != getattr(convnext, name)}
    assert differ == {"run_id", "architecture", "pretrained_source"}


def test_the_rgb_experiment_has_two_dinov3_networks_and_its_own_cache():
    chosen = experiments.experiment("rgb")
    assert chosen.reader_bands == RGB_INDICES and chosen.levels == ("L1C",)
    assert [p.architecture for p in chosen.extra_protocols()] == ["dinov3", "dinov3_convnext"]
    assert experiments.experiment("l1c13").extra_protocols() == ()
    others = {e.cache_dir_name for name, e in experiments.EXPERIMENTS.items() if name != "rgb"}
    assert chosen.cache_dir_name not in others


def test_phase2_networks_adds_each_extra_network_with_its_own_builder(monkeypatch):
    from cloudband.models import dinov3_upernet
    from cloudband.train.schedule import phase2_networks

    built = []
    monkeypatch.setattr(
        dinov3_upernet, "build_from_protocol",
        lambda protocol, pretrained: built.append((protocol.architecture, pretrained)),
    )
    chosen = experiments.experiment("rgb")
    ocm, swin = chosen.protocols()
    plain = phase2_networks(ocm, swin, "ocm-dls", "swin-dls", pretrained=False)
    vit, convnext = chosen.extra_protocols()
    networks = phase2_networks(
        ocm, swin, "ocm-dls", "swin-dls", pretrained=False,
        extra=[(vit, "vit-dls"), (convnext, "convnext-dls")],
    )
    assert [n.label for n in networks[:-2]] == [n.label for n in plain]
    assert [n.dls for n in networks[-2:]] == ["vit-dls", "convnext-dls"]
    assert len({n.label for n in networks}) == len(networks)
    for network in networks[-2:]:
        network.builder()
    assert built == [("dinov3", False), ("dinov3_convnext", False)]


PATCH = 64


def fake_read_sample(table, index, crop_to_valid=True):
    from cloudband.datasets.cloudsen12 import Sample

    rng = np.random.default_rng(index)
    return Sample(
        identifier=f"scene-{index}",
        image=rng.integers(0, 10000, size=(3, PATCH, PATCH)).astype(np.int32),
        annotation=rng.integers(0, 4, size=(PATCH, PATCH)).astype(np.int32),
    )


def tiny_protocol(build=dinov3_rgb_protocol, **changes) -> TrainProtocol:
    from dataclasses import replace

    return replace(
        build(1e-3),
        frozen_epochs=1, unfrozen_epochs=1, effective_batch_size=4,
        min_gsd_m=100.0, max_gsd_m=100.0, augment=False, native_validation=False,
        mixed_precision=False, **changes,
    )


def tiny_learner(tmp_path, protocol, model=tiny_model):
    from cloudband.train.data import build_dataloaders

    dls = build_dataloaders(
        train_table=range(4), valid_table=range(2), micro_batch_size=2,
        read_sample=fake_read_sample, bands_selected=True,
    )
    learner = build_learner(dls, model(protocol.layer_decay, protocol.backbone_lr_ratio), protocol)
    learner.path = tmp_path
    return learner


@pytest.mark.parametrize(
    "build, model, first_layer",
    [(dinov3_rgb_protocol, tiny_model, "encoder.patch_embed"),
     (dinov3_convnext_rgb_protocol, tiny_convnext, "encoder.stem")],
)
def test_every_layer_trains_in_both_phases_at_its_own_rate(tmp_path, build, model, first_layer):
    protocol = tiny_protocol(build)
    learner = tiny_learner(tmp_path, protocol, model)
    before = {name: p.detach().clone() for name, p in learner.model.named_parameters()}

    rates = []

    from fastai.callback.core import Callback

    class Rates(Callback):
        order = 100

        def after_batch(self):
            if self.training:
                rates.append([h["lr"] for h in self.opt.hypers])

    fit_protocol(learner, protocol, seed=0, extra_cbs=(Rates(),))

    assert all(p.requires_grad for p in learner.model.parameters())
    moved = [
        name for name, p in learner.model.named_parameters()
        if not torch.equal(before[name], p.detach())
    ]
    assert any(name.startswith(first_layer) for name in moved)
    assert any(name.startswith("head.") for name in moved)
    multipliers = np.array(learner.model.lr_multipliers)
    for step in rates:
        assert np.allclose(np.array(step) / step[-1], multipliers)


def test_a_layer_wise_protocol_refuses_a_model_without_rates(tmp_path):
    from fastai.learner import Learner

    from cloudband.train.loss import build_loss

    protocol = tiny_protocol()
    model = torch.nn.Conv2d(3, 4, 1)
    learner = Learner(None, model, loss_func=build_loss())
    with pytest.raises(ValueError, match="lr_multipliers"):
        group_multipliers(learner, protocol)


def test_a_model_built_with_other_rates_is_refused(tmp_path):
    protocol = tiny_protocol()
    learner = tiny_learner(tmp_path, protocol)
    learner.model.layer_decay = 0.9
    with pytest.raises(ValueError, match="other layer-wise rates"):
        group_multipliers(learner, protocol)
