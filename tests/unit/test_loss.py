import torch

from cloudband.datasets.cloudsen12 import NODATA_VALUE
from cloudband.train.loss import build_loss


def test_build_loss_ignores_nodata_pixels():
    loss = build_loss()
    preds = torch.zeros(1, 4, 2, 2)
    preds[0, 0] = 10.0

    targets_all_correct = torch.zeros(1, 2, 2, dtype=torch.long)
    targets_with_nodata = targets_all_correct.clone()
    targets_with_nodata[0, 0, 0] = NODATA_VALUE

    loss_all_correct = loss(preds, targets_all_correct)
    loss_with_nodata = loss(preds, targets_with_nodata)

    assert torch.isclose(loss_all_correct, loss_with_nodata, atol=1e-5)


def test_build_loss_raises_without_ignore_index_on_the_same_batch():
    plain_loss = build_loss(ignore_index=-100)
    preds = torch.zeros(1, 4, 2, 2)
    targets = torch.zeros(1, 2, 2, dtype=torch.long)
    targets[0, 0, 0] = NODATA_VALUE

    try:
        plain_loss(preds, targets)
        raised = False
    except IndexError:
        raised = True

    assert raised

def _old_focal_tversky(logits, targets, alpha=0.3, beta=0.7, gamma=0.75, smooth=1e-5):
    """The formula of the earlier repository (losses/segmentation.py there), as the reference."""
    probs = torch.softmax(logits, dim=1)
    onehot = torch.nn.functional.one_hot(targets, logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    tp = (probs * onehot).sum(dims)
    fp = (probs * (1 - onehot)).sum(dims)
    fn = ((1 - probs) * onehot).sum(dims)
    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return ((1 - tversky) ** gamma).mean()


def test_focal_tversky_matches_the_earlier_formula_without_nodata():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 8, 8)
    targets = torch.randint(0, 4, (2, 8, 8))
    ours = build_loss("focal_tversky")(logits, targets)
    assert torch.isclose(ours, _old_focal_tversky(logits, targets), atol=1e-6)


def test_focal_tversky_leaves_nodata_pixels_out_of_every_sum():
    torch.manual_seed(1)
    logits = torch.randn(1, 4, 6, 6)
    targets = torch.randint(0, 4, (1, 6, 6))
    padded_logits = torch.cat([logits, torch.randn(1, 4, 6, 3) * 5], dim=3)
    padded_targets = torch.cat(
        [targets, torch.full((1, 6, 3), NODATA_VALUE, dtype=torch.long)], dim=2
    )
    loss = build_loss("focal_tversky")
    assert torch.isclose(loss(padded_logits, padded_targets), loss(logits, targets), atol=1e-6)


def test_focal_tversky_is_lower_for_better_predictions_and_has_gradients():
    targets = torch.randint(0, 4, (2, 8, 8))
    good = torch.nn.functional.one_hot(targets, 4).permute(0, 3, 1, 2).float() * 8
    bad = torch.zeros_like(good, requires_grad=True)
    loss = build_loss("focal_tversky")
    assert loss(good, targets) < loss(bad, targets)
    loss(bad, targets).backward()
    assert torch.isfinite(bad.grad).all() and bad.grad.abs().sum() > 0


def test_focal_tversky_accepts_half_precision_logits():
    logits = torch.randn(1, 4, 4, 4).half()
    targets = torch.randint(0, 4, (1, 4, 4))
    value = build_loss("focal_tversky")(logits, targets)
    assert value.dtype == torch.float32 and torch.isfinite(value)


def test_unknown_loss_names_are_refused():
    import pytest

    with pytest.raises(ValueError, match="unknown loss"):
        build_loss("dice")
