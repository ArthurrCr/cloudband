"""How sure the results of the article are: intervals and tests over counts already saved.

Every table gives a difference in points with two readings of its uncertainty:

- the 95% interval resamples the ROIs (products on KappaSet) and, for the networks trained
  here, the 5 seeds. The published versions are one set of weights each, so theirs covers
  the ROIs only;
- the p-value swaps the two models inside each ROI (operating_point.swap_test) and is
  adjusted with Holm over the tests of the table. It says nothing about the seeds.

A difference is "supported" when its interval leaves out 0 and its adjusted p is under 5%;
recall, which only says where the two operate, is not tested.
A difference that is not supported is not shown to be zero: "under 1 point" says whether
the whole interval is within one point of 0, the limit registered for cloud on 25/12/2026,
before the run (docs/artigos/artigo-1-avaliacao-cloudsen12.md). For any other row the same
limit was not registered beforehand.

The biases are those chosen on the validation split and are kept as they are in every
resample.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd

from cloudband.eval import operating_point as sweep
from cloudband.eval.phase2 import holm
from cloudband.pipelines import boa_price, kappaset, operating_point
from cloudband.pipelines.boa_price import CloudSweeps, PublishedSweeps
from cloudband.pipelines.kappaset import External
from cloudband.pipelines.l1c13_eval import FT_SUFFIX, LABELS, TRAINED
from cloudband.pipelines.operating_point import COMMON_RECALL, LOSS_NAMES, Sweeps
from cloudband.pipelines.phase2_eval import (
    PUBLISHED_VERSIONS,
    library_label,
    published_name,
)

INTERVAL_DRAWS = 10_000
LEVEL = 0.05
NEGLIGIBLE = 1.0
SHADOW, CLOUD, PUBLISHED, KAPPASET = (
    "shadow, 13 bands", "cloud, 13 bands", "shadow, OmniCloudMask", "shadow, KappaSet",
)


def _row(
    a: np.ndarray,
    b: np.ndarray,
    units: Sequence[str],
    same_networks: bool,
    absent: str = sweep.LEFT_OUT,
) -> pd.DataFrame:
    table = sweep.contrast(
        [(1, a), (-1, b)], units, draws=INTERVAL_DRAWS, share_seeds=same_networks, absent=absent
    ).loc[["recall", *sweep.TESTED]]
    table["p"] = sweep.swap_test(a, b, units, absent=absent)
    return table


def _verdicts(table: pd.DataFrame) -> pd.DataFrame:
    low, high = table["ci95 low"], table["ci95 high"]
    table["p holm"] = holm(table["p"])
    supported = ((low > 0) | (high < 0)) & (table["p holm"] < LEVEL)
    table["supported"] = supported.astype(object).where(table["p"].notna())
    table["under 1 point"] = (low > -NEGLIGIBLE) & (high < NEGLIGIBLE)
    return table


def _zero(biases: np.ndarray) -> int:
    return int(np.flatnonzero(biases == 0)[0])


def _with_and_without(
    validation: Sequence[np.ndarray],
    test: Sequence[np.ndarray],
    experiment: str = "shadow",
    absent: str = sweep.LEFT_OUT,
) -> tuple[np.ndarray, np.ndarray]:
    """The test counts of each seed at the bias of best median BOA on the validation, and
    without a bias."""
    positions = [
        int(np.flatnonzero(
            sweep.BIASES
            == sweep.best_bias(sweep.curve(v, sweep.BIASES, experiment, absent), "median BOA")
        )[0])
        for v in validation
    ]
    zero = [_zero(sweep.BIASES)] * len(test)
    return sweep.shadow_at(test, positions, experiment), sweep.shadow_at(test, zero, experiment)


def _trained(
    cloudsen12: Sweeps,
    cloud: CloudSweeps,
    model: str,
    experiment: str,
    absent: str = sweep.LEFT_OUT,
) -> tuple[np.ndarray, np.ndarray]:
    return _with_and_without(
        *(boa_price._counts(experiment, cloudsen12, cloud, model, split)
          for split in operating_point.SPLITS),
        experiment,
        absent,
    )


def _gains(
    cloudsen12: Sweeps,
    cloud: CloudSweeps,
    published: PublishedSweeps,
    external: External,
    absent: str = sweep.LEFT_OUT,
) -> Iterator[tuple[str, str, np.ndarray, np.ndarray, Sequence[str]]]:
    rois = operating_point._rois(cloudsen12)
    for setting, experiment in ((SHADOW, "shadow"), (CLOUD, "cloud")):
        for model in TRAINED:
            points = _trained(cloudsen12, cloud, model, experiment, absent)
            yield setting, LABELS[model], *points, rois
    for version in PUBLISHED_VERSIONS:
        counts = [
            [published[version, split].of(published_name(version))]
            for split in operating_point.SPLITS
        ]
        yield PUBLISHED, library_label(version), *_with_and_without(*counts, absent=absent), rois
    for model in TRAINED:
        validation = boa_price._counts("shadow", cloudsen12, cloud, model, "validation")
        test = [external.of(model, "", seed) for seed in kappaset.seeds()]
        points = _with_and_without(validation, test, absent=absent)
        yield KAPPASET, LABELS[model], *points, external.products


def table_gain(
    cloudsen12: Sweeps,
    cloud: CloudSweeps,
    published: PublishedSweeps,
    external: External,
    absent: str = sweep.LEFT_OUT,
) -> pd.DataFrame:
    """What the bias chosen on the validation changes on the test: cross-entropy networks in
    shadow and in cloud, the published versions, and the same networks and biases on
    KappaSet. absent says how the patches without the class count, both when the bias is
    chosen and when it is read."""
    tables = {
        (setting, model): _row(moved, still, units, same_networks=True, absent=absent)
        for setting, model, moved, still, units in _gains(
            cloudsen12, cloud, published, external, absent
        )
    }
    return _verdicts(pd.concat(tables, names=["setting", "model"]))


def table_shadow_minus_cloud(cloudsen12: Sweeps, cloud: CloudSweeps) -> pd.DataFrame:
    """The gain in shadow minus the gain in cloud, of the same networks on the same ROIs."""
    tables = {}
    for model in TRAINED:
        shadow, cloudy = (
            _trained(cloudsen12, cloud, model, experiment) for experiment in ("shadow", "cloud")
        )
        tables[LABELS[model]] = sweep.contrast(
            [(1, shadow[0]), (-1, shadow[1]), (-1, cloudy[0]), (1, cloudy[1])],
            operating_point._rois(cloudsen12), draws=INTERVAL_DRAWS, share_seeds=True,
        ).loc[["median BOA", "precision"]]
    return pd.concat(tables, names=["model"])


def table_equal_recall(
    cloudsen12: Sweeps,
    published: PublishedSweeps,
    external: External,
    absent: str = sweep.LEFT_OUT,
) -> pd.DataFrame:
    """Two models at the same shadow recall: a version minus the one before it, OCM minus
    Swin, and Focal Tversky minus cross entropy. Read the recall row first. absent changes
    the median BOA only: the recall that places the models is over all pixels."""
    rois = operating_point._rois(cloudsen12)
    loss, tables = LOSS_NAMES[FT_SUFFIX], {}
    for newer, older in zip(PUBLISHED_VERSIONS[1:], PUBLISHED_VERSIONS[:-1], strict=True):
        tables[PUBLISHED, f"{newer:.1f} - {older:.1f}"] = _row(
            *(boa_price._published_at(published, v, COMMON_RECALL) for v in (newer, older)),
            rois, same_networks=False, absent=absent,
        )
    for setting, placed, counts, units in (
        (SHADOW, operating_point._placed, cloudsen12, rois),
        (KAPPASET, kappaset._placed, external, external.products),
    ):
        tables[setting, "OCM - Swin"] = _row(
            *(placed(counts, model, "", COMMON_RECALL) for model in ("ocm", "swin")),
            units, same_networks=False, absent=absent,
        )
        for model in TRAINED:
            tables[setting, f"{loss} - {LOSS_NAMES['']}, {LABELS[model]}"] = _row(
                placed(counts, model, FT_SUFFIX, None), placed(counts, model, "", loss),
                units, same_networks=False, absent=absent,
            )
    return _verdicts(pd.concat(tables, names=["setting", "comparison"]))


def table_fall_with_share(
    cloudsen12: Sweeps, cloud: CloudSweeps, external: External
) -> pd.DataFrame:
    """How much the best bias falls from the patches where the class is rarest to those where
    it is most common, in the settings of boa_price.table_by_share."""
    rois, rows = operating_point._rois(cloudsen12), {}
    for model in TRAINED:
        sources = (
            ("shadow", boa_price._counts("shadow", cloudsen12, cloud, model, "test"), rois),
            ("shadow", [external.of(model, "", s) for s in kappaset.seeds()], external.products),
            ("cloud", boa_price._counts("cloud", cloudsen12, cloud, model, "test"), rois),
        )
        for setting, (experiment, counts, units) in zip(boa_price.SETTINGS, sources, strict=True):
            rows[setting, LABELS[model]] = sweep.fall_with_share(
                counts, units, sweep.BIASES, experiment
            )
    table = pd.DataFrame(rows).T.rename_axis(["setting", "network"])
    return table.sort_index(
        level="setting", key=lambda names: names.map(boa_price.SETTINGS.index),
        sort_remaining=False, kind="stable",
    )
