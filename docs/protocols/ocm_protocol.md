# OmniCloudMask protocol

Source: Wright, N. et al. (2025). Training sensor-agnostic deep learning models for remote
sensing: achieving state-of-the-art cloud and cloud shadow identification with OmniCloudMask.
Remote Sensing of Environment 322, 114694. Open access, CC BY.

Code: github.com/DPIRD-DMA/OmniCloudMask (MIT). Package on PyPI.

Status column: `stated` is literal in the paper, `inferred` is a reading not stated outright,
`absent` is unspecified.

## Metric and experiments

Section 2.5, Eq. 4:

    PA  = TP / (TP + FN)
    BOA = 0.5 * ( PA + TN / (TN + FP) )

Binary balanced accuracy. Identical to Eq. 6 of the STUPmask paper; both cite Skakun et al.
(2022).

Three one-vs-rest experiments: clear, cloud, shadow. When scoring one class, the other two are
merged into the negative class.

Section 2.3: thick and thin cloud are merged into a single cloud class for evaluation. The
model emits four classes, the evaluation uses three.

Eq. 3 contains a typo, writing `OA = (TP + FN)/...` where it should read `TP + TN`. The
implementation is validated against sklearn and against the published confusion matrices rather
than the printed formulas. See D10.

## Bands

Section 2.7 is literal: trained on B04 (red, 10 m), B03 (green, 10 m) and B8A (NIR, 20 m),
selected by an iterative process where other channels were removed from the training set and
only those whose removal degraded performance were kept.

B8A is the outcome of channel selection. The package documentation separately notes that B8A
is loaded rather than B08 because the 20 m file is smaller; that describes the loader, not the
model. See `docs/protocols/DIVERGENCES.md` D8.

OCM uses B8A at 864.5 nm while STUPmask most likely uses B08 at 840 nm. These are two distinct
R-G-NIR combinations among the 286, each canonised by a different paper. Track both separately
in the ranking.

Zero-based positions in the CloudSEN12+ L1C stack: B04 is 3, B03 is 2, B8A is 8. Verified
against the band table in the collection card and pinned in `pipelines/phase0.py`.

## Training data

Section 2.3: CloudSEN12, splits of 8,490 train / 535 validation / 975 test. Each patch ships at
both L1C and L2A processing levels and both were used, giving 16,980 training and 1,070
validation patches.

## Preprocessing

| Item | Value |
| --- | --- |
| Canvas | 509x509 native. No resize to 512 |
| Normalisation | Dynamic Z-score: mean and standard deviation per input and per channel |
| No-data | Excluded from the statistics, then set to zero |
| Mixed resolution | Random per-batch resampling, 9 m (565 px) to 50 m (102 px), bilinear |

The paper never mentions 512. That figure belongs to two other places: STUPmask resizes 509 to
512 by bilinear interpolation because Swin needs dimensions divisible by 32, and CloudSEN12+
stores patches on a 512 canvas padded with zeros on the left and bottom sides.

Section 2.2 justifies mixed resolution by the ability of CNN based models to process arbitrary
input sizes. Swin is not a CNN. See ADR-0023, which narrows the range to 9-22 m for both
architectures.

## Training

| Item | Value |
| --- | --- |
| Framework | Fastai `fine_tune` |
| Epochs | 50 frozen plus 50 unfrozen |
| Initial learning rate | 0.005 |
| Batch | 4 with gradient accumulation 32; effective 128 if 32 is steps, 32 if it is fastai's `n_acc` (DIVERGENCES D20) |
| Loss | Cross entropy |
| Checkpoint | Not found in the passages checked; the paper reports the final validation loss, 0.29 RegNetY and 0.26 ConvNeXtV2 (D20) |
| Architecture | Two Fastai Dynamic U-Nets |
| Backbones | RegNetY 004 and ConvNeXtV2 nano, ImageNet weights from timm |
| Ensemble | Soft voting, mean predicted confidence per pixel and class |
| Runtime | 25 h on a Ryzen 5950X and an RTX 4090 |

Augmentations, section 2.9:

| Augmentation | Probability | Detail |
| --- | --- | --- |
| Image tear | 10 % per batch | Shifts part of the image and its label by 0-10 px |
| Random rectangle | 60 % per batch | Random fill value, not zero; one, two or three channels; label unchanged |
| Scene edge | 10 % per batch | Zeros along the edge, label deliberately unchanged |
| Rotations and flips | 100 % | 0/90/180/270 plus vertical and horizontal flips |

The training protocol is fully specified here, in contrast to roughly 30 % for STUPmask. The
epochs, learning rate, batch and resolution range above are quoted from the paper in
`configuracoes_de_treino.md`, section 4.2, checked on 04/12/2026.

## Inference

Inference has no random component, so there is no seed. The configuration below must be
recorded with every result.

| Parameter | Package default | Effect |
| --- | --- | --- |
| `patch_size` | 1000 | Tile size a large scene is split into before inference |
| `patch_overlap` | 300 | Borders of overlapping tiles reconciled by gradient merging |
| `inference_dtype` | float32 | Changes marginal pixels |
| `model_version` | latest available | Distinct weight sets |
| Ensemble | Two models | Disabling changes the result |

Tiling is a separate mechanism from the mixed resolution resampling used during training. The
defaults suit a full Sentinel-2 scene of 10,980 px and have no effect on a 509 px patch, which
fits in a single tile: the package reduces them to 509 and 254 and emits a warning. Passing
`patch_size=509, patch_overlap=0` for CloudSEN12+ patches produces the same result and lets the
manifest record what actually ran.

Model versions 1.0 to 3.0 require fastai to be installed. Version 1.0 produced the values
reported in the paper, but those weights no longer load: `torch.load` raises
`ModuleNotFoundError: No module named 'torch.utils.serialization'` on a current PyTorch. See
`docs/protocols/DIVERGENCES.md` D13. Every run in this project uses package 1.7.0 with the
latest weights, which makes the collections comparable to each other but not to the paper.

## Fidelity targets

Two distinct references, both verifiable, both measured on PixBox Sentinel-2.

Paper, Table A.1:

| Class | TP | TN | FP | FN | BOA |
| --- | --- | --- | --- | --- | --- |
| clear | 7,791 | 8,186 | 868 | 506 | 92.2 % |
| cloud | 7,170 | 8,683 | 499 | 999 | 91.2 % |
| shadow | 778 | 15,860 | 245 | 468 | 80.5 % |

Reference notebook in the repository, OCM 1.7.0, same dataset:

| Class | TP | TN | FP | FN | BOA |
| --- | --- | --- | --- | --- | --- |
| clear | 7,837 | 8,184 | 870 | 460 | 92.42 % |
| cloud | 7,185 | 8,731 | 451 | 984 | 91.52 % |
| shadow | 798 | 15,895 | 210 | 448 | 81.37 % |

Drift of +0.22, +0.32 and +0.87 percentage points. The paper values require model version 1.0,
which needs fastai installed. Pin `omnicloudmask==1.7.0` and state which target applies to a
given run.

Paper, PixBox Landsat 8, Table A.2: clear 91.5 %, cloud 91.5 %, shadow 75.2 %, over 18,830
pixels. That total confirms the Zenodo record against the 20,500 cited by CMIX.

All fifteen matrices are parametrised cases in `tests/contract/test_metrics.py`.

### Verified reproduction

Package 1.7.0, latest weights, run over the 28 available scenes. The absent scene leaves 16,801
scorable pixels. Reference positives per class come out at 8,148 clear, 7,823 cloud and 1,164
shadow, matching the published counts minus the dropped pixels exactly.

| Class | TP | TN | FP | FN | BOA | Notebook 1.7.0 | Difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 7,690 | 7,815 | 838 | 458 | 92.35 % | 92.42 % | -0.07 |
| cloud | 6,899 | 8,530 | 448 | 924 | 91.60 % | 91.52 % | +0.08 |
| shadow | 759 | 15,470 | 167 | 405 | 82.07 % | 81.37 % | +0.70 |

All three fall inside the tolerance band the missing scene implies: clear 91.53 to 93.29, cloud
89.40 to 93.47, shadow 78.08 to 83.63. The band was computed before the run, from the published
matrices with the dropped pixels counted first as all correct and then as all incorrect.

Shadow carries the largest deviation, which follows from the loss falling unevenly: the missing
scene holds 6.58 % of all shadow pixels against 4.24 % of cloud.

Shadow sensitivity is 65.21 % against specificity above 99 %. The same asymmetry appears on the
CloudSEN12+ run and is described in the paper, so the failure mode reproduces across three
independent collections.

The paper reports results on three test sets only: PixBox Sentinel-2, PixBox Landsat 8 and a
PlanetScope collection of 5,223 hand-labelled pixels at 96.9 / 98.8 / 97.4. All three sit
outside the training domain, which is what the sensor-agnostic claim rests on.

No result is published on the CloudSEN12 test split, because CloudSEN12 is the training set. A
CloudSEN12+ run therefore has no published target and cannot be a fidelity check. It measures
in-domain performance, which nobody has reported.

Fidelity against the published values requires PixBox and nothing else. It needs the 29
Sentinel-2 L1C products the pixel indices address.

## In-domain baseline on CloudSEN12+

Measured with package 1.7.0, latest weights, over the 975 test patches of the high quality p509
subset, 252,603,975 pixels. The three reference classes partition the pixels exactly.

| Class | TP | TN | FP | FN | Sensitivity | Specificity | BOA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 127,851,868 | 110,577,526 | 8,067,248 | 6,107,333 | 95.44 | 93.20 | 94.32 |
| cloud | 87,421,283 | 150,704,234 | 7,383,521 | 7,094,937 | 92.49 | 95.33 | 93.91 |
| shadow | 18,682,841 | 225,278,207 | 3,197,214 | 5,445,713 | 77.43 | 98.60 | 88.02 |

Reference composition: 53.03 % clear, 37.42 % cloud, 9.55 % shadow.

Shadow fails by omission, not by false alarm: specificity 98.60 against sensitivity 77.43. The
paper reports the same asymmetry on its own test sets, describing producer accuracy for shadow
as a relative weak point driven by false negatives. The behaviour reproduces on a different
collection.

Against the PixBox values the differences are +1.90, +2.39 and +6.65 percentage points. These
are not improvements: CloudSEN12 is inside the training domain and PixBox is not, and the
populations differ in geography and class balance.

## Model versions after the paper

No paper covers the weight versions released after the 2025 publication. The model changelog and
the v4 training dataset card document what changed.

### Version history

| Version | Backbones | Framework | Training datasets |
| --- | --- | --- | --- |
| V1 | regnety_004, convnextv2_nano | fastai + timm | CloudSEN12 High |
| V2 | regnety_004, edgenext_small | fastai + timm | CloudSEN12 High |
| V3 | regnety_004, edgenext_small | fastai + timm | + KappaSet, PC, SR, hard negatives |
| V4 | regnety_004, edgenext_small | smp + timm | + Scribble, 2k, OCM Scribble |

V1 is the baseline release supporting the paper. V2 changed the second backbone and introduced
what the changelog calls random interpolation, on the same training data. V3 expanded the data.
V4 moved to segmentation-models-pytorch with smaller and faster models and expanded the data
again.

The change at V2 is isolated: architecture and one training technique moved while the data stayed
fixed. Any gain over the published values therefore cannot be attributed to data volume alone.

V3 and later were additionally trained on Sentinel-2 imagery super-resolved 2x, which extends the
supported inference range down to 5 m. The documentation notes that 5 m is no more accurate than
10 m; it only widens the range of imagery the model accepts.

What random interpolation means (checked on 22/11/2026). The authors' training code
(`training/augs.py`, class `BatchResample`, repository at commit `42f509e` of 19/11/2026) draws,
for every batch, the interpolation of the image between `bilinear` and `nearest`, and, when it
draws bilinear, also whether to apply antialiasing. The label is always resized by nearest
neighbour. The class docstring says so, and `MODEL_CHANGELOG.md` puts the change at V2
("Introduced random interpolation for improved robustness"). So the scale was already random in
the paper; what became random at V2 is the interpolation method. The first public notebook
(commit `8df79b6`, committed an hour after the V2 weights on 17/06/2025) already has this
`BatchResample`, so the random interpolation is seen in code of the V2 date, not only inferred
from the changelog (DIVERGENCES D20).

The same notebook also widens the scale range to 0.07 to 1.11 of the native scale, with a plateau
distribution between 0.33 and 1.0 (`BatchResample(max_scale=1.111, min_scale=0.07,
plateau_min=0.33, plateau_max=1.0)`). The changelog does not say at which version that came in.

### Version 4 training data

Version 1.0, the paper: 16,980 patches, CloudSEN12 high train split at L1C and L2A.

Version 4.0: 103,548 image-label pairs, of which 100,528 train, 1,070 validation and 1,950 test.
That is 5.9 times the training data of the paper.

| Source | Images | Level | Loss weight |
| --- | --- | --- | --- |
| CloudSEN12 high | 16,980 | L1C + L2A | 1.0 |
| CloudSEN12 scribble | 20,000 | L1C + L2A | 1.0 |
| CloudSEN12 2k | 1,694 | L1C + L2A | 0.8 |
| CloudSEN12 planetary computer | 8,403 | L2A | 1.0 |
| CloudSEN12 super resolution tiles | 33,960 | L1C | 1.1 |
| CloudSEN12 super resolution raw | 8,490 | L1C | 1.0 |
| Kappaset | 9,250 | L1C | 0.2 |
| OCM hard negative | 920 | L2A | 0.7 |
| OCM scribble | 831 | L2A | 1.1 |

The counts sum to 100,528 training pairs, 72,547 L1C and 31,001 L2A, matching the totals on the
card.

Of the training data, 67,833 pairs or 67.5 % derive from the same 8,490 CloudSEN12 high labels
through reprocessing: re-downloaded L2A from Planetary Computer, and 2x ESRGAN super-resolution
stored both tiled and raw. The remaining 32,695 pairs or 32.5 % come from sources the paper did
not use.

OCM hard negative is 920 cloud-free scenes the model had previously misclassified as cloudy,
labelled entirely clear and curated for cloud-like surfaces such as snow, sand and haze. Loss
weights range from 0.2 for Kappaset to 1.1 for super-resolution tiles and OCM scribble.

### Held-out splits

The card states that the CloudSEN12 validation and test splits are used only for evaluation and
never for training. The counts confirm it: 1,070 validation is 535 patches at two processing
levels, and 1,950 test is 975 at two levels, matching the published splits. The high-quality test
patches themselves are therefore not in the V4 training data. The card also counts CloudSEN12
scribble and 2k patches from their train, validation and test splits as training data; whether
those share ROIs with the high-quality test patches was checked on 26/12/2026: five patches do (DIVERGENCES D20).

### Training protocol

The hyperparameters in the Training section above are the V1 protocol, which is the paper. The
changelog records no training settings for V2 to V4. The public notebooks committed with the V2
and V3 weights give 15 + 15 epochs, `base_lr = 0.001` and a batch of 10 accumulated to 128
samples, with the later augmentations; nothing documents the V4 training. The table of every
version, with its source, is in `configuracoes_de_treino.md`.

**Our choice: V1, without the random interpolation of V2** (decision recorded on 22/11/2026).
This project trains with the paper's recipe, which is V1. The multi-resolution step draws a GSD
uniformly between 9 and 22 m (ADR-0023 D1) and always resizes the image bilinearly, without
antialiasing, and the label by nearest neighbour (`train/loop.py`, `resize_image` and
`resize_annotation`). It does not draw the interpolation method, and it does not use the wider
plateau range of the current notebook. The reasons:

- the paper is the only version whose training is fully specified; V2 changed the second
  backbone and the interpolation at once, with no ablation of either;
- the same rule already left out the other additions found only in the authors' later code
  (DIVERGENCES D16);
- the choice is the same for OCM and Swin, so it does not favour either architecture in the
  comparison.

Consequence: the library versions 2.0 to 4.0 trained with random interpolation and our models
did not. This is one more difference between them and our models, on top of data and backbone
(DIVERGENCES D14). Random interpolation is meant to make the model robust to other resolutions and
resampling; our test is scored at the native 10 m without any resampling, so how much of the gap
to the library versions it explains is not known.

### Consequence for this project

Any comparison against a model trained on the paper protocol must use a model trained the same
way, not the v4 weights. Training on 16,980 patches and comparing against one trained on 100,528
measures data volume, not architecture. ADR-0023 requires both phase 2 models to be trained by
this project for that reason.

## In-domain and Landsat baselines

Every figure below comes from package 1.7.0 with the latest weights, so the three collections
are comparable to each other. They are not comparable to the paper, which used version 1.0.

| Collection | Pixels | clear | cloud | shadow |
| --- | --- | --- | --- | --- |
| PixBox Sentinel-2, 28 scenes | 16,801 | 92.35 | 91.60 | 82.07 |
| PixBox Landsat 8, 11 scenes | 18,830 | 96.47 | 96.35 | 83.64 |
| CloudSEN12+ test, 975 patches | 252,603,975 | 94.32 | 93.91 | 88.02 |

Landsat 8 confusion matrix:

| Class | TP | TN | FP | FN | Sensitivity | Specificity | BOA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 12,322 | 6,031 | 434 | 43 | 99.65 | 93.29 | 96.47 |
| cloud | 5,088 | 13,329 | 23 | 390 | 92.88 | 99.83 | 96.35 |
| shadow | 941 | 17,412 | 22 | 455 | 67.41 | 99.87 | 83.64 |

Reference positives come out at 12,365 clear, 5,478 cloud and 1,396 shadow, matching the
published counts exactly, so the label mapping is confirmed.

The Landsat result sits 5.02, 4.89 and 8.42 percentage points above the published values. The
gain is almost entirely in sensitivity rather than specificity: shadow rises from 50.86 % to
67.41 % and cloud from 83.72 % to 92.88 %, while specificity moves by less than a point. Missed
detections are the failure mode the paper describes, and the newer weights address it. The gain
is far larger here than the 0.22 to 0.87 points seen on Sentinel-2, which is consistent with
Landsat sitting outside the training domain, where there is more room to improve.

The Landsat collection is focused on Northern European coastal areas, so its absolute values are
not comparable to the globally distributed collections.

## PixBox labels

Two independent integer attributes. A pixel can be both cloud and cloud shadow.

Sentinel-2, columns `CLOUD_CHARACTERISTICS_ID` and `SHADOW_ID`:

- cloud ids 2, 3, 4, 5, 6, 8, 9, 10, 11, 12; not cloud ids 0, 1, 7
- shadow id 3; not shadow ids 0, 1, 2, 4. Topographic shadow and shadow above cloud count as
  negatives: they are shadow, but not cloud shadow
- clear is the conjunction of both negatives, not the complement of the other two classes

Totals: 17,351 pixels, 8,297 clear, 8,169 cloud, 1,246 shadow, and 361 pixels labelled both
cloud and shadow. The three counts sum to more than the total, which is expected.

`PIXEL_X` and `PIXEL_Y` index the scene raster directly, so no coregistration step is needed.
The reference notebook carries the mapping from the 29 `PRODUCT_ID` values to L1C product names,
which the CSV does not; that mapping is the acquisition manifest.

Landsat 8 class ids are unverified. See `docs/OPEN_ISSUES.md`.

## CloudSEN12+ labels

Dense and exclusive: every pixel carries one of clear 0, thick cloud 1, thin cloud 2, cloud
shadow 3. Unlike PixBox, cloud and shadow never overlap. The reserved value 99 marks no data and
appears in scribble and nolabel patches.

The class codes were confirmed against OCM predictions on two patches, one dominated by thin
cloud and one by shadow. Reference and prediction agree within 1.9 % and 2.4 % of pixels
respectively and identify the same dominant class, which no misaligned coding would produce.

The high quality p509 subset holds exactly 8,490 train, 975 test and 535 validation patches over
2,000 ROIs, five patches each. Every ROI sits entirely within one split, so the published split
carries no spatial leakage between train and test. Grouped cross-validation is still required
within a split.

Balanced accuracy is undefined for a class absent from a scene, since specificity has no
denominator. Across the 975 test patches the annotator percentages imply 705 scenes with a
defined clear value, 767 for cloud and 655 for shadow. A paired test runs on those counts, not
on 975.

## Statistical caveat from the authors

Section 4 states that the test datasets were not generated through a probability sampling
design, which prevents computing the variance of the performance estimates and limits
statistical comparison between models.

Consequence: PixBox numbers are descriptive only, with no Wilcoxon test. Inferential comparison
is restricted to the CloudSEN12+ test split, where the scene is a well defined unit, subject to
the pairable counts above.

The authors note that a global, multi-sensor test set built on a probability sampling design
following Stehman and Foody (2019) remains a gap in the literature.

## Ablations useful as diagnostics

| Ablation | clear / cloud / shadow |
| --- | --- |
| Full | 92.2 / 91.2 / 80.5 |
| No augmentation | 90.2 / 88.7 / 80.0 |
| No mixed resolution, 10 m only | 91.3 / 90.0 / 79.9 |
| ConvNeXtV2 nano alone | 91.8 / 90.9 / 79.5 |
| RegNetY 004 alone | 91.0 / 90.2 / 80.0 |
| Min-max instead of dynamic Z-score, Landsat | 81.3 / 84.2 / 55.6 |

A reproduction landing near 90.2 on clear points at the augmentations. Dynamic Z-score matters
little on Sentinel-2 and a great deal on Landsat.