# Figuras do artigo 1

Arquivos prontos para o JSTARS: PDF vetorial, duas colunas (7,16 pol.), fontes embutidas, texto de 7,5 pt ou mais, nome em minúsculas.
O código que as desenha é [`desenhar_figuras.py`](desenhar_figuras.py), que lê só as tabelas de `docs/results`. Legendas escritas com assistência
de IA (Claude), a revisar pelo autor.

| Arquivo | Resultado que sustenta | Tabelas |
|---|---|---|
| [`fig1.pdf`](fig1.pdf) | 1, a métrica paga por sombra demais (E13, E16) | `bias-curves.csv`, `bias-curves-chosen.csv` |
| [`fig2.pdf`](fig2.pdf) | 2, a raridade explica a direção (E16, E18) | `boa-price-by-share.csv` |
| [`fig3.pdf`](fig3.pdf) | 3, a métrica não mostra ganho de precisão (E13, E16) | `boa-price-published-at-equal-recall.csv`, `operating-point-*-at-equal-recall.csv`, `boa-price-kappaset-apart-loss-at-equal-recall.csv` |

**Fig. 1.** Adding a constant to the shadow score raises the benchmark's metric and lowers precision, with no retraining. (a) Median balanced
overall accuracy (BOA) in cloud shadow, (b) the same metric in cloud, (c) precision and (d) F1 in cloud shadow, against the bias added to the
log-probability of the class. Blue: networks trained here on the 13 Level-1C bands with cross entropy, mean of five seeds; the OCM ensemble averages
the RegNetY and ConvNeXt V2 U-Nets. Red: published OmniCloudMask versions 1.0 to 4.0, one model each. Markers show the bias that maximizes median
BOA on the validation split. All curves are read on the 975 test patches of CloudSEN12+; median BOA covers the patches that contain the class and
something else. The published versions were not swept in cloud.

**Fig. 2.** The best bias falls as the class becomes more common. Bias with the highest median balanced overall accuracy (BOA) against the bias
expected from class rarity, the median of ln[(1 − π)/π] over the patches of a group, where π is the share of the patch covered by the class. (a) Cloud and
(b) cloud shadow on the CloudSEN12+ test split; (c) cloud shadow on KappaSet. Patches were split into five equal groups by π. Points are means of
five seeds and bars span the lowest to the highest seed; networks are offset horizontally for legibility. The best bias is read on the same
patches, so it shows what the metric rewards and is not a tuned result.

**Fig. 3.** At the same recall, median balanced overall accuracy (BOA) and precision tell different stories. Difference between the first and the second
model of each pair in cloud shadow, (a) as published or trained and (b) after a constant was added to the shadow score so that both reach the same
recall: 80% for the OmniCloudMask versions and for the OCM ensemble against Swin-T, and the recall of the Focal Tversky model for the two loss
comparisons. The constant was chosen on the validation split for CloudSEN12+ and on the KappaSet labels themselves for KappaSet. Bars are 95%
bootstrap intervals over regions of interest (products on KappaSet), and also over seeds for the models trained here. The loss comparison holds for 30 training epochs. KappaSet
excludes products in grid squares shared with CloudSEN12+.
