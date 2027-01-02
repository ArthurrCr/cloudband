# Figuras do artigo 1

Arquivos prontos para o JSTARS: PDF, duas colunas (7,16 pol.), fontes embutidas, texto de 7,5 pt ou mais, nome em minúsculas. São vetoriais, menos a 4 e a S2, que têm imagens a 600 dpi. Numeração na ordem de citação do roteiro (mudou em 31/12/2026, quando a da raridade virou S6, e em 02/01/2027, quando entrou a figura 2 dos modelos publicados e a do custo virou S7).
O código que as desenha é [`desenhar_figuras.py`](desenhar_figuras.py), que lê só os arquivos de `docs/results`. Legendas escritas com assistência
de IA (Claude), a revisar pelo autor. O texto usa "balanced accuracy" por extenso, porque BOA também é reflectância na base da atmosfera.

**As legendas finais estão no rascunho** ([`main.tex`](../artigo-1/main.tex) e [`supplement.tex`](../artigo-1/supplement.tex)). As de baixo são as anteriores, com a numeração antiga. Os rótulos das figuras usam os nomes do texto: "shadow score", "mask score", "limited constant", "shadow-optimal constant" e "U-Net ensemble" (o OCM treinado aqui).

| Arquivo | Resultado que sustenta | Tabelas |
|---|---|---|
| [`fig1.pdf`](fig1.pdf) | 1, uma constante e duas colunas que discordam, e o pixel limpo que ela custa (E22) | `bias-curves.csv`, `bias-curves-final-mask.csv`, `bias-curves-chosen.csv`, `significance-gain.csv`, `final-mask.csv`, `clear-pixel-cost.csv` |
| [`fig2.pdf`](fig2.pdf) | 1, treze modelos publicados nas duas notas, e a constante que leva um modelo ao primeiro lugar em sombra (E34) | `families-levels.csv`, `families-places.csv` |
| [`fig3.pdf`](fig3.pdf) | 1 e 2, a troca ao longo da constante, a Focal Tversky, e onde a máscara perde (E26) | `trade-off-path.csv`, `trade-off-changes.csv`, `trade-off-loss.csv`, `trade-off-by-clear.csv` |
| [`fig4.pdf`](fig4.pdf) | 1, a troca vista em três cenas reais (E24) | `scenes.npz`, `scene-chosen.csv`, `scene-scores.csv` |
| [`figs7.pdf`](figs7.pdf) | complementar: 3, para quem a constante vale a pena (E23) | `cost-by-price.csv`, `cost-curve-prices.csv` |
| [`figs6.pdf`](figs6.pdf) | por que a nota de sombra empurra para longe: a raridade dá a direção (E16, E18) | `boa-price-by-share.csv` |
| [`fig5.pdf`](fig5.pdf) | 3, para a máscara, a constante em todas as classes contaminadas ganha da constante na sombra, que empata com a dilatação (E27, E32) | `dilation-path.csv`, `dilation-same-clear.csv`, `joint-same-clear.csv`, `joint-cost.csv`, `joint-kappaset-same-clear.csv`, `joint-kappaset-cost.csv` |
| [`fig6.pdf`](fig6.pdf) | 4, o que a constante faz com uma imagem sem nuvem (E29) | `composite-recipes.csv`, `composite-views.csv`, `composite-regions.csv` |
| [`figs1.pdf`](figs1.pdf) | complementar: precisão, F1 e nuvem ao longo da constante (E13, E16) | `bias-curves.csv`, `bias-curves-chosen.csv` |
| [`figs2.pdf`](figs2.pdf) | complementar: as mesmas cenas com o OmniCloudMask 4.0 (E24) | `scenes.npz`, `scene-chosen.csv`, `scene-scores.csv` |
| [`figs3.pdf`](figs3.pdf) | complementar: as duas notas sem os pixels junto das bordas do rótulo (E25) | `label-edges-scores.csv` |
| [`figs4.pdf`](figs4.pdf) | complementar: modelos e perdas na mesma revocação (E13, E16, E22) | `boa-price-published-at-equal-recall.csv`, `exact-recall.csv`, `operating-point-*-at-equal-recall.csv`, `boa-price-kappaset-apart-loss-at-equal-recall.csv` |
| [`figs5.pdf`](figs5.pdf) | complementar: o que um ganho de precisão vale (E22) | `exact-recall.csv` |

`scenes.npz` guarda as três imagens, os rótulos e os mapas dos dois modelos. Imagens e rótulos vêm do CloudSEN12+ (CC BY) e contêm dados Copernicus Sentinel modificados.

**Fig. 1.** One constant added to the shadow score moves two columns of the same benchmark in opposite directions. (a) Median balanced accuracy on the
CloudSEN12+ test split against the constant, for cloud shadow and for the mask that joins cloud and shadow (the valid/invalid experiment). Markers show the constant chosen
on the validation split for the highest median balanced accuracy in shadow. (b) Change caused by that constant, with 95% bootstrap intervals over regions of interest (products on
KappaSet) and, for the networks trained here, over five seeds. (c) Clear pixels removed by the mask, as a share of all clear pixels, without and with the constant. No model was
retrained. The networks trained here use the 13 Level-1C bands and cross entropy; the OCM ensemble averages the RegNetY and ConvNeXt V2 U-Nets. Medians cover the patches that hold
the class and something else. KappaSet uses the constants chosen on CloudSEN12+.

**Fig. 2.** Part of the shadow gain leaves the mask score nearly unchanged, and the mask loses where clear sky is scarce. (a, b) Change in the median balanced accuracy of the mask that joins cloud and shadow against the change in that of
cloud shadow, as the constant grows from zero (origin) to the one of highest shadow score. One line per model; networks trained here are means of five seeds. Both constants marked were chosen on the CloudSEN12+ validation split: circles, the highest
shadow score among those that lower the mask score by at most 0.5 points there; squares, the highest shadow score. Triangles are the same four networks trained with Focal Tversky loss instead of cross entropy (30 epochs), with no constant. On
KappaSet the limit set on CloudSEN12+ no longer holds. (c) Median change in the balanced accuracy of the mask with the constant marked by squares, over the CloudSEN12+ test patches grouped by their share of clear pixels (97, 127, 187, 146 and
152 patches), with 95% bootstrap intervals over regions of interest and, for the networks trained here, over seeds. Within each group, from left to right: OCM ensemble, RegNetY U-Net, ConvNeXt V2 U-Net, Swin-T UPerNet, and OmniCloudMask 1.0, 2.0, 3.0 and 4.0.

**Fig. 3.** The same constant on three Sentinel-2 scenes from the CloudSEN12+ test split, for the OCM ensemble trained here (one seed). The 608 test patches in which both scores exist were grouped by whether
the shadow score and the mask score rise or fall with the constant, in the mean of eight models, and each row is the most typical patch of its group, chosen by a rule written before any image was seen:
(a) shadow rises and the mask falls, (b) both rise, (c) both fall. The percentage is the share of the patches in the group; one more patch does the opposite of (a). Numbers above the maps are the balanced accuracy, in percent, of cloud
shadow and of the mask that joins cloud and shadow in that patch. The last column shows the pixels that the constant turned into shadow, over a grey version of the image. Lost: clear pixels that the
mask now removes. Recovered: cloud or shadow that it used to leave in. Both are percentages of the patch. Pixels in yellow had already been removed as cloud, so they do not change the mask. The losses hug the label edges more here than in the
whole test split, where 21% of the clear pixels lost by this network (mean of five seeds) lie within 20 m of an edge, against 33% in these scenes. Images are true colour (B4, B3, B2), each
stretched between its 2nd and 98th percentiles; patches are 5.09 km wide. Contains modified Copernicus Sentinel data.

**Fig. 4.** Whether the constant is worth it depends on the price of a contaminated pixel. The cost of a mask is the number of clear pixels it removes plus the price times the number of cloud and
shadow pixels it leaves in, on the CloudSEN12+ test split. (a) Cost above the lowest one reachable with any constant from −4 to 4, without a constant and with the constant chosen on the validation
split for the highest median balanced accuracy in shadow; the axis stops at 45%, and lines that leave it go on rising. (b) Constant of lowest cost on the validation split, and the one expected if the scores were calibrated, the logarithm of the price; 4 is
the largest constant tested. Thin lines are the eight models (the four trained here are means of five seeds) and thick lines are their median. The dotted line is the price at which
choosing by the balanced accuracy of the valid/invalid mask is choosing by cost when all pixels are summed: (1 − π)/π, where π is the share of cloud and shadow. Each patch has a price of its own (Fig. 2c), with a median of 0.69. Prices are on a logarithmic scale.

**Fig. S6.** The best constant falls as the class becomes more common. Constant with the highest median balanced accuracy against the one
expected from class rarity, the median of ln[(1 − π)/π] over the patches of a group, where π is the share of the patch covered by the class. (a) Cloud and
(b) cloud shadow on the CloudSEN12+ test split; (c) cloud shadow on KappaSet. Patches were split into five equal groups by π. Points are means of
five seeds and bars span the lowest to the highest seed; networks are offset horizontally for legibility. The best constant is read on the same
patches, so it shows what the metric rewards and is not a tuned result.

**Fig. 5.** For the joint mask, a constant on all contaminated classes leaves less contamination than the constant on shadow, and a fixed margin leaves about the same. (a) Contaminated pixels left in against clear pixels removed, on the CloudSEN12+ test split, as the constant on shadow grows (lines) and as the unmodified mask is widened by 10, 20, 30, 40, and 60 m (circles). (b) Contamination left in by the joint constant and by dilation, minus that left in by the shadow-optimal constant, when all remove the same number of clear pixels. (c) Cost of the joint constant minus that of dilation, as a percentage of the latter, at prices of two and three; each was chosen on the validation split of CloudSEN12+. Bars are 95% bootstrap intervals.
widened by a disc of 10, 20, 30, 40 and 60 m (circles). (b) Share left in by the constant minus the share left in by 20 m of dilation, when both remove the same number of clear pixels; the pairing is redone in every resample. (c) Cost of the mask at a price of 3 clear pixels per contaminated one, for the
constant alone and for constant and dilation together, minus the cost of dilation alone; each recipe was chosen on the validation split. Below zero, the recipe does better than dilation. Bars are 95% bootstrap intervals over regions of interest and, for the networks trained here, over five seeds.

**Fig. 6.** The constant that raises the shadow score most moves a cloud-free image away from the one made with the annotators' mask. In each of the 195 regions of the CloudSEN12+ test split, an image was made from five dates by taking, in each pixel, the median of the
dates that a mask calls clear; a pixel with none takes the median of all its dates. Distance is the mean absolute difference in reflectance over bands B02, B03, B04 and B08, in points of reflectance (reflectance × 100), to the image made with the annotators' mask. (a) Change in distance caused by the
two constants of Fig. 2; above zero, the image is farther from the reference. (b) The same change for the constant of highest shadow score, by the number of dates that the annotators call clear in the pixel; symbols are offset horizontally for legibility. (c) Share of the 194 regions with
both scores in which a score rises and the image gets closer, or falls and the image gets farther. The shadow score rises in 95 to 97% of the regions. Bars are 95% bootstrap intervals over regions and, for the networks trained here, over five seeds. Panels (b) and (c) were not planned before the run.

**Fig. S1.** Metrics along the constant. (a) Median balanced accuracy in cloud shadow, (b) the same metric in cloud, (c) precision and (d) F1 in cloud shadow. Purple: networks
trained here, mean of five seeds. Green: published OmniCloudMask versions, one model each. Markers show the constant with the highest median balanced accuracy on the validation split.
The published versions were not swept in cloud.

**Fig. S2.** The scenes of Fig. 3 with OmniCloudMask 4.0 and its own constant. Groups are those of the mean of eight models, so one model can differ: in (c) the shadow score of this model rises by 0.3 points instead of falling.
Contains modified Copernicus Sentinel data.

**Fig. S3.** The disagreement is not confined to the edges of the labels. Change in median balanced accuracy caused by the constant of Fig. 1 on the CloudSEN12+ test split, for (a) cloud shadow and (b) the mask that joins cloud and
shadow, when both scores leave out the pixels within a given distance of a pixel labelled as another class (clear, cloud or shadow). The class maps are the same at every distance. Bars are 95% bootstrap intervals over regions of
interest and, for the networks trained here (purple, means of five seeds), over seeds; published versions (green) are one model each. Patches left without the class, or with nothing else, have no score: 668 to 671 patches count in (a)
and 705 to 709 in (b). Without the edges the shadow score starts higher, which leaves less to gain. Symbols are offset horizontally for legibility.

**Fig. S4.** Difference between the first and the second model of each pair in cloud shadow, (a) as published or trained and (b) after a constant brought both to the same
recall: exactly 80% on the test split for the OmniCloudMask versions and for the OCM ensemble against Swin-T, and the recall of the Focal Tversky model for the two loss
comparisons. For the losses the constant was chosen on the validation split for CloudSEN12+, which leaves up to one point of recall on the test, and on the KappaSet labels for KappaSet. Bars are 95%
bootstrap intervals over regions of interest (products on KappaSet), and also over seeds for the models trained here. The loss comparison holds for 30 training epochs. KappaSet
excludes products in grid squares shared with CloudSEN12+.

**Fig. S5.** Several points of shadow precision are worth a fraction of a point of balanced accuracy. Difference between two versions of OmniCloudMask read at
exactly the same shadow recall on the CloudSEN12+ test split. Precision and the balanced accuracy of all pixels sum the split; the median is over the patches that hold shadow. Bars are
95% bootstrap intervals over regions of interest. Symbols are offset horizontally for legibility.
