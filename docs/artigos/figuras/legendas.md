# Figuras do artigo 1

Arquivos prontos para o JSTARS: PDF, duas colunas (7,16 pol.), fontes embutidas, texto de 7,5 pt ou mais, nome em minúsculas. São vetoriais, menos a 4 e a S2, que têm imagens a 600 dpi. Numeração na ordem de citação do roteiro (mudou em 31/12/2026, quando a da raridade virou S6, e em 02/01/2027, quando entrou a figura 2 dos modelos publicados e a do custo virou S7).
O código que as desenha é [`desenhar_figuras.py`](desenhar_figuras.py), que lê só os arquivos de `docs/results`. Legendas escritas com assistência
de IA (Claude), a revisar pelo autor. O texto usa "balanced accuracy" por extenso, porque BOA também é reflectância na base da atmosfera.

**As legendas finais estão no rascunho** ([`main.tex`](../artigo-1/main.tex) e [`supplement.tex`](../artigo-1/supplement.tex)). Os rótulos das figuras usam os nomes do texto: "shadow score", "mask score", "limited constant", "shadow-optimal constant" e "U-Net ensemble" (o OCM treinado aqui).

| Arquivo | Resultado que sustenta | Tabelas |
|---|---|---|
| [`fig1.pdf`](fig1.pdf) | 1, uma constante e duas notas que se separam, e o pixel limpo que ela custa (E22, E32, E34) | `bias-curves.csv`, `bias-curves-final-mask.csv`, `bias-curves-chosen.csv`, `trade-off-changes.csv`, `families-changes.csv`, `joint-kappaset-scores.csv`, `trade-off-operating-points.csv`, `families-operating-points.csv` |
| [`fig2.pdf`](fig2.pdf) | 1, as redes publicadas como distribuídas e cada uma com a sua constante: mais perto em sombra, mais longe na máscara (E34, E35) | `families-levels.csv`, `families-places.csv`, `families-tuned.csv` |
| [`fig3.pdf`](fig3.pdf) | 1 e 2, a troca ao longo da constante, a Focal Tversky, e onde a máscara perde (E26) | `trade-off-path.csv`, `trade-off-changes.csv`, `trade-off-loss.csv`, `trade-off-by-clear.csv` |
| [`fig4.pdf`](fig4.pdf) | 1, a troca vista em três cenas reais (E24) | `scenes.npz`, `scene-chosen.csv`, `scene-scores.csv` |
| [`figs7.pdf`](figs7.pdf) | complementar: 3, para quem a constante vale a pena (E23) | `cost-by-price.csv`, `cost-curve-prices.csv` |
| [`figs6.pdf`](figs6.pdf) | por que a nota de sombra empurra para longe: a raridade dá a direção (E16, E18) | `boa-price-by-share.csv` |
| [`fig5.pdf`](fig5.pdf) | 3, o que a constante vale para a máscara: contra a margem, contra a constante em todas as classes contaminadas e na imagem sem nuvem (E27, E32, E34) | `dilation-path.csv`, `dilation-same-clear.csv`, `joint-same-clear.csv`, `families-same-clear.csv`, `joint-kappaset-same-clear.csv`, `families-image-joint.csv` |
| [`figs8.pdf`](figs8.pdf) | complementar: de que depende a mudança na imagem sem nuvem (E29) | `composite-views.csv`, `composite-regions.csv` |
| [`figs1.pdf`](figs1.pdf) | complementar: precisão, F1 e nuvem ao longo da constante (E13, E16) | `bias-curves.csv`, `bias-curves-chosen.csv` |
| [`figs2.pdf`](figs2.pdf) | complementar: as mesmas cenas com o OmniCloudMask 4.0 (E24) | `scenes.npz`, `scene-chosen.csv`, `scene-scores.csv` |
| [`figs3.pdf`](figs3.pdf) | complementar: as duas notas sem os pixels junto das bordas do rótulo (E25) | `label-edges-scores.csv` |
| [`figs4.pdf`](figs4.pdf) | complementar: modelos e perdas na mesma revocação (E13, E16, E22) | `boa-price-published-at-equal-recall.csv`, `exact-recall.csv`, `operating-point-*-at-equal-recall.csv`, `boa-price-kappaset-apart-loss-at-equal-recall.csv` |
| [`figs5.pdf`](figs5.pdf) | complementar: o que um ganho de precisão vale (E22) | `exact-recall.csv` |

`scenes.npz` guarda as três imagens, os rótulos e os mapas dos dois modelos. Imagens e rótulos vêm do CloudSEN12+ (CC BY) e contêm dados Copernicus Sentinel modificados.
