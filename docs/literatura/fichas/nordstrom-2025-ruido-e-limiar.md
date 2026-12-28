# Nordström, Maki e Hult (2025): ruído no rótulo e limiar

**Referência:** Nordström, M.; Maki, A.; Hult, H. (2025). The impact label noise and choice of threshold has on cross-entropy and soft-Dice
in image segmentation. CVPR 2025, 20820–20829. https://doi.org/10.1109/CVPR52734.2025.01939.
[Versão aberta](https://openaccess.thecvf.com/content/CVPR2025/html/Nordstrom_The_Impact_Label_Noise_and_Choice_of_Threshold_has_on_CVPR_2025_paper.html)

**Lido na íntegra em 28/12/2026**, sem o material suplementar. É a versão publicada do [preprint de 2023](nordstrom-2023-limiar-marginal.md),
que tem as tabelas de números. Ficha escrita com assistência de IA (Claude).

## O que mostra
- **Teoria:** a solução ótima da entropia cruzada é a probabilidade do rótulo em cada pixel. Cortada em metade do melhor Dice possível,
  ela dá a solução ótima da soft-Dice. Com 0,5, ela dá a solução ótima em acurácia.
- Sem ruído no rótulo, as duas perdas coincidem. Quanto mais ruído, mais elas se afastam.
- **Experimento:** rim, aorta e esôfago (TotalSegmentator), 400 casos cada, 5 folds, ruído simulado. O limiar alternativo fecha a diferença
  de Dice entre as duas perdas.
- Cita trabalhos na mesma linha, entre eles Bice et al. (2021).

## Limites
- Imagem médica, uma rede, ruído simulado; médias de 5 folds sem intervalo.
- Não testa Tversky nem Focal Tversky, não compara redes e não trata de acurácia balanceada.

## O que muda no projeto
- **Citar esta versão**, não o preprint, como precedente de "perda e limiar se confundem".
- **Dá uma explicação possível para a saturação da Focal Tversky:** a solução ótima da soft-Dice é 0 ou 1 em quase todo pixel. Estender
  isso à Focal Tversky é extrapolação nossa.
- **Levanta um ponto para os limites do artigo:** sombra tem borda ambígua, e o ruído no rótulo também afasta as duas perdas. Não medimos
  quanto da diferença vem daí.
