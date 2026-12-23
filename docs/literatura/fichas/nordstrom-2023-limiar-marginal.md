# Nordström, Hult e Maki (2023): limiar marginal

**Referência:** Nordström, M.; Hult, H.; Maki, A. (2023). Marginal thresholding in noisy image segmentation. arXiv 2304.04116, v3
de 08/07/2023. https://doi.org/10.48550/arXiv.2304.04116 (preprint). [PDF](https://arxiv.org/pdf/2304.04116)

**Lido na íntegra em 23/12/2026**, com o material suplementar. Ficha escrita com assistência de IA (Claude).

## Pergunta
A soft-Dice costuma ter Dice maior que a entropia cruzada. Isso vem da perda, ou de usar o limiar de 1/2 com a entropia cruzada?

## Método
- **Teoria:** a solução ótima da entropia cruzada é a probabilidade de cada pixel ser da classe. A da soft-Dice é essa mesma
  probabilidade cortada num limiar: metade do melhor Dice possível naquela imagem. Portanto, a segunda sai da primeira.
- **Experimento:** três órgãos do TotalSegmentator (rim, aorta, esôfago), 400 casos cada, 5 folds, U-Net 3D, 4 níveis de ruído
  simulado no rótulo.
- **Limiar:** calculado por imagem, a partir das probabilidades previstas, sem olhar o rótulo.

## Resultados (Dice médio, Tabela 1)

| Órgão, ruído | Entropia cruzada, 1/2 | Soft-Dice, 1/2 | Entropia cruzada, limiar ajustado |
|---|---|---|---|
| Rim, sem ruído | 0,9611 | 0,9634 | 0,9615 |
| Aorta, ruído 0,03 | 0,6215 | 0,6513 | 0,6560 |
| Esôfago, ruído 0,02 | 0,4168 | 0,4527 | 0,4829 |
| Esôfago, ruído 0,03 | 0,1441 | 0,3105 | 0,3489 |

- Com pouco ruído, os três ficam quase iguais. A diferença cresce com o ruído, e o limiar ajustado a elimina.
- Os autores concluem que há evidência a favor da entropia cruzada, desde que com o limiar certo. Ela também é mais estável e
  mantém as probabilidades.

## Limites
- Só segmentação binária em imagem médica, com uma arquitetura e ruído simulado.
- Não testa Tversky nem Focal Tversky, e não compara arquiteturas.
- Dá a média dos folds, sem intervalo de confiança nem repetição por seed.
- A teoria só vale exatamente quando o volume do rótulo ruidoso é constante.

## O que muda no projeto
- **É o precedente direto do E13.** O artigo 1 precisa citá-lo antes de dizer que a Focal Tversky só move o ponto de operação.
- **Ajuda a explicar a saturação.** A solução ótima da soft-Dice é 0 ou 1 em quase todo pixel. Vimos o mesmo com a Focal Tversky:
  na regnety, um viés de −4 a 4 quase não muda a revocação. O artigo não prova isso para a Tversky; é uma extrapolação nossa.
- **O que ainda é nosso:** nuvem e sombra, Focal Tversky, o efeito no ranking entre arquiteturas e na métrica do benchmark.
- **Ideia a testar** `[SUGESTÃO DE IA]`: o limiar por imagem do artigo, no lugar do viés único. Exige salvar as probabilidades.
