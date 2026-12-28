# Mohajerani e Saeedi (2021): perda Jaccard filtrada

**Referência:** Mohajerani, S.; Saeedi, P. (2021). Cloud and cloud shadow segmentation for remote sensing imagery via filtered Jaccard loss
function and parametric augmentation. IEEE JSTARS 14, 4254–4266. https://doi.org/10.1109/JSTARS.2021.3070786.
[Preprint no arXiv](https://arxiv.org/abs/2001.08768), versão 2, a que foi lida.

**Lido na íntegra em 28/12/2026.** Ficha escrita com assistência de IA (Claude).

## Pergunta
A perda Jaccard pune demais as imagens que não têm a classe. Uma correção só para essas imagens melhora nuvem e sombra?

## Método
- Cloud-Net+ em Landsat 8. A perda troca a Jaccard por outra função quando a imagem não tem a classe.
- Um aumento de dados que move a sombra conforme a posição do Sol.
- Quatro conjuntos públicos; sombra só no SPARCS. Limiar de 50% em tudo.

## Resultados
Sombra no SPARCS:

| Perda | Precisão | Revocação | Jaccard |
|---|---|---|---|
| Entropia cruzada | 79,06 | 67,90 | 57,55 |
| Jaccard filtrada (FJL1) | 75,09 | 75,84 | 60,59 |

- As duas versões da perda dão resultado parecido, menos em neve e gelo.
- Os autores recomendam a FJL1 a quem quer guardar mais pixels limpos.

## Limites
- Um treino por configuração, sem intervalo.
- Não ajusta o limiar antes de comparar perdas.
- Usa Jaccard e acurácia, não o BOA.

## O que muda no projeto
- **A mesma troca, já publicada no JSTARS:** a perda especial ganha 8 pontos de revocação e perde 4 de precisão em sombra. É o exemplo da área
  para a introdução da comparação de perdas.
- **Imagens sem a classe já são um problema conhecido no treino.** Aqui elas aparecem na métrica (E20).
