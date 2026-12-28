# Salehi et al. (2017): perda de Tversky

**Referência:** Salehi, S. S. M.; Erdogmus, D.; Gholipour, A. (2017). Tversky loss function for image segmentation using 3D fully
convolutional deep networks. MLMI 2017, 379–387. https://doi.org/10.1007/978-3-319-67389-9_44. [Preprint no arXiv](https://arxiv.org/abs/1706.05721),
a versão lida.

**Lido na íntegra em 28/12/2026.** Ficha escrita com assistência de IA (Claude).

## Pergunta
Pesar os falsos negativos mais que os falsos positivos melhora a segmentação de uma classe muito rara?

## Método
- Lesões de esclerose múltipla em ressonância, 15 pacientes, validação cruzada em 2 partes, U-Net 3D.
- α nos falsos positivos e β nos falsos negativos, com α + β = 1. Com 0,5 e 0,5, a perda é a Dice.
- Limiar fixo em 0,5 em todas as comparações.

## Resultados
- O melhor Dice vem com β = 0,7: 56,42, contra 53,42 da perda Dice.
- Quanto maior o β, maior a sensibilidade e menor a especificidade.

## Limites
- 15 pacientes e uma rede.
- Não ajusta o limiar da Dice antes de comparar.

## O que muda no projeto
- É a fonte da notação de α e β que usamos.
- **Os próprios autores mostram que β move o equilíbrio entre os erros.** Isso é mudança de ponto de operação, o que E13 testa.
