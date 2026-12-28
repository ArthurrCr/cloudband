# Abraham e Khan (2019): Focal Tversky

**Referência:** Abraham, N.; Khan, N. M. (2019). A novel focal Tversky loss function with improved attention U-Net for lesion segmentation.
IEEE ISBI 2019, 683–687. https://doi.org/10.1109/ISBI.2019.8759329. [Preprint no arXiv](https://arxiv.org/abs/1810.07842), a versão lida.

**Lido na íntegra em 28/12/2026.** Ficha escrita com assistência de IA (Claude).

## Pergunta
Uma perda que pesa mais o que falta, e mais os exemplos difíceis, segmenta melhor lesões pequenas que a Dice?

## Método
- Tversky com peso 0,7 nos falsos negativos e 0,3 nos falsos positivos, elevada a 1/γ, com γ = 4/3 (expoente 0,75).
- U-Net e uma U-Net com atenção, em ultrassom de mama (BUS) e em lesões de pele (ISIC 2018), com validação cruzada de 5 partes.
- Comparação só com a perda Dice e a Tversky. Não há entropia cruzada.

## Resultados
- U-Net, de Dice para Focal Tversky: Dice de 0,547 para 0,669 no BUS e de 0,820 para 0,829 no ISIC.
- No ISIC, a Focal Tversky tem a maior revocação (0,926) e a menor precisão (0,797): a mesma troca que vemos em
  sombra. No BUS, porém, as duas sobem (precisão de 0,653 para 0,775, revocação de 0,658 para 0,715).
- Perto da convergência ela deixa de corrigir: o gradiente some. Por isso a última camada é supervisionada com a Tversky simples.

## Limites
- Não ajusta o limiar antes de comparar, então parte do ganho pode ser de ponto de operação (leitura nossa).
- O resumo e o texto trocam entre si os ganhos dos dois conjuntos.

## O que muda no projeto
- **A nossa configuração é a dele:** β = 0,7 nos falsos negativos, α = 0,3 nos falsos positivos e expoente 0,75. Só os nomes mudam: aqui α e β seguem
  Salehi 2017, e no texto de Abraham o α fica nos falsos negativos. O artigo precisa dizer a convenção por extenso.
- A supressão perto da convergência ajuda a entender por que ela pede mais épocas (E19).
