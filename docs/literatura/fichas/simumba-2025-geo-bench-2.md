# Simumba et al. (2025): GEO-Bench-2

**Referência:** Simumba, N.; Lehmann, N.; Fraccaro, P. et al. (2025). GEO-Bench-2: from performance to capability, rethinking
evaluation in geospatial AI. arXiv 2511.15658, v2 de 02/02/2026. https://doi.org/10.48550/arXiv.2511.15658. Também no TMLR em 2026
([registro](https://openreview.net/forum?id=NPf175jnP1); versão da revista não conferida). [Cópia do PDF](../pdf/simumba-2025-geo-bench-2.pdf)

**Lido na íntegra em 23/12/2026**, com o apêndice. Ficha escrita com assistência de IA (Claude).

## Pergunta
Como comparar foundation models de observação da Terra de forma padronizada, e em que tipo de tarefa cada um é melhor?

## Método
- 19 conjuntos, agrupados por "capacidade" (pixel a pixel, multiespectral, multitemporal etc.); 14 modelos.
- **Protocolo:** até 16 configurações por modelo e conjunto, escolhidas na validação; a melhor é treinada de novo com 5 seeds.
- **Treino:** ajuste fino completo, 50 épocas, decoder U-Net, AdamW com weight decay de 0,01, LR de 1e-6 a 1e-3.
- **Métrica em segmentação:** só o índice de Jaccard multiclasse. A perda de treino não é informada.
- **Incerteza:** bootstrap sobre as 5 repetições, com média interquartil entre conjuntos.

## CloudSEN12+ neles e no nosso projeto

| | GEO-Bench-2 | Nosso projeto |
|---|---|---|
| Patches de treino | 4.000 | 8.490 |
| Validação / teste | 535 / 975 | 535 / 975 |
| Repetições | 5 seeds | 5 seeds |
| Métrica | Jaccard das 4 classes, um número só | BOA, F1, IoU, precisão e revocação por classe |
| Sombra à parte | Não | Sim |

## Resultados que nos interessam
**CloudSEN12, Figura 25.** Os valores são lidos no gráfico, então são aproximados:

| Tipo de encoder | Modelos | Jaccard |
|---|---|---|
| Hierárquico (CNN ou Swin) | DINOv3-ConvNeXt-L web, ConvNeXt-L e XL, Satlas Swin-B, ResNet-50 | ~0,67 a 0,70 |
| ViT simples | TerraMind, Clay, Prithvi, DOFA, **DINOv3-ViT-L-SAT** | ~0,61 a 0,64 |

- **O DINOv3 ViT-L de satélite está entre os piores no CloudSEN12 (~0,61)**, e o DINOv3 ConvNeXt-L web é o melhor (~0,70).
- O DOFA também fica em ~0,61.
- Até a ResNet-50 (~0,68) supera todos os ViTs simples nesse conjunto.

**O ranking depende do protocolo.** Congelar o encoder muda a ordem de mais de 20% dos pares de modelos (distância de Kendall).

## Limites
- Não varia a perda nem a métrica, e não separa sombra.
- Não analisa por que os ViTs vão pior no CloudSEN12; o texto principal nem comenta o painel.
- Os autores reconhecem que não avaliam a incerteza das previsões.

## O que muda no projeto
- **Artigo 1:** é o trabalho mais próximo em protocolo. Eles medem como o ranking muda com o encoder congelado, o decoder, as bandas
  e o LR. Nós medimos como muda com a perda, a métrica e o ponto de operação. O texto deve se apresentar como essa continuação.
- **Experimento `rgb` (D22):** é um alerta. O modelo escolhido, DINOv3 ViT-L/16 SAT, vai mal neste mesmo conjunto. O nosso treino é
  diferente (UPerNet, LR por camada, mais dados, só RGB), então o resultado pode mudar. Vale incluir o DINOv3 ConvNeXt-L web
  `[SUGESTÃO DE IA]`.
- **Fase 3 (DOFA congelado):** o DOFA também vai mal aqui, mesmo com ajuste fino. Isso não impede usá-lo para ordenar bandas, mas
  enfraquece o argumento de que os embeddings dele representam bem nuvem e sombra.
