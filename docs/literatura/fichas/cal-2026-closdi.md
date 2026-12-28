# Cal (2026): CLOSDI, um índice com limiar para sombra

**Referência:** Cal, A. (2026). CLOSDI: a novel spectral index for cloud shadow detection in Sentinel-2 imagery using NDVI and EVI2. Remote
Sensing Applications: Society and Environment, 42, 101990. https://doi.org/10.1016/j.rsase.2026.101990

**Lido na íntegra em 28/12/2026**, na versão publicada. Ficha escrita com assistência de IA (Claude).

## Pergunta
Um índice de duas bandas (vermelho e infravermelho próximo) detecta sombra de nuvem melhor que a máscara SCL do Sentinel-2?

## Método
- CLOSDI = 100 × (NDVI − EVI2) / (NDVI + EVI2). Pixel é sombra quando o índice passa de um limiar.
- 1.231 patches de alta qualidade do CloudSEN12, só de campos e savanas e **só com 5% ou mais de sombra**: 984 para escolher o limiar, 247
  para testar. O artigo não diz se a divisão foi por região.
- Limiar de 1 a 99, escolhido pelo **IoU mediano** por patch no treino.
- No teste: medianas de precisão, revocação, F1, IoU e BOA; Wilcoxon sobre o IoU.

## Resultados (medianas no teste, %)

| Máscara | Precisão | Revocação | F1 | IoU | BOA |
|---|---|---|---|---|---|
| CLOSDI, limiar 34 | 82,2 | 75,6 | 63,4 | 46,4 | 80,3 |
| SCL | 91,5 | 19,6 | 28,6 | 16,7 | 57,6 |

- Limiar baixo marca sombra demais e limiar alto deixa passar. O artigo mostra isso num patch de exemplo, sem medir precisão, revocação ou BOA
  ao longo do limiar.
- A Figura 16 põe o CLOSDI num ranking de **BOA mediano** com os métodos do CloudSEN12: atrás do humano (99) e do UNetMobV2 (89), à frente
  do KappaMask L1C (74) e do Fmask (72). O autor avisa que o conjunto de teste é outro.

## Limites
- Só campos e savanas; o autor não espera que funcione fora de vegetação.
- Um índice contra a SCL: sem redes, perdas nem seeds.
- Não discute a raridade da sombra nem o que o BOA premia.
- A equação 10 traz o BOA como a média de precisão e revocação, embora o texto diga seguir o CloudSEN12, que usa a revocação das duas classes. Só com as
  medianas publicadas não dá para saber qual foi calculado.

## O que muda no projeto
- **A contribuição do artigo 1 continua de pé.** O trabalho ajusta o limiar de sombra pelo IoU e não mede o que o BOA paga.
- **É o precedente mais próximo na classe:** "ajustar um limiar só para sombra no CloudSEN12" já existe e precisa ser citado.
- **Serve de exemplo na introdução:** ordena métodos de sombra pelo BOA mediano, com testes diferentes e sem igualar a revocação. É o uso da
  métrica que o artigo 1 questiona.
- **Cuidado com os patches:** exigir 5% de sombra tira os casos raros, onde o BOA mais paga pelo excesso (E16), e os sem sombra (E20). Os números dele
  não se comparam aos nossos.
