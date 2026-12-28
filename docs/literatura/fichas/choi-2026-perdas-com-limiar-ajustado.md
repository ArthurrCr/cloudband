# Choi et al. (2026): perdas com limiar ajustado

**Referência:** Choi, S.; Lee, H.; Kim, M.; Choi, H.-S. (2026). Hardly better than binary cross-entropy: imbalance-aware losses under
tuned thresholds in long-tailed chest X-ray classification. ML4H 2026, Findings. https://openreview.net/forum?id=0Rtj4OqLxf

**Lido na íntegra em 28/12/2026**, com os apêndices. Ficha escrita com assistência de IA (Claude).

## Pergunta
As perdas feitas para desbalanceamento ainda ganham da entropia cruzada quando o limiar de cada modelo é ajustado?

## Método
- CXR-LT 2023: classificação de 26 achados em raio X; 6 são raros (menos de 1%).
- 11 perdas, mesma rede e mesmo treino, hiperparâmetros buscados por perda, 3 seeds.
- 6 formas de escolher o limiar, sempre na validação e congeladas no teste.
- Bootstrap com 10.000 reamostragens de pacientes, as mesmas para todas as perdas. Não reamostra as seeds nem corrige para vários testes.
- Apêndice H: uma das perdas (APL) contra a entropia cruzada com revocação igualada na validação.

## Resultados (F1 dos achados raros, teste)
- Com limiar 0,5, a maior vantagem sobre a entropia cruzada é de 9,11 pontos. Com limiar por achado, 1,21.
- Ajustar o limiar da entropia cruzada rende 11,27 pontos (17,21% → 28,48%).
- 4 perdas ficam acima nas 3 seeds, por cerca de 1 ponto. Nenhuma fica acima nas 3 seeds em precisão média (mAP), que não depende do limiar.
- Todos os 20 intervalos de 95% incluem 0. Os autores dizem que isso não mostra superioridade nem equivalência.
- Com a revocação igualada, a APL só ganha nas 3 seeds no alvo de 0,10.

## Limites
- Classificação de imagem, uma arquitetura, 3 seeds, um conjunto.
- Não trata de acurácia balanceada nem de qual métrica premia o quê.

## O que muda no projeto
- **É o precedente mais forte do desenho de E13:** limiar ajustado na validação antes de comparar perdas, várias seeds e até revocação
  igualada. O artigo 1 não pode apresentar esse desenho como novo.
- **Reforça a decisão de E19:** a parte da Focal Tversky é exemplo secundário.
- **Apoia a regra de E18:** intervalo que inclui 0 não prova equivalência.
- **O que ainda é nosso:** o que a métrica-padrão do benchmark paga e esconde, em segmentação, com modelos publicados da área.
