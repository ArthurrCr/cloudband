# Tang et al. (2024): eficácia no lugar de só acurácia

**Referência:** Tang, L. et al. (2024). Bolstering performance evaluation of image segmentation models with efficacy metrics in the absence of a gold standard.
IEEE Transactions on Geoscience and Remote Sensing 62, 5408012. https://doi.org/10.1109/tgrs.2024.3446950. Aberto, CC BY 4.0. O PDF tem 18 MB e por isso não foi copiado para cá.

**Lido na íntegra em 31/12/2026** (texto principal; tabelas 1 e 2 conferidas na página). Ficha escrita com assistência de IA (Claude).

## Pergunta
A frequência de cada classe infla ou derruba as notas de segmentação. Dá para descontar isso e comparar modelos testados em dados com proporções diferentes?

## Método
- Eficácia: quanto a nota passa do que se teria só pela fração `s` da classe. Para precisão ou revocação `x`, (x − s) ÷ (1 − s); a eficácia média é a média das duas.
- Para o mapa inteiro (MICE): (acurácia − Σs²) ÷ (1 − Σs²).
- Seis experimentos: um hipotético, prédios, detecção de mudança, dez mapas Landsat de cobertura, nuvens de pontos LiDAR e tipos de floresta em três estados.

## Resultados
- Prédios, com a classe caindo de 20,5% para 5,2% dos pixels: a acurácia sobe de 0,870 para 0,960 e a MICE fica em 0,59 a 0,60.
- Detecção de mudança, com 0,8% de mudança: dois modelos têm acurácia 0,990 e 0,996, mas MICE 0,384 e 0,914.
- Dizem que a revocação, em teoria, não depende do desbalanceamento, e que precisão e F1 dependem. A Tabela 1 lista a acurácia balanceada como geralmente insensível a ele.

## O que não fazem
- Não movem a decisão de um modelo. Limiares só aparecem na discussão das curvas ROC e de precisão × revocação.
- Não tratam de nuvem nem de sombra, não confrontam duas colunas da mesma tabela e não testam um uso do mapa. Dizem que não repetiram as partições ao acaso.

## O que muda no projeto
- **Não tira a contribuição.** O que há em comum é o ponto de partida: a frequência da classe pesa na nota.
- **Ajuda a dizer qual é o ponto.** A acurácia balanceada pode não depender da proporção do teste e, mesmo assim, premiar sombra a mais. São duas propriedades diferentes.
- **"Por que não usar a métrica deles?"** Calculamos (E30). Com os mesmos pixels, a constante de maior nota de sombra sobe a acurácia balanceada de sombra em 4,9 a 6,2 e baixa a eficácia em 2,0 a 3,3, nos 8 modelos.
