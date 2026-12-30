# Artigo 1: uma constante, duas notas opostas

Revisão de 30/12/2026, com a curva de custo (E23), as cenas reais (E24), o teste das bordas do rótulo (E25) e a busca sobre a máscara final. O centro do artigo, desde 29/12, é o que a nota de sombra faz com a máscara final. `[SUGESTÃO DE IA, aprovada pelo autor em 29/12/2026; falta o orientador]`. Comparação com a literatura:
[o que já foi publicado](../literatura/novidade-artigo-1.md).

**Veredito:** pronto com pendências. Os números e as figuras que o argumento exige estão feitos. Faltam ler um artigo fechado e a conversa com o orientador.

**Contribuição, em uma frase:** no CloudSEN12+, somar uma constante ao escore de sombra, sem treinar nada, sobe a nota de sombra em 3,5 a 4,5 pontos e derruba a
nota da máscara final, de nuvem e sombra juntas, em 1,0 a 2,7. São duas colunas do mesmo benchmark, com a mesma métrica, mas cada uma
embute um preço diferente para o pixel contaminado, e nenhuma diz qual; portanto, a de sombra, lida sozinha, não diz se uma máscara ficou melhor.

**Os três resultados que a sustentam:**
1. **Uma constante, duas notas opostas.** Vale para as nossas 4 redes e para o OmniCloudMask 1.0 a 4.0. No KappaSet, a sombra sobe 0,9 a 1,7 e a máscara cai 2,5 a 3,4. A queda da
   máscara é sustentada nos 12 casos e nas quatro formas de contar os patches sem uma das classes. O ganho em sombra não tem essa robustez no KappaSet: em duas das
   outras formas ele vira perda (E18, E20, E22).
2. **O que se paga e o que é de graça.** O pixel limpo que a máscara retira passa a ser 1,4 a 1,6 vez o de antes (OCM, 4,7% → 7,0%): 1,3 a 1,9 pixel limpo por pixel contaminado a mais. A precisão de sombra
   cai 17 a 23 pontos. Mas 14% a 35% do ganho é correção legítima: os modelos preveem sombra de menos, e a constante de maior F1 rende 0,6 a 1,6 sem perder F1 (E16, E22).
3. **Por quê: dois preços na mesma tabela.** Escolher pelo BOA é escolher por custo, com um preço que depende da raridade da classe (Smits 2010). Na máscara, o preço é 1,1 pixel limpo por pixel contaminado, e
   ali o melhor é não somar quase nada. A constante que a nota de sombra escolhe só ganha de não somar nada acima de 1,3 a 1,9, e é a melhor entre 2,1 e 3,5 (E23). Mais da metade dos pixels que ela transforma em sombra já
   tinha saído da máscara como nuvem. Pela mesma conta, o BOA comprime ganho de precisão em sombra: 3,3 pontos a mais, na mesma revocação, valem 0,22 (E16, E22).

**O que muda para o leitor:** quem propõe um modelo relata a coluna da máscara (válido/inválido) junto da de sombra, com a área prevista e o ponto de operação. Quem usa um modelo
diz primeiro quantos pixels limpos aceita perder por pixel contaminado e escolhe a constante por esse custo, na validação. Com 2 a 3, a da nota de sombra é quase a melhor; com 1, não some nada.

**O que o artigo não diz:**
- que a constante é ruim. Para quem aceita perder 2 a 3 pixels limpos por pixel contaminado, ela é quase a melhor escolha (E23);
- que a máscara fica pior em qualquer critério. O F1 dela cai pouco no CloudSEN12+ (0,16 a 0,64) e fica igual ou sobe até 0,26 no KappaSet. É uma troca entre pixel limpo e contaminação;
- que o BOA está errado, ou que "não mostra" ganho de precisão;
- que a raridade é a única causa.

**Tipo, leitor e veículo:** comparação de modelos com foco em avaliação; leitores de sensoriamento remoto. **Veículo: IEEE JSTARS**
(justificativa na seção 6).

**Extensão:** cerca de 7.000 palavras, formato de duas colunas do IEEE, resumo de 150 a 250 palavras.

**Suposições:**
- artigo em inglês. No texto, "balanced accuracy" por extenso: para quem usa Sentinel-2, BOA é a reflectância na base da atmosfera;
- resultado principal nas 13 bandas em L1C, que treinaram com o recorte corrigido;
- R-G-NIR como material complementar, com a limitação L1 declarada.

Título provisório: "One constant, two verdicts: why a better cloud-shadow score can mean a worse-scoring cloud mask"

Títulos alternativos:
- "False shadow is cheap: what median balanced accuracy rewards in Sentinel-2 cloud masks"
- "The price of a missed shadow: what balanced accuracy rewards in cloud-shadow segmentation" (o anterior)

---

## 1. O que já temos e o que falta

### Já temos

| Resultado | Números | Onde |
|---|---|---|
| Comparação controlada com entropia cruzada, 13 bandas | OCM − Swin por ROI: sombra +0,78 [0,42; 1,15], p < 0,0001; clear +0,25; cloud +0,32 | E07 |
| A mesma comparação em R-G-NIR (complementar) | OCM − Swin em sombra +1,73 por ROI | E06 (recorte antigo, L1) |
| Ablação da perda nas 4 redes | Focal Tversky − entropia cruzada em sombra: +0,93 (OCM) a +2,83 (Swin) por ROI; clear e cloud ~−0,5 | E11 |
| A troca precisão × revocação | Sombra: revocação +2 a +6,5; precisão −5 a −7; F1 igual (Swin, 79,13 → 79,00) ou menor (OCM, 79,58 → 78,12) | E11, `class-metrics-l1c13-ce-vs-ft.csv` |
| O ranking muda com a perda | Com Focal Tversky, OCM − Swin em sombra = −1,12 [−1,60; −0,68], p 0,004; diferença mediana −0,10; OCM vence em 48% das ROIs. Só com 30 épocas: não se repete com 60 (E19) | E11 |
| Cauda e falhas completas | O Swin com Focal Tversky tem a melhor cauda de sombra e 0,30% de falhas completas, contra 0,80% com entropia cruzada | E09, E11 |
| Referência externa ao protocolo | OmniCloudMask 1.0 a 4.0 no mesmo teste | E06 |
| **Perda × arquitetura, testada diretamente** | A Focal Tversky muda OCM − Swin em sombra em −1,90 ponto de BOA por ROI, IC com ROIs e seeds [−2,63; −1,19]; em F1 agregado, −1,33 [−2,27; −0,38]. Com 60 épocas, seed 0: +0,45 [−0,17; 1,03] de BOA por ROI | E12, E19 |
| **Inversão por seed** | Com uma seed por modelo, o vencedor OCM × Swin em sombra muda em 32% das escolhas (entropia cruzada) e 4% (Focal Tversky) | E12 |
| **Concordância entre métricas** | Em sombra, τ entre BOA mediano e F1 = −0,21 nas 8 redes; o 1º em BOA (Swin, Focal Tversky) é o 3º em F1, e o 1º em F1 (OCM, entropia cruzada) é o 5º em BOA | E12 |
| **Tabelas exatas** | Precisão, revocação, F1 e IoU dos 16 modelos | E12, `class-metrics-all-models-l1c-test.csv` |
| **Focal Tversky no mesmo ponto de operação** | Na mesma revocação, a precisão da Focal Tversky é menor no OCM (−2,54 [−3,73; −1,30]) e no convnext (−1,96), e inconclusiva na regnety e no Swin. Vale para 30 épocas (E19) | E13 |
| **OCM − Swin no mesmo ponto de operação** | Com entropia cruzada, +0,78 vira 0,00 [−0,49; 0,48] a 80% de revocação | E13 |
| **O BOA mediano premia excesso de sombra** | Um viés constante leva o OCM de 89,8 a 93,5 de BOA mediano, com a precisão indo de 82% a 65% e o F1 de 79,6 a 75,7 | E13 |
| **Validação externa, KappaSet** (9.237 sub-tiles, 1.077 produtos) | O viés do CloudSEN12+ sobe o BOA mediano do OCM de 90,6 para 92,1 e derruba o F1 de 66,0 para 56,9; OCM − Swin com entropia cruzada = +0,29 [−0,14; 0,73]; a Focal Tversky perde ~2 pontos de F1 nas quatro redes e não separa melhor em nenhuma; τ entre BOA mediano e F1 = −0,36 | E14 |
| **O preço embutido no BOA** | No patch mediano com sombra (12,3% dos pixels), 1 pixel perdido pesa como 7,2 falsos; 304 dos 975 patches não têm sombra e ficam fora do BOA de sombra, com 13% dos falsos positivos do OCM | E15 |
| **Nuvem como controle** | O viés escolhido rende −0,06 a +0,07 de BOA mediano em nuvem, contra +3,7 a +4,2 em sombra | E16 |
| **Viés por raridade** | O melhor viés cai da classe rara para a comum nos três casos; em nuvem vai de +1,5 a +2,2 no grupo mais raro a −1,4 a −1,6 no mais comum; em sombra varia menos que o previsto. A queda tem intervalo acima de 0 em todas as redes, menos na regnety no KappaSet | E16, E18, `vies-previsto-e-melhor.png` |
| **OmniCloudMask 1.0 a 4.0** | O viés rende +3,5 a +4,5 de BOA e tira 17 a 23 de precisão. Na mesma revocação, 3.0 − 2.0 (mesmas redes, mais dados): precisão +3,01 [1,86; 4,10], BOA mediano +0,17 [−0,37; 0,53]; 2.0 − 1.0 (outra rede, mesmos dados): +0,92 e −0,54, não sustentadas depois da correção (E18); 4.0 − 3.0: −0,05 e +0,27 | E16 |
| **KappaSet sem áreas repetidas** | Conclusões de E14 mantidas; OCM − Swin na mesma revocação passa a +0,48 [0,01; 0,93] de BOA por produto, com precisão inconclusiva | E16 |
| **Intervalos e testes** | Os três resultados centrais se sustentam com reamostragem de regiões e seeds e correção de Holm. Ganho em sombra menos ganho em nuvem, no OCM: +3,72 [3,14; 4,35] de BOA mediano | E18 |
| **Dobro de épocas**, seed 0 | OCM com entropia cruzada: a constante rende +3,50 de BOA mediano (30 épocas: +3,74) e tira 15,94 de precisão. OCM − Swin na mesma revocação: −0,30 [−0,70; 0,15] de BOA por ROI. Focal Tversky − entropia cruzada no OCM: precisão −0,93 [−1,88; 0,08], contra −3,03 [−3,99; −2,08] com 30 épocas; F1 empatado em 80,08 | E19 |
| **Patches sem sombra** | O ganho com a constante se sustenta no CloudSEN12+ nas quatro formas de contar (menor limite inferior 1,23); no KappaSet só na nossa, que é a do código do CloudSEN12. O BOA do mesmo modelo muda 9,3 a 10,4 pontos com a forma; entre os 8 modelos, na nossa, a diferença é de 1,4 | E20 |
| **Máscara final**, 29/12/2026 | A constante de sombra derruba o BOA mediano de nuvem + sombra: OCM −1,03 [−1,80; −0,37], OmniCloudMask 1.0 −2,72 [−3,63; −1,50]; KappaSet, −2,50 a −3,41. Sustentada nos 12 casos e nas quatro formas de contar | E22, `final-mask.csv` |
| **Pixel limpo retirado** | CloudSEN12+: de 4,5–6,7% para 7,0–10,0%. KappaSet: de 9,2–14,2% para 12,3–18,1% | E22, `clear-pixel-cost.csv` |
| **Ganho sem custo** | Constante de maior F1 na validação: +0,55 a +1,59 de BOA mediano em sombra, F1 igual ou maior | E22, `shadow-gain-split.csv` |
| **Revocação exata, 70% a 90%** | 3.0 − 2.0 a 80%: precisão +3,32 [1,60; 5,28], BOA de todos os pixels +0,22 [0,10; 0,36], BOA mediano +0,04 [−0,66; 0,59]. Corrige os valores de E16 para 4.0 − 3.0 e 2.0 − 1.0 | E22, `exact-recall.csv` |
| **Curva de custo**, 30/12/2026 | A constante da nota de sombra ganha de não somar nada acima de 1,3 a 1,9 pixel limpo por pixel contaminado (KappaSet, 0,9 a 1,2) e é a melhor entre 2,1 e 3,5 (KappaSet, 1,2 a 1,7). As três previsões registradas falharam, no todo ou em parte | E23, `cost-curve-prices.csv` |
| **Cenas reais**, 30/12/2026 | Três cenas escolhidas por regra escrita antes. Na mais comum (56% dos patches), sombra 91,7 → 94,0 e máscara 94,0 → 91,6 no OCM | E24, `fig5.pdf`, `figs3.pdf` |
| **Sem as bordas do rótulo**, 30/12/2026 | Sem 20 m de cada lado, a contradição se sustenta nos 8 modelos: sombra +1,87 a +2,36 (era +3,45 a +4,50), máscara −0,91 a −2,65 (era −1,00 a −2,65). Também com 10 e 50 m. No teste inteiro, 56% a 63% do pixel limpo perdido está a mais de 50 m de qualquer borda | E25, `label-edges-scores.csv`, `figs4.pdf` |
| Protocolo auditado | Divisão por ROI sem vazamento; LR e checkpoint escolhidos na validação; defeito do recorte corrigido | E02, E03, E05 |

### Falta, em ordem (tudo opcional)

| # | O quê | Que crítica responde | Custo |
|---|---|---|---|
| 1 | **Varredura de nuvem nas versões publicadas** | "O controle só cobre as redes de vocês" | Só inferência; opcional |
| 2 | **Onde cai a sombra falsa:** água, solo escuro, relevo. Ganhou peso com E25, porque a maior parte do pixel limpo perdido está longe das bordas | "Que superfícies confundem?" | Inferência e um mapa de cobertura; opcional |
| 3 | **Uma segunda perda, a Dice**, e **PixBox S2** | Críticas que perderam peso com o novo centro | Opcional; não recomendado agora |

O dobro de épocas e a sobreposição com os dados do OmniCloudMask 3.0 e 4.0 já rodaram, em
[`double_epochs_molab.py`](../../notebooks/05_l1c13_training/double_epochs_molab.py) (E17 e E19).

**Previsões registradas em 28/12/2026, antes de rodar, sobre os patches sem sombra (E20)** `[SUGESTÃO DE IA]`. Três formas de contá-los, além
da nossa, que os deixa fora: (a) o BOA é só a revocação do resto; (b) a revocação de sombra vale 100, como a opção `zero_division=1` do tutorial
do CloudSEN12; (c) ela vale 0. O viés é escolhido de novo na validação em cada forma.
- em (a) e (b) o ganho em sombra encolhe, porque esses patches vão para o topo da distribuição, mas o intervalo fica acima de 0;
- em (c) o ganho cresce;
- em nuvem, o ganho fica dentro de ±1 ponto nas três;
- na mesma revocação, o BOA mediano de 3.0 − 2.0 fica abaixo de 1 ponto nas três.

**O que deu:** no CloudSEN12+ as três primeiras se confirmaram. Duas partes falharam: no KappaSet o ganho vira perda em (a) e (b), e em (c) a 3.0 fica 1,27
ponto **abaixo** da 2.0, embora seja mais precisa.

**Previsões registradas em 26/12/2026, antes de rodar, e o que deu (E17, E19)** `[SUGESTÃO DE IA]`:
- **Sobreposição:** poucos ou nenhum patch de teste divide lugar com o scribble e o 2k. Sem os que dividirem, o ganho de precisão de
  3.0 − 2.0 na mesma revocação continua acima de zero. **Confirmada em 26/12/2026 (E17):** são 5 dos 975, e o ganho vai de +3,01 a
  +2,69 [1,43; 3,96] no corte mais severo.
- **Dobro de épocas, viés:** a constante ainda rende mais de 2 pontos de BOA mediano no OCM com entropia cruzada, e tira precisão.
  **Confirmada:** +3,50, com −15,94 de precisão.
- **Dobro de épocas, perda:** no OCM e na mesma revocação, a Focal Tversky não ganha precisão. **Confirmada** (−0,93 [−1,88; 0,08]), mas a
  perda de precisão deixa de ser clara. Na convnext, fora da previsão, ela ganha +1,20 [0,03; 2,45].
- **Dobro de épocas, redes:** na mesma revocação, a diferença OCM − Swin em BOA por ROI fica abaixo de 1 ponto. **Confirmada:**
  −0,30 [−0,70; 0,15].

Uma seed só mostra se a conclusão é frágil, e a da perda é. **Decisão (27/12/2026):** o artigo limita a afirmação sobre a Focal Tversky a 30 épocas
e mostra o resultado de 60 como teste de sensibilidade, sem treinar mais seeds.

**Previsões registradas em 25/12/2026, antes de rodar, e o que deu (E16):**

| Previsão | Resultado |
|---|---|
| Em nuvem, o melhor viés fica perto de 0,2 e o ganho é menor que 1 ponto | Confirmada: viés de −0,3 a 0,1, ganho de −0,06 a +0,07 |
| O melhor viés cai da classe mais rara para a mais comum, em sombra e em nuvem, e fica negativo onde a nuvem cobre quase tudo | Confirmada na direção. Em sombra a queda é bem menor que a prevista. Dois grupos saem da ordem: um no Swin, no CloudSEN12+, e um no OCM, no KappaSet, por 0,04 |
| No KappaSet, a raridade prevê um viés maior que o medido | Confirmada, menos no grupo em que a sombra é mais comum, onde os dois quase coincidem |

Complementos baratos, mantidos do plano de 10/12:
- **Custo:** feito (E21). Parâmetros, operações e tempo em CPU das quatro redes; a velocidade em GPU não foi medida.
- **Recurso aberto:** contagens de confusão por patch de todos os modelos, seeds e perdas, mais o código de avaliação.

Conjuntos externos (detalhes do plano de 10/12):
- **PixBox S2:** 17.351 pixels de especialista em 29 produtos L1C, 28 disponíveis (D11). Tem 1.246 pixels de sombra, 361 deles também nuvem. Sobreamostra casos difíceis. É o elo com os números publicados do OCM. Limites: amostra pontual, sem BOA por patch nem cauda. `[A VERIFICAR]` se traz as 13 bandas.
- **PixBox L8:** 18.830 pixels em 11 produtos; só os modelos R-G-NIR rodam.
- **KappaSet:** feito (E14). 9.251 sub-tiles S2 L1C com máscaras densas e as 13 bandas, licença CC BY 4.0. Dois produtos repetidos do
  CloudSEN12+ ficaram fora. A 3.0 e a 4.0 treinaram nele e não entram. Diferenças de rótulo e reamostragem em D23.
- **Reserva:** Sentinel-2 Cloud Mask Catalogue ([Zenodo](https://doi.org/10.5281/zenodo.4172870)).

---

## 2. Literatura

Tabela completa em [novidade-artigo-1.md](../literatura/novidade-artigo-1.md). Em resumo:

- **Já é conhecido e será citado como ponto de partida, não como achado:**
  - limiar e perda se confundem: [Nordström 2025](https://doi.org/10.1109/CVPR52734.2025.01939) em segmentação médica e
    [Choi 2026](https://openreview.net/forum?id=0Rtj4OqLxf) em raio X, com 10 perdas e 3 seeds.
    Choi também compara com o limiar ajustado na validação e com a revocação igualada, então esse desenho não é novo;
  - o limiar ótimo cresce com a frequência da classe: [Bice 2021](https://doi.org/10.1002/acm2.13331), com Dice, em 10 estruturas anatômicas;
  - o ótimo do erro balanceado é um viés constante: [Menon 2021](https://arxiv.org/abs/2007.07314);
  - **escolher pela acurácia balanceada é escolher por custo, com um preço que muda com a frequência da classe:** [Smits 2010](https://doi.org/10.1186/1471-2288-10-89), lido na íntegra, para o índice de
    Youden. A curva de custo é de [Drummond e Holte 2006](https://doi.org/10.1007/s10994-006-8199-5);
  - um algoritmo pode achar mais sombra e ter a pior separação entre limpo e não limpo: [Tarrio 2020](https://doi.org/10.1016/j.srs.2020.100010), com o Tmask. É o precedente mais próximo do nosso centro;
  - avaliar pela média das classes já equivale a supor outra frequência delas: [Tian 2020](https://doi.org/10.48550/arXiv.2010.11820), lido em trechos;
  - corrigir a decisão pela raridade acha mais da classe rara e aumenta os falsos positivos: [Chan 2019](https://doi.org/10.48550/arXiv.1901.08394) e a
    [continuação](https://doi.org/10.48550/arXiv.1912.07420), lidos em trechos;
  - recalibrar sistemas publicados, sem mudar a ordem dos pixels, inverte comparações em eventos raros, com outra métrica (CSI): [Munim 2026](https://doi.org/10.48550/arXiv.2609.33457). Em segmentação
    comum, quase nada muda. Lido por resumo automático;
  - a acurácia balanceada esconde falsos positivos em classe rara: [Reinke 2024](https://doi.org/10.1038/s41592-023-02150-0), na
    Figura 5a. O trabalho irmão, [Metrics reloaded](https://doi.org/10.1038/s41592-023-02151-z), aponta que ela não olha a precisão, ao contrário
    do MCC, e recomenda relatar também a matriz de confusão inteira;
  - ajustar limiar no CloudSEN12: [Cal e Tiscornia 2026](https://doi.org/10.1080/01431161.2026.2747320), em produtos prontos, pelo IoU mediano, para
    nuvem e para nuvem com sombra juntas; [Cal 2026](https://doi.org/10.1016/j.rsase.2026.101990), para sombra sozinha, também pelo IoU, e
    com um ranking de métodos por BOA mediano; [Fugihara 2026](https://openreview.net/forum?id=0X7yZncUk6). Nenhum trata do que o BOA paga, no que foi lido;
  - várias seeds no CloudSEN12+: [GEO-Bench-2](https://doi.org/10.48550/arXiv.2511.15658). O nosso protocolo segue o dele.
- **O que não encontrei** (OpenAlex, SciSpace, Lacuna e web, 25, 29 e 30/12/2026; não prova ineditismo): quanto o BOA do CloudSEN12 paga por
  prever sombra demais, e uma mesma mudança que suba a nota de sombra e derrube a da máscara final. A segunda parte teve busca própria em 30/12, quase toda por título e resumo.
- **Ler antes de submeter:** "Make more pixels usable", ISPRS Journal 2026 (https://doi.org/10.1016/j.isprsjprs.2026.04.039). O resumo fala de um índice com limiar ajustável pelo usuário, não de métrica. E, achados por um agente e ainda não lidos por nós,
  [Foody 2023](https://doi.org/10.1371/journal.pone.0291908) (raridade e rótulo imperfeito),
  [Luo 2025](https://doi.org/10.1016/j.srs.2025.100278) (sombra no CloudSEN12+ em F1) e [Aybar 2023](https://doi.org/10.1109/IGARSS52108.2023.10282381) (rótulos do KappaSet).
- **O BOA já era usado em nuvem:** o CMIX ([Skakun 2022](https://doi.org/10.1016/j.rse.2022.112990)) o usa porque os conjuntos tinham nuvem e céu limpo
  desbalanceados. Mas a primeira edição do CMIX só avalia nuvem e deixa a sombra de fora (a segunda a avalia, segundo um agente: conferir). O CloudSEN12 usa a mesma métrica também em sombra, que é bem mais rara.
- **Por que importa:** o CloudSEN12 ([Aybar 2022](https://doi.org/10.1038/s41597-022-01878-2)) justifica o BOA como equilíbrio entre os dois
  erros, uma revisão recente indica BOA ou mIoU para classes desbalanceadas ([Anzalone 2024](https://doi.org/10.3390/app14072887)), e o avanço
  publicado em sombra é dado em BOA: +2,8% no CloudS2Mask ([Wright 2024](https://doi.org/10.1016/j.rse.2024.114122)), menos que o que
  uma constante rende aqui. São rótulos e modelos diferentes, então a comparação dá a escala; não diz que aquele ganho é falso.
- **Comparações de nuvem com uma rodada por modelo:** MSCloudCAM ([arXiv 2510.10802](https://doi.org/10.48550/arXiv.2510.10802)) e
  Cloud-Adapter ([Zou 2025](https://doi.org/10.1109/TGRS.2025.3597410)). [López-Puigdollers 2021](https://doi.org/10.3390/rs13050992)
  treinou 10 cópias de cada modelo, mas não tratou sombra à parte.
- **Focal Tversky:** [Abraham 2019](https://doi.org/10.1109/ISBI.2019.8759329) e [Salehi 2017](https://doi.org/10.1007/978-3-319-67389-9_44). Salehi vê
  a sensibilidade subir e a especificidade cair com β, e em Abraham a precisão cai em lesões de pele. Nenhum ajusta o limiar antes de comparar. Já usada no CloudSEN12+ sem ablação ([arXiv 2604.08956](https://doi.org/10.48550/arXiv.2604.08956)). Em inundação,
  [Garg 2023](https://arxiv.org/abs/2302.08180) também viu as probabilidades saturarem.
- **A mesma troca em sombra, no próprio JSTARS:** [Mohajerani 2021](https://doi.org/10.1109/JSTARS.2021.3070786), com a Jaccard filtrada, sobe a revocação de
  sombra de 67,9 para 75,8 e baixa a precisão de 79,1 para 75,1, com um treino por perda. O [KappaMask](https://doi.org/10.3390/rs13204100) relata precisão e
  revocação de sombra por método, além do Dice: é um bom exemplo do relato que recomendamos.
- **Outras, a citar:** variância em benchmarks ([Bouthillier 2021](https://doi.org/10.48550/arXiv.2103.03098)) e PANGAEA
  ([Marsocci 2024](https://doi.org/10.48550/arXiv.2412.04204), não lido na íntegra).

---

## 3. Roteiro

### 1. Introdução (cerca de 900 palavras)
Função: o leitor entende que uma nota maior em sombra pode vir com uma máscara pior avaliada.

- P1: quem usa Sentinel-2 aplica nuvem e sombra como uma máscara só. A sombra é a parte difícil: tem 9,6% dos pixels do teste, contra 37,6% de nuvem `[AUTOR: E21]`, e os algoritmos avaliados
  no CloudSEN12 deixam muita dela de fora `[FONTE: Aybar 2022]`.
- P2: por isso o avanço em sombra é medido à parte, em BOA mediano, a métrica do benchmark `[FONTE: Aybar 2022; Wright 2024]`. O CloudSEN12 e o CloudS2Mask publicam também a coluna válido/inválido, mas as duas são
  lidas lado a lado sem dizer que podem discordar `[FONTE: Aybar 2022]`. Um sinal já existia: em Tarrio 2020, o algoritmo que mais acha sombra é o pior em separar limpo de não limpo `[FONTE: Tarrio 2020]`.
- P3: mas dar o mesmo peso a uma classe rara e ao resto equivale a pôr um preço nos erros, que muda com a frequência da classe `[FONTE: Smits 2010; Tian 2020]`, e o ótimo passa a ser prever a rara a mais `[FONTE: Menon 2021; Reinke 2024]`. Em
  segmentação, isso acha mais da classe rara e aumenta os falsos positivos `[FONTE: Chan 2019]`, e o limiar ótimo já foi ligado à raridade `[FONTE: Bice 2021]`.
- P4: portanto, perguntamos o que essa preferência faz com a máscara que o usuário aplica. Não encontramos quem medisse isso no CloudSEN12. Contribuição, os três resultados e o recurso aberto
  (contagens por patch e por constante).

### 2. Dados e protocolo (cerca de 1.100 palavras)
Função: mostrar que a comparação é justa e reprodutível.

- P1: CloudSEN12+ p509 de alta qualidade (8.490 / 535 / 975 patches; 195 ROIs no teste). Divisão por ROI auditada, sem vazamento. Recorte de 509 corrigido `[AUTOR: E02, E05]`.
- P2: KappaSet como conjunto externo: 9.237 blocos, 1.077 produtos, sem os 2 produtos repetidos `[AUTOR: E14]`.
- P3: modelos publicados: OmniCloudMask 1.0 a 4.0. Uma tabela diz o que mudou em cada versão. Elas são comparadas entre si e nunca com os nossos modelos `[AUTOR: E06, E16, D20]`.
- P4: redes treinadas aqui: regnety_004 e convnextv2_nano em U-Net, o ensemble das duas (OCM) e Swin-T + UPerNet; 13 bandas L1C, primeira camada adaptada pelo timm `[AUTOR: E07, D18]`.
- P5: protocolo único: fine_tune 15 + 15 épocas, lote efetivo 128, aumentos do OCM, entropia cruzada, LR buscado por rede na validação, 5 seeds `[AUTOR: E03, E04]`.
- Material complementar: a Focal Tversky, com a convenção por extenso: peso 0,7 no falso negativo, 0,3 no falso positivo e expoente 0,75 `[FONTE: Abraham 2019; Salehi 2017]`.

### 3. Avaliação (cerca de 1.000 palavras)
Função: definir cada medida e teste antes dos resultados.

- P1: BOA por patch e a mediana, nas três colunas do CloudSEN12: nuvem, sombra e válido/inválido. Patches sem a classe ficam de fora, como no código do CloudSEN12 `[FONTE: github.com/cloudsen12/figures]`;
  outras três formas no material complementar `[AUTOR: E20]`.
- P2: a conta: um pixel perdido vale (1 − π)/π falsos, com π a fração da classe; daí o preço que o BOA embute `[FONTE: Smits 2010]` e a constante esperada, ln((1 − π)/π) `[FONTE: Menon 2021]` `[AUTOR: E15]`. O custo da
  máscara: pixel limpo retirado mais k vezes a contaminação deixada, com k declarado `[FONTE: Drummond e Holte 2006]` `[AUTOR: E23]`. Na mesma revocação, o BOA só muda
  por metade da queda de falsos positivos `[AUTOR: E22]`.
- P3: a constante: escolhida na validação pelo BOA mediano de sombra, lida no teste. O que se mede com ela: as duas colunas, precisão, F1, pixel limpo retirado, contaminação deixada e área prevista sobre a
  anotada `[AUTOR: E13, E22]`.
- P4: comparação na mesma revocação, igualada de forma exata no teste, de 70% a 90% `[AUTOR: E22]`.
- P5: incerteza: bootstrap de ROIs e seeds; teste por troca dentro da ROI, com Holm em cada tabela. Há diferença quando o intervalo exclui 0 e o p corrigido fica abaixo de 0,05. O menor p possível
  é limitado pelos 10.000 sorteios, e a escolha da constante não entra no intervalo `[AUTOR: E12, E18]`.

### 4. Resultados (cerca de 2.200 palavras)
Função: mostrar a contradição, o preço dela e a causa.

- P1: a mesma constante sobe uma coluna e derruba a outra. OCM: sombra de 89,8 para 93,5, máscara de 91,5 para 90,5. Nos oito modelos, sombra +3,5 a +4,5 e máscara −1,0 a −2,7
  `[AUTOR: E18, E22]`. Figura 1a e b: [`fig1.pdf`](figuras/fig1.pdf). Patch a patch, as notas se separam em 56% deles, sobem juntas em 32% e caem juntas em 12,5%; elas discordam mais onde há pouco céu limpo
  `[AUTOR: E24]`. Figura 5, com cenas reais: [`fig5.pdf`](figuras/fig5.pdf); as mesmas com o OmniCloudMask 4.0, no material complementar ([`figs3.pdf`](figuras/figs3.pdf)). A contradição não vem
  só das bordas do rótulo: sem 20 m de cada lado ela continua nos oito modelos, o ganho em sombra cai à metade e a queda da máscara não muda `[AUTOR: E25]` ([`figs4.pdf`](figuras/figs4.pdf), complementar).
- P2: e não é particularidade do conjunto: no KappaSet, sombra +0,9 a +1,7 e máscara −2,5 a −3,4, previsto antes de rodar. A queda da máscara vale nas quatro formas de contar; o ganho em sombra, não
  `[AUTOR: E20, E22]`.
- P3: porque a nota de sombra cobra pouco pelo pixel limpo. A máscara passa a retirar de 4,5% a 6,7% para 7,0% a 10,0% do que é limpo, e deixa passar 1,6 a 2,3 pontos a menos de contaminação. O F1 da máscara
  quase não muda `[AUTOR: E22]`. Figura 1c.
- P4: mas parte do ganho é legítima. Os modelos preveem 0,89 a 0,95 da área de sombra; a constante de maior F1 corrige isso, rende 0,6 a 1,6 e não custa F1. O resto leva a área a 1,34 a 1,53
  `[AUTOR: E22]`.
- P5: a causa está na conta: somando os pixels, a constante prevista (2,24) bate com a medida (2,0 a 2,4), e em nuvem as duas ficam perto de 0,5 `[AUTOR: E22]`. Por patch, a melhor constante cai da
  classe rara para a comum, em sombra e em nuvem. A raridade não é tudo: com a mesma fração, sombra ainda pede constante maior `[AUTOR: E16, E18, E22]`. Figura 2: [`fig2.pdf`](figuras/fig2.pdf).
- P6: portanto as duas colunas discordam porque cobram preços diferentes. A de válido/inválido embute 1,1 pixel limpo por pixel contaminado; a constante da nota de sombra só compensa acima de 1,3 a 1,9 e é a melhor
  entre 2,1 e 3,5. Mais da metade dos pixels que viram sombra (51% a 55%) já tinha saído como nuvem: mudam a nota de sombra, e na máscara não mudam nada `[AUTOR: E23]`. Figura 4: [`fig4.pdf`](figuras/fig4.pdf).
- P7: pela mesma conta, a métrica comprime ganho de precisão. O OmniCloudMask 3.0 tem 3,3 pontos a mais que o 2.0 na mesma revocação, e isso vale 0,22 de BOA. Como publicado, o BOA mediano separa os
  dois (+0,88), porque ali a 3.0 também tem mais revocação `[AUTOR: E16, E22]`. Figura 3: [`fig3.pdf`](figuras/fig3.pdf).
- P8: portanto a ordem dos modelos em sombra é frágil: os oito cabem em 1,4 ponto, e uma constante de 0,1 a 0,4 em um só o põe na frente. A vantagem do OCM sobre o Swin some na mesma revocação
  `[AUTOR: E13, E22]`.
- Material complementar: precisão, F1 e nuvem ao longo da constante ([`figs1.pdf`](figuras/figs1.pdf)); redes e perdas na mesma revocação ([`figs2.pdf`](figuras/figs2.pdf)), com a Focal Tversky em 30 e 60 épocas e o aviso
  de que o BOA maior dela só aparece na mediana; dobro de épocas (E19), inclusive OCM − Swin = −0,40 [−0,79; −0,04] de BOA mediano; formas de contar (E20); custo das redes (E21); inversão por seed, τ entre
  métricas, cauda e R-G-NIR (E06, E09, E12, E14). Legendas em [`legendas.md`](figuras/legendas.md).

### 5. Discussão (cerca de 1.100 palavras)
- P1: o que relatar, em um quadro `[SUGESTÃO DE IA]`: as três colunas; precisão e revocação de sombra; área prevista sobre a anotada; como o ponto de operação foi escolhido; a forma de contar patches sem a
  classe; seeds.
- P2: quando a constante é a escolha certa: se um pixel contaminado vale 2 a 3 pixels limpos, o que combina com quem prefere perder observação limpa a deixar contaminação
  `[FONTE: Tarrio 2020]`. Com k = 2, não somar nada custa 4% a 8% mais que o possível; a constante, no máximo 2,5% `[AUTOR: E23]`. O preço precisa ser declarado, não herdado da raridade.
- P3: para quem usa: escolher k, achar a constante de menor custo na validação e conferir a coluna da máscara. A regra ln k só serve até k ≈ 2, porque os modelos não são calibrados `[AUTOR: E23]`. O valor não se transfere: no KappaSet, a constante de maior F1 é negativa no OCM `[AUTOR: E14]`.
- P4: limites que pesam:
  - um conjunto de treino e um externo, com rótulos de protocolos diferentes; o KappaSet tem 7% de sombra e cerca de 62% de pixels contaminados;
  - a máscara é julgada pela mesma métrica que o artigo discute, por isso relatamos também pixel limpo e contaminação;
  - cada versão publicada é um modelo só, muda mais de uma coisa por vez, e o artigo não diz por que uma é mais precisa;
  - a borda do rótulo é ambígua: metade dos pontos que a nota de sombra ganha está a até 20 m dela. A queda da máscara, não `[AUTOR: E25]`. O teste não cobre uma nuvem fina ou uma sombra inteira mal rotulada, nem foi feito no KappaSet.
- Os demais limites vão para o material complementar: 5 seeds com divisão e busca de LR fixas (Bouthillier 2021), orçamento de épocas da Focal Tversky, sobreposição com dados sem índice público (E17), nuvem fina e
  espessa somadas, revocação exata lida com os rótulos do teste.

### 6. Conclusão (cerca de 300 palavras)
- P1: a contribuição em uma frase, os três números que a sustentam e o quadro do que relatar.

---

## 4. Objeções mais fortes

**"Isso já se sabe: limiar troca precisão por revocação, e acurácia balanceada engana com classe rara."**

Resposta: o princípio, sim, e o artigo cita quem mostrou (Menon 2021, Tian 2020, Chan 2019, Bice 2021, Reinke 2024, Choi 2026). O que não encontramos é a consequência: a mesma mudança recebe notas opostas em duas
colunas do benchmark que a área usa, em modelos publicados e em outro conjunto. O tamanho também é novo: 3,5 a 4,5 pontos, mais que o espaço de 1,4 entre os oito modelos.

**"Vocês usam a mesma métrica que criticam."** De propósito. O argumento é que duas colunas da mesma tabela se contradizem, sem dizer que uma está certa. Precisão, F1, pixel limpo e contaminação são relatados ao lado.

**"O F1 da máscara quase não muda, então não há problema."** Certo, a máscara não fica pior em tudo. Ela troca 1,3 a 1,9 pixel limpo por pixel contaminado. O problema é uma nota de sombra 4 pontos maior ser lida como avanço.

**"Para mim, perder sombra é muito pior."** Então a constante compensa, e o artigo diz a partir de quando: 1,3 a 1,9 pixel limpo por pixel contaminado. Acima de 3,5, uma constante ainda maior é melhor (E23). O que ele pede é que esse preço seja declarado.

**"Smits já mostrou isso em 2010."** Mostrou o princípio, para testes médicos, e o artigo parte dele. Aqui ele explica por que duas colunas de um benchmark em uso se contradizem, com os dois preços medidos em oito modelos.

**"A troca está toda na borda, onde o rótulo é duvidoso."** Não está. Sem 20 m de cada lado das bordas, a contradição se sustenta nos oito modelos, e a queda da máscara é a mesma (E25). O que mora em boa parte ali é o ganho em sombra: ele cai à metade.

**"Só vale para os seus modelos."** O OmniCloudMask 1.0 a 4.0 cobre modelos de terceiros, e o KappaSet, outro conjunto (E16, E22).

**"O efeito vem da sua forma de contar patches."** A forma é a do código do CloudSEN12. A queda da máscara aparece nas quatro formas, nos dois conjuntos. O ganho em sombra no KappaSet depende da forma, e o artigo diz (E20, E22).

**"Então o BOA está errado?"** Não. Ele responde a uma pergunta em que perder sombra custa cerca de 7 vezes mais. O problema é não dizer isso.

**"Estão subtreinados."** Com 60 épocas, o ganho com a constante no OCM vai de +3,74 para +3,50 (E19). O efeito na máscara não foi refeito com 60 épocas.

**"O OCM de vocês não é o OmniCloudMask atual."** Certo. O artigo chama o nosso de "OCM (redes da 1.0), treinado aqui" e não o compara com as versões publicadas.

---

## 5. Verificações de IA

- **Contribuição principal:** comparação de modelos com foco em avaliação. Com isso, agora sabemos que uma mesma mudança, sem treino, recebe notas opostas em duas colunas do benchmark, porque cada uma embute um preço, e a partir de que preço ela compensa.
- **O que continua válido com novos modelos:** o protocolo de relato, a análise de ponto de operação e as contagens por patch abertas, que servem para reavaliar qualquer modelo novo.
- **Riscos de evidência:**
  - separação de dados: OK (por ROI, auditada);
  - uso do teste: OK (constante escolhida só na validação); a revocação exata usa os rótulos do teste, só para comparar modelos, e isso precisa ser dito;
  - comparação justa: OK (mesmo protocolo, LR buscado por rede e por perda);
  - métrica: OK (BOA, F1, IoU, cauda, concordância em E12);
  - variação: OK (5 seeds, nos intervalos de E12, E13, E14 e E18; Holm e equivalência em E18); 5 seeds ainda subestimam a variação;
  - causa do ganho: OK para a constante; a comparação entre perdas depende do orçamento (E19);
  - generalização: a queda da máscara vale nos dois conjuntos e em todas as formas de contar (E22); o ganho em sombra no KappaSet depende da forma (E14, E20); os valores absolutos não são comparáveis entre os conjuntos;
  - reprodução: OK se o repositório e as contagens forem publicados;
  - limitação L1: os modelos R-G-NIR treinaram com o recorte antigo, por isso ficam no material complementar.

---

## 6. Veículo e condições de publicação

**Decisão: IEEE JSTARS.** Motivos, em ordem de peso:
1. **Custo.** O acordo CAPES–IEEE cobre a taxa em periódicos híbridos e totalmente abertos do IEEE, para artigos aceitos entre
   05/11/2024 e 30/10/2027 com autor correspondente de instituição participante. O JSTARS é totalmente aberto (APC de US$ 1.800
   sem o acordo). `[A VERIFICAR: se a instituição do autor está na lista e se o JSTARS está na lista de títulos]`
2. **Espaço.** O argumento precisa de seeds, métricas, perda, ponto de operação e validação externa. Não cabe nas 5 páginas do
   GRSL.
3. **Encaixe.** Já publicou a perda para nuvem e sombra mais próxima daqui (Mohajerani 2021).

| Alternativa | Por que não agora |
|---|---|
| Remote Sensing (MDPI) | Publicou o precedente mais próximo (López-Puigdollers 2021), então é o plano B. Taxa de CHF 2.700, e não encontrei acordo da CAPES que a cubra |
| IEEE GRSL | Máximo de 5 páginas; serve só se o artigo for reduzido à perda e às métricas |
| IEEE TGRS | Coberto pelo acordo, mas espera contribuição de método, e aqui a contribuição é de avaliação `[SUGESTÃO DE IA]` |

| Critério | Situação | O que fazer |
|---|---|---|
| Encaixe | Pendente | O JSTARS publica trabalho aplicado de sensoriamento remoto; conferir com o orientador |
| Contribuição | Pendente | Buscas em 25, 28, 29 e 30/12/2026, sem trabalho igual; Tarrio 2020 é o mais próximo. Falta ler o artigo do ISPRS Journal e ouvir o orientador |
| Evidência | OK | Números feitos, com intervalos, testes, conjunto externo, formas de contar e curva de custo (E16, E18, E19, E20, E22, E23), figura com cenas reais (E24) e teste das bordas do rótulo (E25) |
| Viabilidade | OK | Nada obrigatório exige treino novo |
| Ética e direitos | OK para publicar | CloudSEN12+ CC BY; KappaSet CC BY 4.0. Pesos do OmniCloudMask conferidos em 28/12/2026: 2.0 a 4.0 MIT, 1.0 CC BY-NC 4.0. O artigo publica contagens, números e, nas figuras 5 e S3, três imagens com os mapas; as imagens pedem o crédito ao CloudSEN12+ e ao Copernicus. Nenhuma licença impede. **Se os nossos pesos forem abertos, tratar como não comerciais:** o convnextv2_nano pré-treinado que usamos é CC BY-NC 4.0, o mesmo motivo que os autores dão para a 1.0. PixBox: conferir só se entrar |
| Formato | Pendente | Regras lidas em 28/12/2026, na lista abaixo da tabela. Limite de páginas e cobrança por página não constam: perguntar à revista `[A VERIFICAR]` |
| Uso de IA | Pendente | O IEEE exige declarar, nos agradecimentos, o conteúdo gerado por IA, inclusive código, com o sistema e as seções |

Regras de formato do JSTARS, lidas em 28/12/2026:
- modelo do IEEE em duas colunas, espaço simples, de preferência em LaTeX; 3 a 4 palavras-chave;
- resumo de 150 a 250 palavras, em um parágrafo, **sem siglas**, notas, referências ou equações. Portanto, escrever "balanced overall accuracy" por extenso;
- figuras em EPS, PS, TIFF ou PDF, com 600 dpi ou mais (400 em cor) e nome em minúsculas. PNG não está na lista. As nossas são PDF; as duas com cenas têm imagens a 600 dpi;
- legenda que se entende sozinha, e eixos com nome por extenso;
- ORCID, biografia e foto de cada autor; revisão com os autores identificados e pelo menos dois revisores;
- acesso aberto CC BY 4.0;
- não constam na página: limite de páginas, cobrança por excesso, regra de preprint e exigência de dados abertos.

Regras consultadas em 23/12/2026 (a primeira, de novo em 28/12/2026):
- [JSTARS, Information for Authors](https://www.grss-ieee.org/publications/jstars-information-for-authors/);
- [Acordo CAPES–IEEE](https://open.ieee.org/partners/capes-transformative-agreement/): não cobre páginas excedentes nem figuras em cor;
- [GRSL](https://www.grss-ieee.org/publications/geoscience-and-remote-sensing-letters/);
- [Remote Sensing, APC](https://www.mdpi.com/journal/remotesensing/apc);
- [IEEE, conteúdo gerado por IA](https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/).

Uso de IA a declarar:
- busca e triagem de literatura;
- desenho sugerido das análises;
- código de treino e avaliação escrito com assistência de IA (Claude), revisado e executado pelo autor;
- cálculo das tabelas de precisão e revocação a partir das contagens;
- código das figuras e rascunho das legendas;
- crítica do roteiro por quatro agentes e as contas de E22 e E23;
- este roteiro.

---

## 7. Antes de escrever (ordem)

1. Mostrar a frase da contribuição ao orientador e confirmar o veículo e o acordo CAPES–IEEE.
2. Ler o artigo do ISPRS Journal (precisa do PDF) e Foody 2023.
3. Escrever.

---

## 8. Artigo 2 (dissertação): bandas e foundation models

- **Experimento `rgb`:** OCM, Swin e DINOv3 ViT-L/16 de satélite em B04, B03 e B02 (pronto para treinar, D22). O DINOv3 foi publicado no TMLR em 04/2026 `[A VERIFICAR: referência final]`. Um trabalho do CVPRW 2026 relata que a versão de satélite não alcança a versão web no GEO-Bench `[A VERIFICAR: ler o original]`, por isso vale testar a versão web também `[SUGESTÃO DE IA]`.
  **Alerta (23/12/2026):** no CloudSEN12 do GEO-Bench-2, o DINOv3 ViT-L SAT fica em ~0,61 de Jaccard e o DINOv3 ConvNeXt-L web em ~0,70 (lidos no gráfico). O ConvNeXt-L web entrou no experimento (decisão do autor, 23/12/2026).
- **Fase 3:** DOFA congelado, 286 combinações de três bandas, classificador linear e kNN, reflectância × embedding, LOBO.
- **Fase 4:** retreinar as combinações vencedoras com o protocolo da Fase 2. A perda sai do artigo 1: entropia cruzada como principal, com F1 reportado.

---

## Fontes
- Smits, N. (2010). A note on Youden's J and its cost ratio. BMC Medical Research Methodology 10, 89. https://doi.org/10.1186/1471-2288-10-89 (lido na íntegra)
- Tarrio, K. et al. (2020). Comparison of cloud detection algorithms for Sentinel-2 imagery. Science of Remote Sensing 2, 100010. https://doi.org/10.1016/j.srs.2020.100010 (texto completo, por resumo automático: conferir os números na tabela antes de citar)
- Drummond, C.; Holte, R. C. (2006). Cost curves: an improved method for visualizing classifier performance. Machine Learning 65. https://doi.org/10.1007/s10994-006-8199-5 (não lido na íntegra)
- Tian, J. et al. (2020). Posterior re-calibration for imbalanced datasets. NeurIPS 2020. https://doi.org/10.48550/arXiv.2010.11820 (lido em trechos)
- Chan, R. et al. (2019). Application of decision rules for handling class imbalance in semantic segmentation. arXiv 1901.08394. https://doi.org/10.48550/arXiv.1901.08394 (preprint, lido em trechos)
- Munim, M. T. H. et al. (2026). A free knob: a sensitivity audit for calibration in threshold-based evaluation. arXiv 2609.33457. https://doi.org/10.48550/arXiv.2609.33457 (preprint, resumo automático)
- Nordström, M.; Maki, A.; Hult, H. (2025). The impact label noise and choice of threshold has on cross-entropy and soft-Dice in image segmentation. CVPR 2025, 20820–20829. https://doi.org/10.1109/CVPR52734.2025.01939 (lido na íntegra, sem o suplemento)
- Choi, S. et al. (2026). Hardly better than binary cross-entropy: imbalance-aware losses under tuned thresholds in long-tailed chest X-ray classification. ML4H 2026, Findings. https://openreview.net/forum?id=0Rtj4OqLxf (lido na íntegra)
- Menon, A. K. et al. (2021). Long-tail learning via logit adjustment. ICLR 2021. https://arxiv.org/abs/2007.07314 (seções 2 a 4)
- Cal, A.; Tiscornia, G. (2026). Beyond the SCL. International Journal of Remote Sensing. https://doi.org/10.1080/01431161.2026.2747320 (lido na íntegra, na versão aberta)
- Cal, A. (2026). CLOSDI: a novel spectral index for cloud shadow detection in Sentinel-2 imagery using NDVI and EVI2. Remote Sensing Applications: Society and Environment. https://doi.org/10.1016/j.rsase.2026.101990 (lido na íntegra)
- Fugihara, F. et al. (2026). Assessing the impact of threshold on cloud masking algorithms for downstream tasks. ICLR 2026, workshop ML4RS. https://openreview.net/forum?id=0X7yZncUk6 (lido em trechos)
- Wright, N. et al. (2024). CloudS2Mask. Remote Sensing of Environment 306, 114122. https://doi.org/10.1016/j.rse.2024.114122 (consultado para sombra, perda e tabela A.1)
- Anzalone, A.; Pagliaro, A.; Tutone, A. (2024). An introduction to machine and deep learning methods for cloud masking applications. Applied Sciences 14(7), 2887. https://doi.org/10.3390/app14072887 (consultada a seção 4.3)
- Farhadpour, S.; Warner, T. A.; Maxwell, A. E. (2024). Remote Sensing 16(3), 533. https://doi.org/10.3390/rs16030533
- Garg, S. et al. (2023). Cross modal distillation for flood extent mapping. arXiv 2302.08180. https://arxiv.org/abs/2302.08180 (preprint, seção 5.2)
- Nordström, M.; Hult, H.; Maki, A. (2023). Marginal thresholding in noisy image segmentation. arXiv 2304.04116. https://doi.org/10.48550/arXiv.2304.04116 (preprint)
- Bice, N. et al. (2021). A sensitivity analysis of probability maps in deep-learning-based anatomical segmentation. J Appl Clin Med Phys 22(8), 105–119. https://doi.org/10.1002/acm2.13331 (lido na íntegra)
- Mohajerani, S.; Saeedi, P. (2021). Cloud and cloud shadow segmentation for remote sensing imagery via filtered Jaccard loss function and parametric augmentation. IEEE JSTARS. https://doi.org/10.1109/JSTARS.2021.3070786 (preprint lido na íntegra)
- CLiSA (2023). arXiv 2311.17475. https://doi.org/10.48550/arXiv.2311.17475 (preprint, não lido na íntegra)
- Marsocci, V. et al. (2024). PANGAEA: a global and inclusive benchmark for geospatial foundation models. arXiv 2412.04204. https://doi.org/10.48550/arXiv.2412.04204 (preprint, não lido na íntegra)
- Simumba, N. et al. (2025). GEO-Bench-2. arXiv 2511.15658. https://doi.org/10.48550/arXiv.2511.15658 (preprint; também no TMLR, 2026)
- Siméoni, O. et al. (2025). DINOv3. arXiv 2508.10104. https://doi.org/10.48550/arXiv.2508.10104 (preprint; versão no TMLR 04/2026, não lido na íntegra)
- Zou, X. et al. (2025). Adapting vision foundation models for robust cloud segmentation in remote sensing images. IEEE TGRS. https://doi.org/10.1109/TGRS.2025.3597410
- MSCloudCAM (2025). arXiv 2510.10802. https://doi.org/10.48550/arXiv.2510.10802 (preprint)
- López-Puigdollers, D.; Mateo-García, G.; Gómez-Chova, L. (2021). Remote Sensing 13(5), 992. https://doi.org/10.3390/rs13050992
- Maier-Hein, L. et al. (2024). Metrics reloaded. Nature Methods. https://doi.org/10.1038/s41592-023-02151-z (lidas, no preprint, as recomendações sobre acurácia balanceada)
- Reinke, A. et al. (2024). Understanding metric-related pitfalls in image analysis validation. Nature Methods. https://doi.org/10.1038/s41592-023-02150-0 (lido, no preprint, o texto principal até a discussão; o suplemento, em trechos)
- Bouthillier, X. et al. (2021). Accounting for variance in machine learning benchmarks. arXiv 2103.03098. https://doi.org/10.48550/arXiv.2103.03098 (corpo lido; apêndices, não)
- Salehi, S. S. M. et al. (2017). Tversky loss function for image segmentation using 3D fully convolutional deep networks. MLMI 2017. https://doi.org/10.1007/978-3-319-67389-9_44 (preprint lido na íntegra)
- CLIPSeg com poucos dados no CloudSEN12+ (2026). arXiv 2604.08956. https://doi.org/10.48550/arXiv.2604.08956 (preprint)
- Domnich, M. et al. (2021). KappaMask. Remote Sensing 13(20), 4100. https://doi.org/10.3390/rs13204100 (consultado para perda, métricas e sombra)
- Abraham, N.; Khan, N. M. (2019). ISBI 2019. https://doi.org/10.1109/ISBI.2019.8759329 (preprint lido na íntegra)
- Skakun, S. et al. (2022). CMIX. Remote Sensing of Environment. https://doi.org/10.1016/j.rse.2022.112990 (consultado para métricas e sombra)
- Wright, N. et al. (2025). OmniCloudMask. Remote Sensing of Environment, 114694. https://doi.org/10.1016/j.rse.2025.114694
- Aybar, C. et al. (2022). CloudSEN12. Scientific Data. https://doi.org/10.1038/s41597-022-01878-2; Aybar, C. et al. (2024). CloudSEN12+. Data in Brief. https://doi.org/10.1016/j.dib.2024.110852
- KappaSet (2022). Zenodo. https://zenodo.org/records/7100327; PixBox S2 (2021). Zenodo. https://zenodo.org/record/5036991; PixBox L8 (2021). Zenodo. https://zenodo.org/record/5040271
