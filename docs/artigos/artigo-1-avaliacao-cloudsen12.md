# Artigo 1: o preço de uma sombra perdida

Revisão de 28/12/2026, com as figuras finais, o custo das redes (E21), as leituras que faltavam e as regras do JSTARS. Uma contribuição central, e o resto a sustenta
`[SUGESTÃO DE IA: foco a avaliar pelo autor e pelo orientador]`. Comparação com a literatura:
[o que já foi publicado](../literatura/novidade-artigo-1.md).

**Veredito:** pronto com pendências. Os experimentos que o argumento exige estão feitos, inclusive o dobro de épocas e a
conta dos patches sem sombra, e os cinco trabalhos mais próximos foram lidos. Falta a conversa com o orientador.

**Contribuição, em uma frase:** em sombra de nuvem, a métrica-padrão do CloudSEN12 (BOA mediano) erra nos dois sentidos: paga por prever
sombra demais, porque a sombra é rara, e não mostra ganho de precisão quando os modelos têm a mesma revocação.

**Os três resultados que a sustentam:**
1. **Ela paga pelo excesso.** Somar uma constante ao escore de sombra, sem treinar, rende 3,7 a 4,2 pontos de BOA mediano nas nossas redes
   e 3,5 a 4,5 no OmniCloudMask 1.0 a 4.0, e tira 17 a 23 pontos de precisão (E13, E16). Nenhum
   intervalo de 95% do ganho desce de 2,9. Contando os patches sem sombra de três outras formas, o ganho no CloudSEN12+ continua, de 1,7 a 7,6
   (E20). No KappaSet ele é menor, 0,9 a 1,7, e **só existe com os blocos sem sombra de fora**; em duas das outras formas vira perda (E14, E18, E20).
2. **Por quê.** A raridade da classe explica a direção. Em nuvem, que não é rara, a mesma constante não rende nada: −0,06 a +0,07, com
   intervalos dentro de ±0,25. O melhor viés cai da classe rara para a comum, como previsto antes de rodar (E15, E16, E18).
   A ligação entre raridade e limiar já era conhecida com Dice (Bice 2021); aqui o novo é o controle e o preço em precisão.
3. **Ela não mostra ganho de precisão.** Na mesma revocação, o OmniCloudMask 3.0 tem 3,0 pontos a mais de precisão que o 2.0 (mesmas redes,
   mais dados), e o BOA mediano deles difere em menos de 1 ponto. Exemplo secundário: com 30 épocas, a Focal Tversky no OCM tem 2,5 a
   menos de precisão e BOA mediano maior, nos dois conjuntos. Com 60, a perda de precisão encolhe e o BOA maior fica (E13, E16, E18, E19).

**O que muda para o leitor:** quem propõe um modelo passa a relatar a precisão na mesma revocação, junto do BOA, e a dizer como conta os patches
sem sombra; quem escolhe um modelo ajusta uma constante antes de trocar de rede.

**Reforço que veio de E20** (decidido em 28/12/2026): deixar de fora os patches sem sombra é a regra do código do CloudSEN12, e a nossa. O texto do artigo
dele não diz isso para sombra. Quem reimplementar a métrica só pelo texto pode chegar a notas de 84 a 93 para o mesmo modelo. Entra numa frase do
resultado 1, com a tabela no material complementar, e não como crítica ao benchmark.

**Tipo, leitor e veículo:** comparação de modelos com foco em avaliação; leitores de sensoriamento remoto. **Veículo: IEEE JSTARS**
(justificativa na seção 6).

**Extensão:** cerca de 7.000 palavras, formato de duas colunas do IEEE, resumo de 150 a 250 palavras.

**Suposições:**
- artigo em inglês;
- resultado principal nas 13 bandas em L1C, que treinaram com o recorte corrigido;
- R-G-NIR como material complementar, com a limitação L1 declarada.

Título provisório: "The price of a missed shadow: what balanced accuracy rewards, and hides, in cloud-shadow segmentation"

Títulos alternativos:
- "What does a better cloud-shadow score mean? Operating points and balanced accuracy on CloudSEN12+"
- "Operating points behind shadow scores: a controlled evaluation on CloudSEN12+ and KappaSet"

O título anterior ("Operating points, not architectures") prometia demais: testamos duas famílias de rede, não arquiteturas em geral.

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
| Protocolo auditado | Divisão por ROI sem vazamento; LR e checkpoint escolhidos na validação; defeito do recorte corrigido | E02, E03, E05 |

### Falta, em ordem

| # | O quê | Que crítica responde | Custo |
|---|---|---|---|
| 1 | **Uma segunda perda, a Dice** `[SUGESTÃO DE IA]`, a que o CloudS2Mask usa | "Só testaram uma perda" | 15 treinos e a busca de LR; opcional |
| 2 | **PixBox S2** | "Como isso se compara ao OCM publicado?" | Só inferência; opcional, ainda menos necessário depois do E16 |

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
- **Tolerância de borda:** recalcular as métricas sem uma faixa de 1 a 2 pixels em volta das bordas do rótulo. Mostra que fração dos erros de sombra, e da troca da Focal Tversky, está em bordas ambíguas.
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
  - a acurácia balanceada esconde falsos positivos em classe rara: [Reinke 2024](https://doi.org/10.1038/s41592-023-02150-0), na
    Figura 5a. O trabalho irmão, [Metrics reloaded](https://doi.org/10.1038/s41592-023-02151-z), aponta que ela não olha a precisão, ao contrário
    do MCC, e recomenda relatar também a matriz de confusão inteira;
  - ajustar limiar no CloudSEN12: [Cal e Tiscornia 2026](https://doi.org/10.1080/01431161.2026.2747320), em produtos prontos, pelo IoU mediano, para
    nuvem e para nuvem com sombra juntas; [Cal 2026](https://doi.org/10.1016/j.rsase.2026.101990), para sombra sozinha, também pelo IoU, e
    com um ranking de métodos por BOA mediano; [Fugihara 2026](https://openreview.net/forum?id=0X7yZncUk6). Nenhum trata do que o BOA paga, no que foi lido;
  - várias seeds no CloudSEN12+: [GEO-Bench-2](https://doi.org/10.48550/arXiv.2511.15658). O nosso protocolo segue o dele.
- **O que não encontrei** (OpenAlex, SciSpace, Lacuna e web, 25/12/2026; não prova ineditismo): quanto o BOA do CloudSEN12 paga por
  prever sombra demais, por que, e o efeito disso no ranking de redes e perdas em sombra.
- **O BOA já era usado em nuvem:** o CMIX ([Skakun 2022](https://doi.org/10.1016/j.rse.2022.112990)) o usa porque os conjuntos tinham nuvem e céu limpo
  desbalanceados. Mas o CMIX só avalia nuvem e deixa a sombra de fora. O CloudSEN12 usa a mesma métrica também em sombra, que é bem mais rara.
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
Função: o leitor entende que um BOA maior em sombra pode não ser um modelo melhor.

- P1: sombra é rara (9,6% dos pixels do teste, contra 37,6% de nuvem `[AUTOR: E21]`), todos os algoritmos avaliados no CloudSEN12 deixam muita sombra de fora
  `[FONTE: Aybar 2022]`, e é onde os nossos modelos mais diferem `[AUTOR: E07]`. O CMIX não serve de fonte aqui, porque não avalia sombra.
- P2: o avanço em sombra é medido em BOA mediano, adotado por equilibrar os dois erros `[FONTE: Aybar 2022; Wright 2024]`. O BOA já era
  usado em nuvem, que não é rara `[FONTE: Skakun 2022]` `[AUTOR: E21]`.
- P3: mas acurácia balanceada e classe rara não equilibram: a teoria diz que o ótimo é prever a classe rara a mais `[FONTE: Menon 2021; Reinke 2024]`, e em segmentação médica o
  limiar ótimo já foi ligado à raridade `[FONTE: Bice 2021]`. No CloudSEN12 já se ajustou limiar, pelo IoU
  `[FONTE: Cal 2026; Cal e Tiscornia 2026]`, mas não encontramos quem medisse quanto a métrica do benchmark paga por isso.
- P4: portanto, perguntamos o que o BOA de sombra chama de melhora e o que ele deixa de ver. Contribuição, os três
  resultados e o recurso aberto (contagens por patch e por viés).

### 2. Dados e protocolo (cerca de 1.200 palavras)
Função: mostrar que a comparação é justa e reprodutível.

- P1: CloudSEN12+ p509 de alta qualidade (8.490 / 535 / 975 patches; 195 ROIs no teste). Divisão por ROI auditada, sem vazamento. Recorte de 509 corrigido `[AUTOR: E02, E05]`.
- P2: redes:
  - regnety_004 e convnextv2_nano em U-Net, e o ensemble dos dois (OCM);
  - Swin-T + UPerNet;
  - 13 bandas L1C, primeira camada adaptada pelo timm `[AUTOR: E07, D18]`.
- P3: protocolo único (ADR-0023 rev. 2):
  - fine_tune 15 + 15 épocas, lote efetivo 128, aumentos do OCM;
  - LR buscado por rede e por perda, na validação; checkpoint pela menor perda de validação;
  - 5 seeds `[AUTOR: E03, E04, E11]`.
- P4: as duas perdas: entropia cruzada e Focal Tversky, as duas com os pixels sem dado fora da soma `[AUTOR: D21]`. Escrever por extenso: peso 0,7 no falso negativo, 0,3 no falso
  positivo e expoente 0,75, a configuração de Abraham 2019, que troca os nomes de α e β em relação a Salehi 2017 `[FONTE: Abraham 2019; Salehi 2017]`.
- P5: modelos de terceiros: OmniCloudMask 1.0 a 4.0, pesos publicados, com a mesma varredura. Uma tabela diz o que mudou em cada versão: a 1.0 usa regnety_004 e convnextv2_nano, como o nosso OCM; da 2.0 em diante a segunda rede é edgenext_small; a 3.0 e a 4.0 somam dados. Elas são comparadas entre si e nunca com os nossos modelos. Só a 1.0 tem as mesmas redes que nós, e mesmo ela usa outras bandas e outra receita `[AUTOR: E06, E16, D20]`.

### 3. Avaliação (cerca de 900 palavras)
Função: definir cada métrica e teste antes dos resultados.

- P1: BOA por patch e a mediana (convenção do CloudSEN12), dizendo que patches sem sombra ficam fora do BOA de sombra, como no código do CloudSEN12 `[FONTE: github.com/cloudsen12/figures]`, e que outras três formas de contá-los estão no material complementar `[AUTOR: E20]`, e o preço que ele embute: um pixel perdido vale (1 − π)/π falsos, com π a fração de sombra do patch `[AUTOR: E15]`; revocação, precisão, F1 e IoU agregados; % de falhas completas; cauda `[AUTOR]`.
- P2: incerteza: intervalo de 95% por bootstrap pareado, que reamostra ROIs e seeds; nas versões publicadas, só ROIs. Teste por troca dos
  modelos dentro de cada ROI (Wilcoxon no BOA por ROI), com Holm em cada tabela `[AUTOR: E07, E12, E18]`.
- P3: a regra do que se afirma: há diferença quando o intervalo não inclui 0 e o p corrigido fica abaixo de 0,05. "Sem efeito" só quando o
  intervalo cabe em ±1 ponto, limite registrado antes de rodar para nuvem e só para ela. Inversão por seed e menor diferença
  detectável `[AUTOR: E12, E18]`.
- P4: varredura do viés de sombra, escolhido na validação e aplicado no teste; comparação à mesma revocação `[AUTOR: E13]`.

### 4. Resultados (cerca de 2.300 palavras)
Função: mostrar o que a métrica paga, por que paga e o que ela deixa de ver.

- P1: o preço: no patch mediano, 1 pixel de sombra perdido pesa como 7,2 falsos `[AUTOR: E15]`.
- P2: portanto, um viés constante deve render BOA, e rende: OCM de 89,8 para 93,5, com precisão de 82% para 65% e F1 de 79,6 para
  75,7 `[AUTOR: E13]`.
- P3: e isso não é particularidade das nossas redes: nas quatro versões do OmniCloudMask o viés rende 3,5 a 4,5 e tira 17 a 23 de
  precisão, e nenhum intervalo do ganho desce de 2,9 `[AUTOR: E16, E18]`. Na forma oficial, os 304 patches sem
  sombra não entram, então a sombra falsa neles não custa nada. O ganho resiste às outras formas de contá-los (1,7 a 7,6), e a forma, sozinha, muda a nota de
  um modelo em 9 a 10 pontos `[AUTOR: E15, E20]`. Figura 1: [`fig1.pdf`](figuras/fig1.pdf), BOA, precisão e F1 contra o viés, nossas redes e as publicadas, com nuvem ao lado.
- P4: a causa é a raridade, porque em nuvem o mesmo viés não rende nada (intervalos dentro de ±0,25; sombra menos nuvem, no
  OCM, +3,72 [3,14; 4,35]) e o melhor viés cai da classe rara para a comum. O sentido concorda com o que Bice 2021 viu
  com Dice. Mas em sombra ele varia menos do que a conta prevê
  `[AUTOR: E16, E18]`. Figura 2: [`fig2.pdf`](figuras/fig2.pdf).
- P5: portanto, comparar modelos como treinados mistura separação e ponto de operação. O OCM vence o Swin com entropia cruzada (+0,78 por
  ROI) e, na mesma revocação, a vantagem some (0,00 [−0,49; 0,48]) `[AUTOR: E07, E13]`.
- P6: mas igualar a revocação não basta se a leitura continua em BOA. O OmniCloudMask 3.0 supera o 2.0, que tem as mesmas redes e
  menos dados, em 3,0 pontos de precisão, e o BOA mediano não mostra diferença (+0,17 [−0,37; 0,53]) `[AUTOR: E16]`.
- P7: e a Focal Tversky mostra o inverso: no OCM, 2,5 pontos a menos de precisão e +0,62 [0,18; 1,00] de BOA mediano, com 30
  épocas. Com 60 (uma seed), a precisão fica em −0,93 [−1,88; 0,08] e o BOA mediano em +1,03 [0,63; 1,37]: o BOA mostra um ganho que a
  precisão não acompanha `[AUTOR: E13, E16, E19]`. Figura 3, a central:
  [`fig3.pdf`](figuras/fig3.pdf). Legendas das três em [`legendas.md`](figuras/legendas.md).
- P8: no KappaSet o padrão se repete com os blocos sem sombra de fora, também sem as áreas repetidas: BOA +1,4 e F1 −9,0 no OCM, e ganho de 0,9 a 1,7 nas quatro redes; Focal Tversky com −2,2 de precisão e
  +0,8 de BOA mediano na mesma revocação `[AUTOR: E14, E16, E18]`.
  Contando esses blocos (45% do total), o ganho some ou vira perda, e o texto precisa dizer isso `[AUTOR: E20]`.
- P9: mas o viés de maior F1 não se transfere entre os conjuntos. Portanto, o ponto de operação precisa ser ajustado e declarado no conjunto de
  uso `[AUTOR: E14]`.
- Material complementar: custo das redes (E21), dobro de épocas (E19), inversão por seed (32%), τ entre métricas (−0,21 e −0,36), cauda e R-G-NIR `[AUTOR: E06, E09, E12, E14]`.

### 5. Discussão (cerca de 1.000 palavras)
- P1: três recomendações, uma por resultado `[SUGESTÃO DE IA]`:
  - relatar precisão e revocação de sombra junto do BOA, contando os patches sem sombra;
  - comparar modelos pela precisão na mesma revocação, com várias seeds (Choi 2026 já iguala a revocação para
    comparar perdas em raio X, em F1 e falsos positivos);
  - declarar a perda, o ponto de operação e como os patches sem a classe entram na mediana (E20).
- P2: quando o BOA é a métrica certa: se perder sombra custa muito mais que descartar pixel limpo. O preço de 7 para 1 precisa ser uma
  escolha, não um acidente da raridade `[SUGESTÃO DE IA]`.
- P3: para quem usa, treinar com entropia cruzada e ajustar a constante ao custo de cada erro `[SUGESTÃO DE IA]`.
- P4: limites:
  - um conjunto de treino e duas famílias de rede;
  - no KappaSet, o ganho depende de deixar de fora os blocos sem sombra, como faz o CloudSEN12 (E20);
  - uma perda alternativa;
  - a conta do preço supõe probabilidades calibradas e uma decisão entre duas classes;
  - a raridade explica a direção do viés de sombra, não o tamanho;
  - as versões do OmniCloudMask mudam mais de uma coisa por vez, e a receita da 4.0 só se conhece por um
    caderno público com os mesmos dados, que não diz a que versão corresponde; então o artigo não diz por que uma versão é mais precisa;
  - parte dos dados do OmniCloudMask não tem índice público, então a sobreposição com o teste só foi conferida no scribble, no 2k e no
    KappaSet (E17);
  - a revocação igualada é a agregada, e o BOA mediano lê a de cada patch;
  - o ruído no rótulo também afasta as perdas (Nordström 2025), a sombra tem borda ambígua, e isso não foi medido;
  - 5 seeds subestimam a variação entre treinos, porque a divisão dos dados e a busca de LR são fixas (Bouthillier 2021), e cada versão publicada é um modelo só;
  - a conclusão sobre a perda depende do orçamento: a Focal Tversky estava subtreinada com 30 épocas (E19).

### 6. Conclusão (cerca de 300 palavras)
- P1: a contribuição em uma frase, os três números que a sustentam e as três recomendações.

---

## 4. Objeções mais fortes

**"Isso já se sabe: limiar troca precisão por revocação, e acurácia balanceada engana com classe rara."**

Resposta: sim, e o artigo cita quem mostrou (Menon 2021, Bice 2021, Reinke 2024, Nordström 2025, Choi 2026). O que não encontramos medido é o tamanho disso no benchmark que a área usa: 3,7 a 4,2 pontos de BOA
mediano, mais que qualquer diferença de rede ou de perda que testamos. Entra na introdução (P3) e na discussão (P1). Se um parecerista
achar que isso é só aplicar um resultado conhecido, a defesa é o resultado 3: a métrica também esconde 3 pontos de precisão entre duas versões
publicadas, com as mesmas redes.

**"Só vale para os seus modelos."** Resposta: o OmniCloudMask 1.0 a 4.0 cobre modelos de terceiros (E16). O KappaSet cobre outro conjunto, mas só com os
blocos sem sombra de fora (E14, E20).

**"O efeito vem da sua forma de contar patches sem sombra."** A forma é a do código do CloudSEN12, não nossa. E no CloudSEN12+ o efeito não depende dela: o ganho aparece nas quatro formas, com intervalos acima de 1,2 ponto. No
KappaSet, depende, e o artigo diz. O tamanho do ganho depende da forma nos dois (E20).

**"Então o BOA está errado?"** Não. Ele responde a uma pergunta em que perder sombra custa ~7 vezes mais. O problema é não dizer isso.

**"Estão subtreinados."** Em parte, e o artigo mostra. Com 60 épocas, o ganho com a constante no OCM vai de +3,74 para +3,50, e
OCM e Swin seguem sem diferença em BOA por ROI e em precisão na mesma revocação. O que muda é a comparação entre perdas, que o artigo limita a 30 épocas (E19).

**"As versões novas são melhores porque têm mais dados, talvez até vizinhos do teste."** Mais dados, sim: é o que muda da 2.0 para a 3.0, e é
nesse passo que a precisão sobe. Vizinhos do teste explicam pouco: 5 dos 975 patches dividem lugar com o scribble ou o 2k, e o ganho continua em
+2,69 [1,43; 3,96] mesmo sem os 158 que dividem lugar, imagem ou quadrado da grade (E17). O argumento também não depende da causa: o BOA não mostra uma diferença de precisão desse tamanho, venha de onde vier.

**"O OCM de vocês não é o OmniCloudMask atual."** Certo. O nosso tem as redes da 1.0; a 2.0 já trocou uma delas. O artigo chama o nosso de
"OCM (redes da 1.0), treinado aqui" e não o compara com as versões publicadas.

---

## 5. Verificações de IA

- **Contribuição principal:** comparação de modelos com foco em avaliação. Com isso, agora sabemos quanto o BOA mediano paga por prever sombra demais, que a raridade da classe explica a direção disso, e que ele não mostra diferenças de precisão na mesma revocação.
- **O que continua válido com novos modelos:** o protocolo de relato, a análise de ponto de operação e as contagens por patch abertas, que servem para reavaliar qualquer modelo novo.
- **Riscos de evidência:**
  - separação de dados: OK (por ROI, auditada);
  - uso do teste: OK (viés escolhido só na validação); a revocação comum de 80% foi fixada depois de ver os modelos, e isso precisa ser dito;
  - comparação justa: OK (mesmo protocolo, LR buscado por rede e por perda);
  - métrica: OK (BOA, F1, IoU, cauda, concordância em E12);
  - variação: OK (5 seeds, nos intervalos de E12, E13, E14 e E18; Holm e equivalência em E18); 5 seeds ainda subestimam a variação;
  - causa do ganho: OK para a constante; a comparação entre perdas depende do orçamento (E19);
  - generalização: parcial. Em sombra L1C, o ganho no conjunto externo depende da forma de contar os blocos sem sombra (E14, E20); os valores absolutos não são comparáveis entre os conjuntos;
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
| Contribuição | Pendente | Busca feita em 25/12/2026 e repetida em parte em 28/12/2026, sem trabalho igual; os cinco trabalhos próximos lidos, e nenhum trata do que o BOA paga; ouvir o orientador |
| Evidência | OK | Experimentos obrigatórios feitos, com intervalos, testes e o dobro de épocas e a conta dos patches sem sombra (E16, E18, E19, E20) |
| Viabilidade | OK | Nada obrigatório exige treino novo |
| Ética e direitos | OK para publicar | CloudSEN12+ CC BY; KappaSet CC BY 4.0. Pesos do OmniCloudMask conferidos em 28/12/2026: 2.0 a 4.0 MIT, 1.0 CC BY-NC 4.0. O artigo só publica contagens e números, então nenhum impede. **Se os nossos pesos forem abertos, tratar como não comerciais:** o convnextv2_nano pré-treinado que usamos é CC BY-NC 4.0, o mesmo motivo que os autores dão para a 1.0. PixBox: conferir só se entrar |
| Formato | Pendente | Regras lidas em 28/12/2026, na lista abaixo da tabela. Limite de páginas e cobrança por página não constam: perguntar à revista `[A VERIFICAR]` |
| Uso de IA | Pendente | O IEEE exige declarar, nos agradecimentos, o conteúdo gerado por IA, inclusive código, com o sistema e as seções |

Regras de formato do JSTARS, lidas em 28/12/2026:
- modelo do IEEE em duas colunas, espaço simples, de preferência em LaTeX; 3 a 4 palavras-chave;
- resumo de 150 a 250 palavras, em um parágrafo, **sem siglas**, notas, referências ou equações. Portanto, escrever "balanced overall accuracy" por extenso;
- figuras em EPS, PS, TIFF ou PDF, com 600 dpi ou mais (400 em cor) e nome em minúsculas. PNG não está na lista. As nossas são PDF vetorial;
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
- este roteiro.

---

## 7. Antes de escrever (ordem)

1. Mostrar a frase da contribuição ao orientador e confirmar o veículo e o acordo CAPES–IEEE.
2. Escrever.

---

## 8. Artigo 2 (dissertação): bandas e foundation models

- **Experimento `rgb`:** OCM, Swin e DINOv3 ViT-L/16 de satélite em B04, B03 e B02 (pronto para treinar, D22). O DINOv3 foi publicado no TMLR em 04/2026 `[A VERIFICAR: referência final]`. Um trabalho do CVPRW 2026 relata que a versão de satélite não alcança a versão web no GEO-Bench `[A VERIFICAR: ler o original]`, por isso vale testar a versão web também `[SUGESTÃO DE IA]`.
  **Alerta (23/12/2026):** no CloudSEN12 do GEO-Bench-2, o DINOv3 ViT-L SAT fica em ~0,61 de Jaccard e o DINOv3 ConvNeXt-L web em ~0,70 (lidos no gráfico). O ConvNeXt-L web entrou no experimento (decisão do autor, 23/12/2026).
- **Fase 3:** DOFA congelado, 286 combinações de três bandas, classificador linear e kNN, reflectância × embedding, LOBO.
- **Fase 4:** retreinar as combinações vencedoras com o protocolo da Fase 2. A perda sai do artigo 1: entropia cruzada como principal, com F1 reportado.

---

## Fontes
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
