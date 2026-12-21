# Resultados da fase 2: OCM × Swin-T + UPerNet, e a U-Net + RegNetZ-D8

Este documento reúne os resultados de teste da fase 2. Cada número vem de um CSV gravado pela avaliação na pasta
compartilhada `cloudband_treino/results/` do Google Drive; o nome do arquivo está indicado em cada tabela. Os CSVs
não ficam no repositório. O código que os produz está aqui.

O documento tem três partes:

1. R-G-NIR: L1C e L2A, lido em 19/11/2026.
2. 13 bandas: L1C, lido em 28/11/2026.
3. U-Net + RegNetZ-D8: 13 bandas, L1C, lido em 01/12/2026.

O que limita cada leitura está em `../LIMITATIONS.md`. As decisões de protocolo estão em
`../protocols/DIVERGENCES.md`.

---

## Como os números foram obtidos

**Dados.** É o split de teste do CloudSEN12+, com rótulos de alta qualidade: 975 patches de 509 × 509 pixels, que
são 195 locais (ROIs) com 5 datas cada. Os patches foram lidos com o recorte corrigido (DIVERGENCES D17). O nível
principal é o L1C, e o L2A entra como leitura secundária só no experimento R-G-NIR.

**Métrica.** A métrica é a acurácia balanceada (BOA) de cada experimento binário do CloudSEN12:

- clear: céu limpo contra o resto;
- cloud: nuvem espessa e fina contra o resto;
- shadow: sombra de nuvem contra o resto.

Cada inferência grava a matriz de confusão de cada patch e experimento (`phase2-v2-crop2-counts-*.csv`); todas as
estatísticas saem dessas contagens (`src/cloudband/eval/phase2.py`).

- **BOA mediano por patch.** É a convenção do CloudSEN12 (Aybar et al., 2022, Tabela 6). Calcula-se o BOA de cada
  patch e toma-se a mediana sobre os patches em que ele é definido, isto é, os que têm a classe e o complemento. O
  n é o mesmo para todos os modelos: clear 709, cloud 772, shadow 671. Para cada seed tira-se uma mediana, e a
  tabela mostra a média e o desvio padrão dessas medianas entre as seeds.
- **Comparação pareada por ROI.** Primeiro, cada modelo é reduzido à média das suas 5 seeds. Depois, o BOA de cada
  ROI é calculado somando as contagens dos seus 5 patches. A tabela traz:
  - a diferença média A − B, em pontos de BOA;
  - o intervalo de 95% por bootstrap das ROIs (10.000 reamostragens);
  - a fração das ROIs em que A é melhor;
  - o p do teste de postos sinalizados de Wilcoxon, ajustado por Holm sobre os três experimentos da comparação.

  A unidade é a ROI porque as 5 datas de um mesmo local não são independentes.
- **OmniCloudMask 1.0 a 4.0 (biblioteca).** São os pesos que os autores distribuem pela biblioteca `omnicloudmask`,
  rodados por este projeto, com o pacote 1.7.0, no nosso split de teste e com as nossas métricas (DIVERGENCES D9, D13,
  D14). **Nenhum número deste documento vem do artigo do OmniCloudMask.** O artigo descreve só o treino da versão 1.0;
  as versões 2.0 a 4.0 existem apenas na biblioteca e no seu changelog (`protocols/configuracoes_de_treino.md`, seção
  4). Servem de referência e não de comparação controlada: a 1.0 treinou com os mesmos dados dos nossos modelos
  R-G-NIR, mas com outra receita; a 3.0 e a 4.0 treinaram com mais conjuntos de dados (D20).

**Código e notebooks.**

| Parte | Lógica | Notebook |
|---|---|---|
| R-G-NIR | `src/cloudband/pipelines/phase2_eval.py` | `notebooks/00_baselines/score_ocm_cloudsen12.ipynb` |
| 13 bandas e RegNetZ | `src/cloudband/pipelines/l1c13_eval.py` | `notebooks/05_l1c13_training/evaluate_l1c13_molab.py` |

Os modelos treinados por nós usaram 5 seeds cada:

- OCM: ensemble de regnety_004 e convnextv2_nano;
- Swin-T + UPerNet;
- RegNetZ-D8.

O OCM e o Swin seguem o protocolo da ADR-0023 rev. 2, e a RegNetZ segue a receita da DIVERGENCES D19.

---

## 1. R-G-NIR (treino em L1C + L2A)

### BOA mediano por patch (%), teste L1C, média ± DP das 5 seeds

Fonte: `phase2-v2-report-test-median-per-patch-per-seed.csv`.

| Modelo | clear | cloud | shadow |
|---|---|---|---|
| OmniCloudMask 1.0 (biblioteca) | 91,57 | 92,78 | 89,31 |
| OmniCloudMask 2.0 (biblioteca) | 90,69 | 92,26 | 89,58 |
| OmniCloudMask 3.0 (biblioteca) | 91,84 | 92,67 | 90,47 |
| OmniCloudMask 4.0 (biblioteca) | 92,27 | 93,16 | 90,33 |
| OCM (ensemble) | 91,58 ± 0,16 | 92,68 ± 0,07 | 90,40 ± 0,53 |
| regnety sozinha | 91,52 ± 0,10 | 92,85 ± 0,12 | 90,22 ± 0,25 |
| convnext sozinha | 90,53 ± 0,22 | 91,66 ± 0,23 | 89,41 ± 1,02 |
| Swin-T + UPerNet | 91,46 ± 0,30 | 92,50 ± 0,10 | 88,61 ± 0,58 |

### OCM × Swin por ROI, teste L1C (pontos de BOA, IC 95%, % das ROIs em que o primeiro vence, p de Holm)

Fonte: `phase2-v2-report-test-{ocm,regnety-alone,convnext-alone}-vs-swin-per-roi.csv`.

| Comparação | clear | cloud | shadow |
|---|---|---|---|
| OCM − Swin | +0,34 [0,16; 0,53], 73%, p < 0,0001 | +0,30 [0,13; 0,48], 65%, p < 0,0001 | +1,73 [1,27; 2,20], 87%, p < 0,0001 |
| regnety sozinha − Swin | +0,06 [−0,30; 0,42], 64%, p 0,019 | +0,20 [−0,12; 0,52], 60%, p 0,010 | +1,64 [1,18; 2,10], 82%, p < 0,0001 |
| convnext sozinha − Swin | −0,31 [−0,47; −0,14], 31%, p < 0,0001 | −0,39 [−0,56; −0,22], 30%, p < 0,0001 | +0,81 [0,30; 1,31], 73%, p < 0,0001 |

No regnety em clear e cloud, o intervalo da média inclui zero, mas o Wilcoxon dá p < 0,05. O Wilcoxon testa os postos
das diferenças, não a média: a maioria das ROIs favorece o regnety por pouco, e algumas favorecem o Swin por muito.
A leitura correta é empate prático.

### Modelos treinados × OmniCloudMask da biblioteca, por ROI, teste L1C

Fonte: `phase2-v2-report-test-{ocm,swin}-vs-ocm-published-{1-0,4-0}-per-roi.csv`.

| Comparação | clear | cloud | shadow |
|---|---|---|---|
| OCM − OmniCloudMask 1.0 | +0,02 [−0,26; 0,28], p 0,18 | −0,23 [−0,48; −0,01], p 0,064 | +1,34 [0,92; 1,80], p < 0,0001 |
| OCM − OmniCloudMask 4.0 | −0,52 [−0,74; −0,32], p < 0,0001 | −0,57 [−0,78; −0,37], p < 0,0001 | +0,56 [−0,01; 1,24], p 0,009 |
| Swin − OmniCloudMask 4.0 | −0,87 [−1,10; −0,64], p < 0,0001 | −0,87 [−1,10; −0,66], p < 0,0001 | −1,17 [−1,89; −0,38], p < 0,0001 |

### Teste L2A

Fontes: `phase2-v2-report-test_l2a-median-per-patch-per-seed.csv` e
`phase2-v2-report-test_l2a-ocm-vs-swin-per-roi.csv`.

| Modelo | clear | cloud | shadow |
|---|---|---|---|
| OmniCloudMask 4.0 (biblioteca) | 92,18 | 92,98 | 89,55 |
| OCM (ensemble) | 91,58 ± 0,16 | 92,48 ± 0,10 | 90,06 ± 0,44 |
| Swin-T + UPerNet | 91,23 ± 0,31 | 92,30 ± 0,05 | 88,37 ± 0,64 |

| Comparação por ROI | clear | cloud | shadow |
|---|---|---|---|
| OCM − Swin | +0,37 [0,19; 0,56], 71%, p < 0,0001 | +0,33 [0,16; 0,51], 66%, p < 0,0001 | +1,64 [1,19; 2,08], 87%, p < 0,0001 |

### Leitura

- **OCM × Swin:** o OCM vence o Swin nos três experimentos, em L1C e em L2A. A vantagem é pequena em clear e cloud
  (cerca de 0,3 ponto) e grande em shadow (cerca de 1,7 ponto, em 87% das ROIs).
- **De onde vem a vantagem:**
  - Em shadow, vem das backbones: cada uma sozinha já vence o Swin.
  - Em clear e cloud, vem do ensemble: o regnety sozinho empata com o Swin, e o convnext sozinho perde.
- **Contra o OmniCloudMask 4.0 (biblioteca):** o OCM treinado aqui perde cerca de 0,5 ponto em clear e cloud. Em
  shadow o intervalo toca o zero. A 4.0 foi treinada com mais dados e outra receita, então serve de referência, não de
  comparação controlada. Contra a 1.0, que treinou com os mesmos dados, o OCM treinado empata em clear e cloud e
  vence em shadow.
- **Ressalvas:**
  - o treino usou o recorte antigo (LIMITATIONS L1);
  - a melhor época do OCM caiu no fim das 30, o que sugere que ele pode estar subtreinado.

---

## 2. 13 bandas (treino e teste em L1C)

As duas arquiteturas foram treinadas com as 13 bandas do L1C, com o recorte corrigido e o mesmo protocolo, em 5
seeds. A busca de LR foi refeita: regnety 0,001; convnext 0,0003; Swin 0,0003. Detalhes em DIVERGENCES D18 e
LIMITATIONS L2.

### BOA mediano por patch (%), teste L1C, média ± DP das 5 seeds

Fonte: `phase2-v2-report-test-l1c13-median-per-patch-per-seed.csv`.

| Modelo | clear | cloud | shadow |
|---|---|---|---|
| OCM (ensemble) | 91,48 ± 0,10 | 92,73 ± 0,12 | 89,83 ± 0,19 |
| regnety sozinha | 91,26 ± 0,19 | 92,81 ± 0,16 | 89,43 ± 0,19 |
| convnext sozinha | 90,57 ± 0,16 | 91,84 ± 0,17 | 89,04 ± 0,43 |
| Swin-T + UPerNet | 91,65 ± 0,34 | 92,62 ± 0,36 | 89,17 ± 0,68 |

### OCM × Swin com 13 bandas, por ROI

Fonte: `phase2-v2-report-test-l1c13-{ocm,regnety-alone,convnext-alone}-vs-swin-per-roi.csv`.

| Comparação | clear | cloud | shadow |
|---|---|---|---|
| OCM − Swin | +0,25 [0,08; 0,42], 62%, p 0,0008 | +0,32 [0,14; 0,52], 63%, p 0,0003 | +0,78 [0,42; 1,15], 73%, p < 0,0001 |
| regnety sozinha − Swin | +0,04 [−0,17; 0,27], 48%, p 0,89 | +0,20 [−0,01; 0,44], 55%, p 0,25 | +0,24 [−0,17; 0,66], 62%, p 0,09 |
| convnext sozinha − Swin | −0,25 [−0,41; −0,09], 32%, p < 0,0001 | −0,25 [−0,43; −0,07], 33%, p < 0,0001 | +0,33 [−0,07; 0,73], 63%, p 0,007 |

### 13 bandas − R-G-NIR, por arquitetura, por ROI (só informativo)

Fonte: `phase2-v2-report-test-l1c13-{ocm-13-bands-vs-ocm,swin-13-bands-vs-swin}-r-g-nir-per-roi.csv`.

| Comparação | clear | cloud | shadow |
|---|---|---|---|
| OCM | +0,19 [−0,05; 0,44], p 0,89 | +0,38 [0,12; 0,65], p 0,11 | −0,44 [−0,80; −0,09], p 0,001 |
| Swin | +0,29 [0,07; 0,51], p 0,0007 | +0,36 [0,12; 0,60], p 0,015 | +0,50 [0,10; 0,89], p 0,0001 |

Essa comparação não isola o efeito das bandas. Entre os dois experimentos mudam também:

- os dados de treino, que aqui são só L1C;
- o recorte;
- a primeira camada (LIMITATIONS L2).

### Leitura

- **OCM × Swin:** com 13 bandas, o OCM continua à frente do Swin nos três experimentos, com significância. Em clear
  e cloud, a vantagem é de cerca de 0,3 ponto, como com 3 bandas. Em shadow, cai de 1,7 para 0,8 ponto.
- **Backbones:**
  - O regnety sozinho empata com o Swin, e o convnext sozinho perde em clear e cloud.
  - Em shadow, nenhuma backbone sozinha vence o Swin com clareza. A vantagem do OCM vem do ensemble.
- **Mediana por patch × ROI em clear:** na mediana por patch, o Swin fica um pouco acima do OCM (91,65 contra
  91,48), ao contrário da comparação por ROI. As duas estatísticas pesam os patches de formas diferentes, e a
  diferença é pequena nas duas.
- **13 contra 3 bandas:** o Swin melhora nos três experimentos. O OCM melhora pouco em clear e cloud e piora em
  shadow.
- **Contra o OmniCloudMask 4.0 (biblioteca):** nenhum modelo de 13 bandas o alcança em clear e cloud.

---

## 3. U-Net + RegNetZ-D8 (13 bandas, L1C)

É a rede proposta no repositório Cloud-Segmentation, treinada de novo com a receita de lá, em 5 seeds (42 a 46).

- **Treino:**
  - perda Focal Tversky (α 0,3, β 0,7, γ 0,75);
  - Adam 1e-4 com ReduceLROnPlateau;
  - até 50 épocas, com parada antecipada;
  - melhor checkpoint escolhido pela perda de validação.
- **Entrada:**
  - lote 4;
  - canvas de 512 com o preenchimento;
  - imagem ÷ 10.000;
  - sem aumento de dados.

O código está em `src/cloudband/train/regnetz_recipe.py`. Como a receita é diferente da do OCM e do Swin, a
comparação é entre sistemas inteiros, não entre arquiteturas sob o mesmo protocolo (DIVERGENCES D19).

### BOA mediano por patch (%), teste L1C, média ± DP das 5 seeds

Fonte: `phase2-v2-report-test-l1c13-median-per-patch-per-seed.csv`.

| Modelo | clear | cloud | shadow |
|---|---|---|---|
| RegNetZ-D8 | 91,71 ± 0,40 | 92,94 ± 0,19 | **92,60 ± 0,21** |
| OCM 13 bandas (ensemble) | 91,48 ± 0,10 | 92,73 ± 0,12 | 89,83 ± 0,19 |
| Swin-T + UPerNet 13 bandas | 91,65 ± 0,34 | 92,62 ± 0,36 | 89,17 ± 0,68 |
| OmniCloudMask 4.0 (biblioteca) | 92,27 | 93,16 | 90,33 |

### RegNetZ × OCM e Swin, 13 bandas, por ROI

Fonte: `phase2-v2-report-test-l1c13-regnetz-vs-{ocm,swin}-13-bands-per-roi.csv`. Contagens:
`phase2-v2-crop2-counts-test-l1c13-regnetz-seed{42..46}.csv`.

| Comparação | clear | cloud | shadow |
|---|---|---|---|
| RegNetZ − OCM | −0,33 [−0,65; −0,04], 48%, p 0,31 | −0,49 [−0,79; −0,22], 42%, p 0,0005 | +1,63 [0,96; 2,25], 83%, p < 0,0001 |
| RegNetZ − Swin | −0,08 [−0,41; 0,24], 53%, p 0,77 | −0,17 [−0,51; 0,16], 52%, p 0,77 | +2,41 [1,79; 2,97], 85%, p < 0,0001 |

### Leitura

- **Shadow:** a RegNetZ é claramente a melhor em sombra. Fica +1,6 ponto acima do OCM e +2,4 acima do Swin por ROI,
  vencendo em mais de 80% das ROIs. Na mediana por patch, atinge 92,6%, acima do OmniCloudMask 4.0 da biblioteca (90,3%) e de
  todos os modelos R-G-NIR.
- **Clear e cloud:**
  - contra o Swin, empate;
  - contra o OCM, perde pouco por ROI: −0,3 em clear, que não é significativo depois do Holm, e −0,5 em cloud,
    que é;
  - na mediana por patch, fica levemente acima dos dois.
- **Variação entre seeds:** a seed 44 é a mais fraca em clear (91,0), e o DP em clear (0,40) é o maior entre os
  modelos de 13 bandas.
- **Ressalvas:**
  - A receita difere em perda, entrada, número de épocas e seleção do checkpoint, então o ganho em sombra não pode
    ser atribuído só à arquitetura.
  - Uma explicação plausível, não testada aqui, é a Focal Tversky: com β > α, ela penaliza mais os falsos negativos,
    o que favorece classes pequenas como a sombra.
  - Para isolar a arquitetura, seria preciso treinar a RegNetZ com o protocolo da ADR-0023, ou o OCM e o Swin com
    a Focal Tversky.

## 4. Experimento de perda: Focal Tversky × entropia cruzada (13 bandas, L1C)

Lido em 21/12/2026. As três redes do experimento de 13 bandas foram treinadas de novo com a Focal Tversky (α 0,3,
β 0,7, γ 0,75, preenchimento fora da perda), com o resto do protocolo igual, nova busca de LR e 5 seeds (DIVERGENCES
D21). LR escolhido: regnety 0,001 e convnext 0,0003, os mesmos da entropia cruzada; Swin 0,001 (era 0,0003). Em todas
as 15 runs a melhor época foi a 29ª ou a 30ª, de 30.

### BOA mediano por patch (%), teste L1C, média ± DP das 5 seeds

| Modelo | clear | cloud | shadow |
|---|---|---|---|
| regnety, entropia cruzada | 91,26 ± 0,19 | 92,81 ± 0,16 | 89,43 ± 0,19 |
| regnety, Focal Tversky | 90,37 ± 0,40 | 92,87 ± 0,09 | 91,72 ± 0,21 |
| convnext, entropia cruzada | 90,57 ± 0,16 | 91,84 ± 0,17 | 89,04 ± 0,43 |
| convnext, Focal Tversky | 89,34 ± 0,34 | 91,05 ± 0,51 | 90,99 ± 0,25 |
| OCM (ensemble), entropia cruzada | 91,48 ± 0,10 | 92,73 ± 0,12 | 89,83 ± 0,19 |
| OCM (ensemble), Focal Tversky | 90,56 ± 0,37 | 92,54 ± 0,14 | 91,54 ± 0,16 |
| Swin-T + UPerNet, entropia cruzada | 91,65 ± 0,34 | 92,62 ± 0,36 | 89,17 ± 0,68 |
| Swin-T + UPerNet, Focal Tversky | 91,09 ± 0,15 | 92,55 ± 0,17 | 91,87 ± 0,15 |

### Focal Tversky − entropia cruzada, por rede, por ROI (pontos de BOA, IC 95%, % das ROIs em que a Focal Tversky vence, p de Holm)

| Rede | clear | cloud | shadow |
|---|---|---|---|
| OCM | −0,50 [−0,70; −0,30], 37%, p < 0,0001 | −0,51 [−0,73; −0,32], 26%, p < 0,0001 | +0,93 [0,57; 1,27], 79%, p < 0,0001 |
| regnety | −0,50 [−0,74; −0,26], 33%, p < 0,0001 | −0,49 [−0,71; −0,27], 28%, p < 0,0001 | +2,01 [1,72; 2,29], 89%, p < 0,0001 |
| convnext | −0,55 [−0,80; −0,30], 36%, p < 0,0001 | −0,62 [−0,85; −0,39], 22%, p < 0,0001 | +1,45 [1,09; 1,82], 84%, p < 0,0001 |
| Swin | −0,14 [−0,37; 0,09], 43%, p 0,041 | −0,25 [−0,45; −0,03], 26%, p < 0,0001 | +2,83 [2,47; 3,21], 94%, p < 0,0001 |

### OCM − Swin, os dois com Focal Tversky, por ROI

| clear | cloud | shadow |
|---|---|---|
| −0,12 [−0,30; 0,07], 50%, p 0,30 | +0,06 [−0,11; 0,24], 61%, p 0,08 | −1,12 [−1,60; −0,68], 48%, p 0,004 (diferença mediana −0,10) |

### Revocação, precisão, F1 e IoU (pixels do teste somados, média das 5 seeds)

Calculados das contagens por patch (`phase2-v2-crop2-counts-test-l1c13{,-ft,-regnetz}-seed*.csv`), com a mesma regra de
`class_metrics`; tabela completa, com clear e cloud, em `docs/results/class-metrics-l1c13-ce-vs-ft.csv`. "% falha" é a fração dos
patches com a classe e o complemento em que o modelo não prevê nenhum pixel da classe (BOA 50%).

| Rede, perda | Revocação | Precisão | F1 | IoU | % falha |
|---|---|---|---|---|---|
| regnety, entropia cruzada | 75,75 | 81,06 | 78,31 | 64,36 | 1,10 |
| regnety, Focal Tversky | 80,44 | 75,38 | 77,82 | 63,70 | 0,77 |
| convnext, entropia cruzada | 76,66 | 80,85 | 78,69 | 64,86 | 1,13 |
| convnext, Focal Tversky | 80,03 | 74,69 | 77,27 | 62,96 | 1,46 |
| OCM, entropia cruzada | 76,99 | 82,35 | 79,58 | 66,08 | 1,28 |
| OCM, Focal Tversky | 79,06 | 77,20 | 78,12 | 64,09 | 1,40 |
| Swin, entropia cruzada | 75,69 | 82,90 | 79,13 | 65,47 | 0,80 |
| Swin, Focal Tversky | 82,19 | 76,05 | 79,00 | 65,29 | 0,30 |
| U-Net + RegNetZ-D8 (receita antiga) | 81,57 | 77,60 | 79,51 | 66,00 | 1,64 |

Tabela de sombra. Em clear e cloud a Focal Tversky também baixa o F1, de 0,3 a 1,0 ponto em todas as redes.

### Leitura

- **O ganho em sombra se repete com o protocolo único, nas quatro redes:** +0,9 (OCM) a +2,8 pontos (Swin) de BOA por
  ROI. Era o que a RegNetZ mostrava, agora sem as outras diferenças de receita.
- **É troca de precisão por revocação, como se espera com β > α:** a revocação de sombra sobe 2 a 6,5 pontos e a
  precisão cai 5 a 7. O F1 e o IoU de sombra ficam iguais (Swin) ou caem (as outras). O BOA mediano premia a troca;
  o F1 não.
- **Custo nas outras classes:** cerca de −0,5 ponto de BOA em clear e cloud no OCM e nas backbones; menor no Swin
  (−0,14 em clear, sem diferença clara no intervalo, e −0,25 em cloud).
- **O ranking entre arquiteturas depende da perda.** Com entropia cruzada, o OCM vence o Swin em sombra (+0,78 por ROI,
  seção 2). Com Focal Tversky, o Swin fica à frente na média (−1,12 para o OCM), mas a diferença mediana por ROI é só
  −0,10 e o OCM vence em 48% das ROIs: a vantagem do Swin vem de parte das ROIs, não de todas.
- **O ensemble perde a vantagem em sombra:** o OCM com Focal Tversky (91,54) fica abaixo do regnety sozinho (91,72).
- **A RegNetZ:** quase todo o seu ganho em sombra vem da perda. Com a mesma perda, o Swin chega a 91,87 de BOA mediano
  contra 92,60 da RegNetZ. Essa diferença restante não foi testada por ROI e mistura arquitetura e receita.
- **Cauda (`tail-shadow`):** o Swin com Focal Tversky tem a melhor cauda de sombra e a menor fração de falhas completas
  (0,30%). Em clear, o OCM com Focal Tversky tem a pior cauda entre os modelos treinados.
- **Galeria:** os modelos com Focal Tversky marcam mais sombra, inclusive em áreas escuras sob nuvem fina e em terreno
  sombreado por relevo, onde a anotação não tem sombra.
- **Ressalva:** a melhor época foi a 29ª ou 30ª em todas as runs, então mais épocas poderiam mudar os números das duas
  perdas por igual ou não; não foi testado.

---

## Referências

- Aybar, C. et al. (2022). CloudSEN12, a global dataset for semantic understanding of cloud and cloud shadow in
  Sentinel-2. *Scientific Data* 9, 782. https://doi.org/10.1038/s41597-022-01878-2. Convenção do BOA mediano por
  patch: Tabela 6.
- Aybar, C. et al. (2024). CloudSEN12+: The largest dataset of expert-labeled pixels for cloud and cloud shadow
  detection in Sentinel-2. *Data in Brief* 56, 110852. Split de teste usado aqui.
- Wright, N. et al. (2025). Training sensor-agnostic deep learning models for remote sensing: achieving
  state-of-the-art cloud and cloud shadow identification with OmniCloudMask. *Remote Sensing of Environment* 322,
  114694. Protocolo e divergências em `../protocols/ocm_protocol.md` e `../protocols/DIVERGENCES.md`.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*
  6(2), 65–70.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin* 1(6), 80–83.
