# Registro de experimentos

Lista do que já foi testado no projeto: a pergunta de cada experimento, o que foi feito, os resultados e a
conclusão, com data. Serve para conferir o que já existe antes de propor um experimento novo. Os números vêm dos
documentos citados em cada entrada, que trazem as fontes (CSVs no Drive, manifests, código).

**Como manter:**
- uma entrada nova por experimento, no fim da seção 2;
- a data é a da leitura do resultado (ou da decisão), no formato dd/mm/aaaa;
- quando um resultado substituir outro, mover o antigo para a seção 4 e dizer por quê;
- números aproximados levam "~" e a origem.

Atualizado em 02/01/2027.

---

## 1. Resumo

| ID | Data | Experimento | Conclusão curta |
|---|---|---|---|
| E01 | até 29/10/2026 | Fidelidade do pipeline com a biblioteca OmniCloudMask (PixBox S2, PixBox L8, CloudSEN12+) | Pipeline de métrica validado: reproduz o notebook de referência no PixBox S2 dentro da margem da cena ausente |
| E02 | 31/10/2026 | Auditoria das divisões e semelhança L1C × L2A | Sem vazamento entre splits; o L2A é quase uma cópia do L1C depois da normalização |
| E03 | 31/10/2026 | Revisão do protocolo de treino (v1 → v2) | Aumentos não eram aplicados e a validação era reamostrada; tudo da v1 foi descartado |
| E04 | nov/2026 | Busca de LR por rede (R-G-NIR e 13 bandas) | Nenhum vencedor na ponta da grade; LRs diferentes por rede |
| E05 | 15/11/2026 (confirmado 17/11) | Auditoria do recorte de 509 pixels | Defeito no recorte encontrado e corrigido; a diferença na faixa clear 0–10% era artefato |
| E06 | 19/11/2026 | Fase 2, R-G-NIR: OCM × Swin-T + UPerNet (treino L1C + L2A) | OCM vence o Swin nos três experimentos; vantagem grande só em sombra |
| E07 | 28/11/2026 | Fase 2b, 13 bandas (L1C): OCM × Swin-T + UPerNet | OCM continua à frente; em sombra a vantagem cai de 1,7 para 0,8 ponto |
| E08 | 01/12/2026 | U-Net + RegNetZ-D8 com Focal Tversky (receita antiga) | Melhor BOA em sombra; empata ou perde pouco em clear e cloud |
| E09 | 07/12/2026 | Cauda da distribuição do BOA por patch (13 bandas) | A mediana esconde falhas completas; a RegNetZ falha por completo em um pouco mais de cenas de sombra |
| E10 | 10/12/2026 | Precisão, revocação, F1 e IoU por classe (13 bandas) | O ganho de BOA da RegNetZ em sombra é troca de precisão por revocação; F1 empatado |
| E11 | 21/12/2026 | Focal Tversky × entropia cruzada no protocolo único (`l1c13-ft`) | Sombra +0,9 a +2,8 de BOA nas quatro redes, por troca de precisão por revocação; F1 igual ou menor; clear e cloud ~−0,5; o Swin passa o OCM em sombra |
| E12 | 23/12/2026 | Robustez: inversão por seed, concordância entre métricas e teste direto perda × arquitetura | A perda muda a diferença OCM − Swin em sombra em −1,90 ponto [−2,63; −1,19], já com a variação entre seeds; BOA e F1 não ordenam as redes igual em sombra (τ = −0,21); com uma seed, o vencedor OCM × Swin em sombra muda em 32% das escolhas |
| E13 | 23/12/2026 | Ponto de operação em sombra: viés no escore dos modelos já treinados | No mesmo ponto de operação, a Focal Tversky não separa sombra melhor que a entropia cruzada, e a vantagem do OCM sobre o Swin some (0,00 [−0,49; 0,48]); um viés constante sobe o BOA mediano em ~4 pontos e derruba a precisão de 82% para 65% |
| E14 | 24/12/2026 | Validação externa no KappaSet: os mesmos 30 modelos de 13 bandas, sem treino | O BOA mediano também premia sombra demais lá (OCM: BOA 90,6 → 92,1, precisão 59 → 43%, F1 66,0 → 56,9); a Focal Tversky não separa sombra melhor em nenhuma rede; a vantagem do OCM sobre o Swin em sombra não se confirma (+0,29 [−0,14; 0,73]) |
| E15 | 25/12/2026 | Por que o BOA mediano premia sombra demais: o preço por raridade | No patch mediano com sombra, 1 pixel perdido pesa como 7,2 falsos; a raridade prevê um viés de 2,0 (1,4 a 2,7), perto do medido (1,3 a 1,7); 304 dos 975 patches não têm sombra e não contam |
| E16 | 25/12/2026 | O preço do BOA testado: nuvem como controle, raridade por grupos, OmniCloudMask 1.0 a 4.0 e KappaSet sem áreas repetidas | Em nuvem o viés não rende (−0,06 a +0,07 de BOA); nas quatro versões publicadas rende 3,5 a 4,5 e tira 17 a 23 de precisão; na mesma revocação, a 3.0 tem 3,0 pontos a mais de precisão que a 2.0 (mesmas redes, mais dados) e BOA mediano indistinguível |
| E17 | 26/12/2026 | Sobreposição do teste com os dados do OmniCloudMask 3.0 e 4.0 | 5 dos 975 patches dividem lugar com o 2k, nenhum com o scribble; sem os patches em comum, a 3.0 segue mais precisa que a 2.0 na mesma revocação (+2,69 [1,43; 3,96] no corte mais severo) |
| E18 | 27/12/2026 | Intervalos e testes para os resultados centrais | A constante rende BOA e tira precisão em sombra nas 4 redes, nas 4 versões publicadas e no KappaSet, com intervalos longe de 0; em nuvem o efeito cabe em ±0,25 ponto; 3.0 − 2.0 em precisão e Focal Tversky no OCM se sustentam; 2.0 − 1.0 em precisão, não |
| E19 | 27/12/2026 | Dobro de épocas (60), seed 0, três redes e duas perdas | A constante ainda rende BOA e tira precisão, e OCM e Swin seguem sem diferença em BOA por ROI e em precisão na mesma revocação; a Focal Tversky estava subtreinada, e as conclusões sobre a perda ficam limitadas a 30 épocas |
| E20 | 28/12/2026 | Contar os patches sem sombra, de três outras formas | A nossa forma, deixá-los fora, é a do código do CloudSEN12. No CloudSEN12+ a constante rende BOA em todas (1,7 a 7,6 pontos); no KappaSet o ganho vira perda em duas; a forma de contar, sozinha, muda a nota de um modelo em 9 a 10 pontos |
| E21 | 28/12/2026 | Custo das redes: parâmetros, operações e tempo em CPU | O ensemble OCM tem menos parâmetros que o Swin (50,7 contra 59,0 milhões), mas faz mais operações (317 contra 236 G) e leva 2,4 vezes o tempo em CPU |
| E22 | 29/12/2026 | O que a constante de sombra faz com a máscara final (nuvem e sombra juntas), e o tamanho real dos ganhos | A mesma constante sobe o BOA mediano de sombra em 3,5 a 4,5 e derruba o da máscara final em 1,0 a 2,7, nos oito modelos; no KappaSet, −2,5 a −3,4. O pixel limpo retirado passa a 1,4 a 1,6 vez o de antes. Corrige leituras de E13, E15 e E16 |
| E23 | 30/12/2026 | Para quem a constante de sombra vale a pena: custo da máscara conforme o preço de um pixel contaminado | A constante escolhida pela nota de sombra ganha de não somar nada quando um pixel contaminado vale mais que 1,3 a 1,9 pixel limpo, e é quase a melhor possível entre 2 e 3. A nota de válido/inválido embute 1,1. As três previsões falharam, no todo ou em parte |
| E24 | 30/12/2026 | A constante em três cenas reais, escolhidas por regra escrita antes | Em 56% dos patches a nota de sombra sobe e a da máscara cai; em 32% as duas sobem; em 12,5% as duas caem. Na cena típica do primeiro grupo, sombra 91,7 → 94,0 e máscara 94,0 → 91,6. Nessas cenas, o que muda fica junto das bordas; no teste inteiro, não (E25) |
| E25 | 30/12/2026 | As duas notas sem os pixels junto das bordas do rótulo | A contradição se sustenta nos 8 modelos, com 10, 20 e 50 m de faixa. A queda da máscara não muda; o ganho em sombra cai à metade sem 20 m e a cerca de um quarto ou menos sem 50 m. Corrige E24: no teste inteiro, a maior parte do pixel limpo perdido está longe das bordas |
| E26 | 30/12/2026 | A troca ao longo da constante, o preço de cada patch, um limite para a perda da máscara e a Focal Tversky | Com perda limitada a 0,5 na validação, sombra +1,7 a +2,7 e máscara sem mudança distinguível nos 8 modelos do CloudSEN12+; no KappaSet a máscara cai 0,5 a 1,0. A queda da máscara vem dos patches com pouco céu limpo; com os pixels somados é de 0,2 a 0,7. A Focal Tversky faz a mesma troca com 30 épocas |
| E27 | 31/12/2026 | A constante ou a dilatação da máscara: o que cada uma deixa passar, com o mesmo céu limpo perdido | Empate: na máscara, a constante de maior nota de sombra equivale a dilatar 23 a 30 m. As duas juntas custam 1% a 3% menos a partir de preço 2. A constante ainda baixa a nota da máscara já dilatada |
| E28 | 31/12/2026 | Escolher o limite da máscara no próprio KappaSet | Escolhido em metade do KappaSet, o limite de 0,5 vale em média na outra metade: máscara −0,44 a −0,46 e sombra +0,7 a +1,1, nas 4 redes. Mas pede centenas de lugares anotados: com 25 a 100, a perda média é de cerca de 0,6, e 13% a 21% das escolhas perdem mais de 1 ponto |
| E29 | 31/12/2026 | Teste de uso: a imagem sem nuvem feita com cada máscara, nas 5 datas de cada região do teste | A constante de maior nota de sombra **afasta** a imagem sem nuvem da feita com a máscara do anotador nos 8 modelos (+0,07 a +0,13 ponto de reflectância, 8% a 15% da distância), com diferença sustentada. A limitada não muda de forma sustentada. Por número de datas limpas o sinal vira: ajuda onde só há uma, atrapalha onde há três ou mais |
| E30 | 31/12/2026 | A constante lida com a eficácia de Tang 2024, que desconta a frequência da classe | Exploratório. A constante de maior nota de sombra **baixa** a eficácia de sombra em 2,0 a 3,3 nos 8 modelos, enquanto o BOA dos mesmos pixels sobe 4,9 a 6,2. A limitada não muda a eficácia no CloudSEN12+ e a baixa em 1,0 a 1,5 no KappaSet |
| E31 | 31/12/2026 | O que a constante gasta em cada faixa de céu limpo | Exploratório. O gasto varia de 3 a 5 vezes entre as faixas e o preço do patch, mais de 100 vezes. Em 60% a 72% dos patches a constante gasta mais que o preço |
| E32 | 31/12/2026 | A constante em toda a máscara, em vez de só na sombra; e o que muda no KappaSet | A soma deixa menos contaminação que a constante só na sombra pelo mesmo céu limpo: −0,09 a −0,59 no CloudSEN12+ (7 de 8 intervalos sem o 0) e −0,29 a −0,68 no KappaSet (6 de 6). Com preço 3, custa 3% a 20% menos que a dilatação. Ainda baixa a nota da máscara. Previsão da calibração falhou |
| E33 | 31/12/2026 | Contas pedidas pelos avaliadores: versões publicadas em pares, 60 épocas na máscara, preço do patch como previsor | Exploratório. Nenhum par de versões do OmniCloudMask tem as duas notas em lados opostos com sustentação. Com 60 épocas a máscara ainda cai, 0,7 a 1,9. O preço do patch acerta o sinal em 79% a 83% dos patches |
| E34 | 02/01/2027 | Modelos publicados de outras famílias (UNetMobV2, DTACSNet, CloudS2Mask e cinco máscaras prontas) e a soma na imagem sem nuvem | A constante repete o efeito nas quatro redes; nenhum par publicado é oposto como distribuído, mas a constante cria a troca em 36 de 96; a soma não melhora a composição contra nenhuma constante |
| E35 | 02/01/2027 | Contas pedidas na terceira avaliação, com os dados salvos: todas as redes com a constante, escolha repetida, sorteio de patches e pixels somados | Exploratório. Com a constante em todas as redes, a diferença típica entre duas cai de 1,1 para 0,6 em sombra e sobe de 0,7 para 1,6 na máscara |

---

## 2. Experimentos

### E01. Fidelidade do pipeline com a biblioteca OmniCloudMask (Fase 0)

**Data:** concluída até 29/10/2026 (registrada nas notas técnicas nessa data).

**Premissa:** antes de comparar modelos, o pipeline (mapeamento de rótulos, amostragem de pixels e métrica BOA)
precisa reproduzir um resultado conhecido.

**O que foi feito:**
- pacote `omnicloudmask` 1.7.0 com os pesos mais recentes;
- três coleções: PixBox Sentinel-2 (28 das 29 cenas), PixBox Landsat 8 (11 cenas) e o teste do CloudSEN12+.

**Resultados (BOA, %):**

| Coleção | Pixels | clear | cloud | shadow |
|---|---|---|---|---|
| PixBox Sentinel-2, 28 cenas | 16.801 | 92,35 | 91,60 | 82,07 |
| PixBox Landsat 8, 11 cenas | 18.830 | 96,47 | 96,35 | 83,64 |
| CloudSEN12+ teste, 975 patches (pixels somados, recorte antigo) | 252.603.975 | 94,32 | 93,91 | 88,02 |

- No PixBox S2, a diferença para o notebook de referência do pacote é de −0,07, +0,08 e +0,70 ponto. Fica dentro da
  margem que a cena ausente explica (78,53 a 81,62 em sombra) (DIVERGENCES D11).
- Os valores do artigo do OCM (92,2 / 91,2 / 80,5 no PixBox S2) vêm dos pesos 1.0. O notebook de referência, com
  pesos mais novos, dá +0,22 / +0,32 / +0,87 ponto (D9).
- No PixBox L8, os pesos 4.0 ficam +5,02 / +4,89 / +8,42 pontos acima do artigo, quase tudo em sensibilidade (D14).

**Conclusão:** o pipeline de métrica está validado. Valores do artigo e da versão 4.0 não são intercambiáveis, então
a fase 2 treina os modelos em vez de comparar com a 4.0.

**Ressalvas:**
- Na Fase 0, os pesos 1.0 não carregaram (D13), mas a fase 2 pontua a 1.0 (E06). Conferir se a D13 precisa ser
  atualizada.
- A linha do CloudSEN12+ usa pixels somados e o recorte antigo (E05), então não se compara com o BOA mediano por patch
  das fases seguintes (ver seção 4).

**Fontes:** `notas_tecnicas_implementacao.md` seção 6; `protocols/DIVERGENCES.md` D9, D11, D13, D14;
`protocols/ocm_protocol.md`.

---

### E02. Auditoria das divisões e semelhança L1C × L2A

**Data:** 31/10/2026.

**Premissa:** treinar com L1C e L2A juntos, como o OCM, não pode vazar informação entre splits. Também era preciso
saber quanto o L2A acrescenta de fato.

**O que foi feito:** `datasets/split_audit.py` e `eval/level_similarity.py`; semelhança medida em 200 patches de
treino.

**Resultados:**
- Splits: treino 1.698 ROIs, validação 107, teste 195; nenhuma ROI em dois splits; todo patch existe nos dois níveis
  (8.490 / 535 / 975).
- Semelhança do mesmo patch entre L1C e L2A (mediana [quartis]):

| Banda | Diferença bruta relativa | Correlação | Diferença após o Z-score (`z_rmse`) |
|---|---|---|---|
| B04 | 0,164 [0,105–0,224] | 0,996 [0,987–0,999] | 0,088 [0,042–0,162] |
| B03 | 0,230 [0,160–0,297] | 0,990 [0,968–0,998] | 0,141 [0,068–0,251] |
| B8A | 0,051 [0,031–0,077] | 0,998 [0,987–0,999] | 0,068 [0,039–0,160] |

**Conclusão:**
- Não há vazamento.
- Depois da normalização, o L2A é quase uma cópia do L1C. O treino deve ser descrito como 8.490 cenas em dois níveis,
  não 16.980 imagens diferentes.
- O teste principal é só L1C; o L2A é um resultado secundário e nunca é somado ao L1C.

**Fontes:** `notas_tecnicas_implementacao.md` seção 2.18; ADR-0023 D5.

---

### E03. Revisão do protocolo de treino (v1 → v2)

**Data:** 31/10/2026.

**Premissa:** o protocolo declarado na ADR-0023 precisa ser o protocolo de fato executado, igual para as duas
arquiteturas.

**O que foi encontrado nas primeiras runs (v1):**
- os aumentos de dados eram declarados nos manifests, mas nenhum código os aplicava. As três runs do OCM terminadas
  atingiram a menor perda de validação na época 16 de 30 e pioraram depois;
- a validação era reamostrada como o treino (9 a 22 m), enquanto o teste é a 10 m nativos.

**Decisão:** revisão 2 da ADR-0023.
- Os quatro aumentos do artigo do OCM passam a ser aplicados: retângulo aleatório, borda de cena, rotações e
  espelhamentos, rasgo.
- A validação passa a rodar a 10 m.
- As buscas de LR recomeçam.

**Conclusão:** todas as runs da v1 foram descartadas. Os ids ganharam o sufixo `-v2`. Sem aumentos, a comparação
favoreceria a CNN, porque transformers dependem mais de aumento de dados.

**Fontes:** `adr/ADR-0023.md`, revisão 2; DIVERGENCES D16; PR #7.

---

### E04. Busca da taxa de aprendizado por rede

**Data:** novembro de 2026: R-G-NIR depois da revisão 2 (E03), e 13 bandas a partir de 20/11/2026.

**Premissa:** cada rede recebe a mesma busca, para que nenhuma arquitetura saia em desvantagem por um LR mal
escolhido (ADR-0023 D2, DIVERGENCES D15).

**O que foi feito:**
- grade de seis pontos (3e-5 a 1e-2);
- proxy de 5 + 5 épocas na seed 0;
- nota de cada candidato: menor perda de validação da segunda fase do proxy.

**Resultados (perda de validação; vencedor em negrito):**

| Rede | 3e-5 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|---|---|
| regnety, R-G-NIR | 0,4894 | 0,3928 | 0,3385 | 0,2913 | **0,2857** | div. |
| convnext, R-G-NIR | 0,3157 | 0,2969 | **0,2889** | 0,3030 | 0,4858 | div. |
| Swin, R-G-NIR | 0,2946 | 0,2668 | **0,2625** | 0,2627 | 0,2763 | 0,3832 |
| regnety, 13 bandas | 0,4234 | 0,3675 | 0,3147 | **0,2964** | div. | div. |
| convnext, 13 bandas | 0,3142 | 0,2858 | **0,2852** | 0,3055 | 0,4576 | div. |
| Swin, 13 bandas | 0,3101 | 0,2772 | **0,2541** | 0,2567 | 0,2747 | 0,3368 |

**Conclusão:**
- Nenhum vencedor ficou numa ponta da grade.
- No Swin R-G-NIR, 3e-4 e 1e-3 empataram (diferença de 0,0002).
- O regnety muda de LR entre 3 e 13 bandas (0,003 para 0,001); o convnext e o Swin ficam em 0,0003.

**Fontes:** `protocols/configuracoes_de_treino.md` seção 2.5; arquivos `*-lr-search.json` no Drive.

---

### E05. Auditoria do recorte do patch de 509 pixels

**Data:** defeito encontrado em 15/11/2026; correção confirmada em 17/11/2026.

**Premissa:** os modelos treinados ficavam muito abaixo das versões da biblioteca só na faixa clear 0–10% (n = 162,
contra n = 57 no projeto anterior). Era preciso saber se isso era diferença entre os modelos ou erro de dados.

**O que foi verificado:**
- todos os modelos usam os mesmos patches e os mesmos rótulos;
- nenhum patch tinha menos de 1.527 pixels de céu limpo (3 × 509), e 67 tinham exatamente isso;
- a faixa era preenchimento: imagem zerada, rotulada como céu limpo. A biblioteca a acertava por inteiro por causa
  da máscara de no-data;
- o preenchimento fica à direita e embaixo, e não à esquerda, como diz o dataset card.

**Resultados (faixa clear 0–10%, mediana, seed 0):**

| Modelo | BOA antes (n 162) | BOA depois (n 97) |
|---|---|---|
| OmniCloudMask 1.0 (biblioteca) | 0,952 | 0,841 |
| OmniCloudMask 4.0 (biblioteca) | 0,954 | 0,872 |
| OCM treinado (ensemble) | 0,868 | 0,870 |
| regnety treinado | 0,916 | 0,844 |
| convnext treinado | 0,835 | 0,849 |
| Swin treinado | 0,879 | 0,828 |

**Conclusão:**
- A diferença de 8 a 12 pontos era artefato do recorte.
- `VALID_COLUMNS` foi corrigido e `check_padding` passou a recusar recortes errados.
- As contagens novas levam `crop2` no nome.
- Os modelos R-G-NIR não foram retreinados (decisão de 15/11/2026, LIMITATIONS L1).

**Em aberto:** o n = 57 do projeto anterior não foi reproduzido.

**Fontes:** `AUDIT.md` A1; DIVERGENCES D17; LIMITATIONS L1; PRs #22 a #26.

---

### E06. Fase 2, R-G-NIR: OCM × Swin-T + UPerNet

**Data:** resultados lidos em 19/11/2026.

**Premissa:** sob o mesmo protocolo (ADR-0023 rev. 2), com R-G-NIR, os mesmos dados (L1C + L2A) e 5 seeds, a CNN do
OCM (ensemble regnety_004 + convnextv2_nano) e um transformer (Swin-T + UPerNet) se diferenciam?

**O que foi feito:**
- 15 runs (5 seeds × 3 redes), `fine_tune` 15 + 15 épocas;
- avaliação no teste L1C (principal) e L2A (secundário), com o recorte corrigido;
- BOA mediano por patch, mais comparação pareada por ROI (bootstrap, Wilcoxon, Holm);
- as versões 1.0 a 4.0 da biblioteca como referência.

**Resultados (BOA mediano por patch, %, teste L1C, média ± DP das seeds):**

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

Por ROI (pontos de BOA, IC 95%): OCM − Swin = +0,34 (clear), +0,30 (cloud), +1,73 (shadow, 87% das ROIs), todos
com p < 0,0001. O L2A dá as mesmas conclusões.

**Conclusão:**
- O OCM vence o Swin nos três experimentos, por pouco em clear e cloud e por bastante em sombra.
- Em sombra, a vantagem vem das backbones: cada uma sozinha já vence o Swin.
- Em clear e cloud, a vantagem vem do ensemble: o regnety sozinho empata com o Swin.
- Contra a 1.0 (mesmos dados, outra receita), o OCM treinado empata em clear e cloud e vence em sombra. Contra a 4.0
  (mais dados), perde cerca de 0,5 ponto em clear e cloud.

**Ressalvas:**
- o treino usou o recorte antigo (L1);
- a melhor época do OCM ficou entre 26 e 30 de 30, possivelmente subtreinado; a do Swin ficou entre 9 e 18.

**Fontes:** `results/fase2.md` parte 1; projeto, `claude/resultados-fase2.md`.

---

### E07. Fase 2b, 13 bandas (L1C): OCM × Swin-T + UPerNet

**Data:** decisão de 20/11/2026; resultados lidos em 28/11/2026.

**Premissa:** o ranking do E06 se mantém quando as duas arquiteturas veem as 13 bandas do Sentinel-2?

**O que foi feito:**
- 13 bandas, só L1C, porque o L2A não tem B10;
- recorte corrigido;
- primeira camada adaptada de 3 para 13 canais pela mesma regra do timm nas duas redes;
- nova busca de LR (E04), 5 seeds.

**Resultados (BOA mediano por patch, %, teste L1C):**

| Modelo | clear | cloud | shadow |
|---|---|---|---|
| OCM (ensemble) | 91,48 ± 0,10 | 92,73 ± 0,12 | 89,83 ± 0,19 |
| regnety sozinha | 91,26 ± 0,19 | 92,81 ± 0,16 | 89,43 ± 0,19 |
| convnext sozinha | 90,57 ± 0,16 | 91,84 ± 0,17 | 89,04 ± 0,43 |
| Swin-T + UPerNet | 91,65 ± 0,34 | 92,62 ± 0,36 | 89,17 ± 0,68 |

Por ROI: OCM − Swin = +0,25 (clear, p 0,0008), +0,32 (cloud, p 0,0003), +0,78 (shadow, p < 0,0001).

13 bandas − R-G-NIR, por ROI (só informativo):

| Arquitetura | clear | cloud | shadow |
|---|---|---|---|
| OCM | +0,19 | +0,38 | −0,44 |
| Swin | +0,29 | +0,36 | +0,50 |

**Conclusão:**
- O OCM continua à frente do Swin nos três experimentos. Em sombra, a vantagem cai de 1,7 para 0,8 ponto e vem do
  ensemble: nenhuma backbone sozinha vence o Swin com clareza.
- Com 13 bandas, o Swin melhora em tudo; o OCM melhora pouco em clear e cloud e piora em sombra.
- Nenhum modelo de 13 bandas alcança a 4.0 em clear e cloud.

**Ressalva:** a comparação 13 × 3 bandas não isola as bandas, porque mudam também os dados de treino, o recorte e a
primeira camada (LIMITATIONS L2).

**Fontes:** `results/fase2.md` parte 2; DIVERGENCES D18; LIMITATIONS L2; PRs #28, #32.

---

### E08. U-Net + RegNetZ-D8 com Focal Tversky (receita do repositório anterior)

**Data:** treino a partir de 28/11/2026; resultados lidos em 01/12/2026.

**Premissa:** os resultados da rede proposta no repositório Cloud-Segmentation se repetem com 5 seeds?

**O que foi feito:**
- `smp.Unet` com `tu-regnetz_d8`, 13 bandas, L1C;
- Focal Tversky (α 0,3, β 0,7, γ 0,75), Adam 1e-4, ReduceLROnPlateau;
- até 50 épocas com parada antecipada, lote 4;
- canvas de 512 com o preenchimento na perda, sem aumento de dados;
- seeds 42 a 46.

**Resultados (BOA mediano por patch, %, teste L1C):**

| Modelo | clear | cloud | shadow |
|---|---|---|---|
| RegNetZ-D8 | 91,71 ± 0,40 | 92,94 ± 0,19 | 92,60 ± 0,21 |
| OCM 13 bandas | 91,48 ± 0,10 | 92,73 ± 0,12 | 89,83 ± 0,19 |
| Swin 13 bandas | 91,65 ± 0,34 | 92,62 ± 0,36 | 89,17 ± 0,68 |
| OmniCloudMask 4.0 (biblioteca) | 92,27 | 93,16 | 90,33 |

Por ROI:

| Comparação | clear | cloud | shadow |
|---|---|---|---|
| RegNetZ − OCM | −0,33 (p 0,31) | −0,49 (p 0,0005) | +1,63 (83% das ROIs, p < 0,0001) |
| RegNetZ − Swin | −0,08 (p 0,77) | −0,17 (p 0,77) | +2,41 (85% das ROIs, p < 0,0001) |

**Conclusão:**
- É a melhor em sombra no BOA, acima até da 4.0.
- Empata com o Swin em clear e cloud, e perde pouco para o OCM em cloud.
- A seed 44 é a mais fraca em clear (91,0).

**Ressalva:** a receita difere em perda, otimizador, épocas, lote, normalização, aumento de dados e preenchimento,
então o ganho não pode ser atribuído à arquitetura nem à perda (DIVERGENCES D19). O E10 mostra de onde ele vem.

**Situação:** removida do código e da avaliação em 13/12/2026. No lugar dela entrou o experimento de perda `l1c13-ft`,
que aplica a Focal Tversky às redes da comparação com o protocolo único (D21).

**Fontes:** `results/fase2.md` parte 3; DIVERGENCES D19; `protocols/configuracoes_de_treino.md`; PRs #35, #36.

---

### E09. Cauda da distribuição do BOA por patch (13 bandas)

**Data:** código em 06/12/2026; figuras lidas em 07/12/2026.

**Premissa:** o BOA mediano é o padrão do CloudSEN12, mas a mediana não mostra os patches em que o modelo falha. Dois
modelos com a mesma mediana podem ter caudas diferentes.

**O que foi feito:**
- quantis da cauda do BOA por patch (`TAIL_QUANTILES`, `boa_tails`);
- distribuição acumulada com zoom nos 20% piores;
- figuras `phase2-v2-l1c13-tail-{clear,cloud,shadow}.png`.

**Resultados (leitura das figuras):**
- o degrau em BOA 50% corresponde a falhas completas: nenhum pixel da classe previsto no patch;
- em sombra, a RegNetZ é melhor na maioria dos patches, mas falha por completo em um pouco mais de cenas que os
  outros modelos (~2,5% dos patches, lido na figura);
- em clear e cloud, a melhor cauda é a do OCM 13 bandas.

**Conclusão:** a mediana e a cauda podem ordenar os modelos de forma diferente. As duas precisam ser reportadas
juntas.

**Pendente:** a tabela exata da cauda (`table_tails`) ainda não foi transcrita para os documentos.

**Fontes:** `eval/phase2.py` (`patch_boa`, `boa_tails`); `pipelines/l1c13_eval.py` (`table_tails`,
`figure_tails`); PR #41.

---

### E10. Precisão, revocação, F1 e IoU por classe (13 bandas)

**Data:** 10/12/2026.

**Premissa:** o BOA quase não pune falsos alarmes de uma classe rara. É preciso verificar se o ganho da RegNetZ em
sombra é melhor detecção ou só mais pixels marcados como sombra.

**O que foi feito:**
- precisão, revocação, F1 e IoU por classe, com pixels somados no teste e também como medianas por patch;
- falsos alarmes nos patches sem a classe;
- galeria das piores cenas;
- figura `phase2-v2-l1c13-precision-recall.png`.

**Resultados (sombra; valores aproximados, lidos na figura):**

| Modelo | Revocação | Precisão | F1 |
|---|---|---|---|
| OmniCloudMask 1.0 (biblioteca) | ~74,7 | ~83,8 | ~79,0 |
| OmniCloudMask 2.0 (biblioteca) | ~76,5 | ~82,7 | ~79,5 |
| OmniCloudMask 3.0 (biblioteca) | ~77,9 | ~84,5 | ~81,1 |
| OmniCloudMask 4.0 (biblioteca) | ~77,4 | ~85,5 | ~81,2 |
| OCM R-G-NIR | ~78 | ~82,8 | ~80,3 |
| Swin R-G-NIR | ~74,8 | ~83,1 | ~78,7 |
| OCM 13 bandas | ~77 | ~82,3 | ~79,6 |
| Swin 13 bandas | ~75,7 | ~82,9 | ~79,1 |
| RegNetZ 13 bandas | ~81,7 | ~77,6 | ~79,6 |

**Conclusão:**
- O ganho de BOA da RegNetZ em sombra é uma troca de precisão por revocação, como se espera da Focal Tversky com
  β > α.
- Ela tem a maior revocação e a menor precisão, empata no F1 com o OCM 13 bandas e fica abaixo das versões 3.0 e 4.0.
- O BOA mediano premia essa troca.

**Pendente:**
- tabelas exatas de métricas por classe e de falsos alarmes (rodar `evaluate_l1c13_molab.py` depois do PR #43);
- figuras da galeria, ainda não recebidas.

**Fontes:** `eval/phase2.py` (`class_metrics`, `false_alarms`); `eval/plots.py` (`plot_precision_recall`,
`plot_gallery`); PRs #42, #43; projeto, `claude/resultados-fase2.md`.

### E11. Focal Tversky × entropia cruzada no protocolo único (`l1c13-ft`)

**Data:** treino de 16/12 a 19/12/2026; avaliação lida em 21/12/2026.

**Premissa:** o ganho da RegNetZ em sombra (E08) veio da perda? Se a Focal Tversky for a causa, ele deve aparecer nas
redes da comparação treinadas com o mesmo protocolo, mudando só a perda (DIVERGENCES D21).

**O que foi feito:**
- regnety, convnext e Swin com a Focal Tversky (α 0,3, β 0,7, γ 0,75, preenchimento fora da perda), 13 bandas, L1C,
  recorte corrigido, 5 seeds;
- nova busca de LR: regnety 0,001 e convnext 0,0003, como na entropia cruzada; Swin 0,001 (era 0,0003);
- avaliação no teste L1C com a das 13 bandas: BOA, comparação pareada por ROI, precisão e revocação, cauda e galeria.

**Resultados (Focal Tversky − entropia cruzada, por ROI, pontos de BOA):**

| Rede | clear | cloud | shadow |
|---|---|---|---|
| OCM | −0,50 | −0,51 | +0,93 (79% das ROIs) |
| regnety | −0,50 | −0,49 | +2,01 (89%) |
| convnext | −0,55 | −0,62 | +1,45 (84%) |
| Swin | −0,14 (p 0,041, IC inclui 0) | −0,25 | +2,83 (94%) |

Sombra, pixels do teste somados (média das seeds):

| Rede | Revocação CE → FT | Precisão CE → FT | F1 CE → FT |
|---|---|---|---|
| regnety | 75,75 → 80,44 | 81,06 → 75,38 | 78,31 → 77,82 |
| convnext | 76,66 → 80,03 | 80,85 → 74,69 | 78,69 → 77,27 |
| OCM | 76,99 → 79,06 | 82,35 → 77,20 | 79,58 → 78,12 |
| Swin | 75,69 → 82,19 | 82,90 → 76,05 | 79,13 → 79,00 |

OCM − Swin com Focal Tversky, sombra: −1,12 [−1,60; −0,68] por ROI (p 0,004), diferença mediana −0,10, OCM vence em
48% das ROIs.

**Conclusão:**
- O ganho em sombra é da perda: aparece nas quatro redes com o protocolo único.
- Ele é troca de precisão por revocação. O F1 e o IoU de sombra ficam iguais ou caem, e clear e cloud perdem cerca de
  0,5 ponto de BOA (menos no Swin).
- O ranking entre arquiteturas em sombra depende da perda: com entropia cruzada o OCM vence o Swin; com Focal Tversky
  o Swin fica à frente na média.
- Com a mesma perda, o Swin (91,87) chega perto da RegNetZ (92,60) no BOA mediano de sombra; a diferença restante não
  foi testada.

**Ressalvas:** melhor época na 29ª ou 30ª em todas as runs; um conjunto de dados; L1C.

**Fontes:** `results/fase2.md` seção 4; DIVERGENCES D21; PRs #47, #49; tabelas `phase2-v2-report-test-l1c13-*-focal-tversky-*`
no Drive.

### E12. Robustez: seeds, métricas e perda × arquitetura

**Data:** 23/12/2026. Sem treino nem inferência: só as contagens por patch já salvas.

**Premissa:** as conclusões de E07 e E11 podem depender da seed e da métrica. E "o ranking muda com a perda" tinha sido
lido de duas comparações separadas, não testado em si.

**O que foi feito:**
- inversão: as 25 escolhas de uma seed por modelo, contra o sinal da diferença entre as médias (ensemble fora dos pares
  com os próprios membros, que dividem as seeds);
- concordância: τ de Kendall entre os rankings das 8 redes de 13 bandas (4 redes × 2 perdas);
- interação: (OCM − Swin com Focal Tversky) − (OCM − Swin com entropia cruzada), por ROI, com bootstrap que reamostra as
  ROIs e também as seeds. O intervalo de E07 e E11 reamostra só as ROIs;
- precisão, revocação, F1 e IoU exatos dos 16 modelos (13 bandas, R-G-NIR e biblioteca).

**Resultados, OCM − Swin em sombra por ROI (pontos de BOA, n = 194):**

| | Média | IC 95%, ROIs | IC 95%, ROIs e seeds | Mediana | ROIs acima de 0 |
|---|---|---|---|---|---|
| Entropia cruzada | +0,78 | [0,42; 1,16] | [0,17; 1,40] | +0,72 | 73% |
| Focal Tversky | −1,12 | [−1,58; −0,68] | [−1,65; −0,63] | −0,10 | 48% |
| Mudança com a perda | −1,90 | [−2,38; −1,45] | [−2,63; −1,19] | −0,95 | 19% |

No F1 agregado de sombra a mudança também aparece: −1,33 [−2,27; −0,38], com ROIs e seeds. Separados, OCM − Swin em F1 é
+0,44 [−0,34; 1,17] com entropia cruzada (inconclusivo) e −0,88 [−1,72; −0,11] com Focal Tversky.

**Inversão com uma seed por modelo (BOA mediano):**
- OCM × Swin com entropia cruzada: 32% em sombra, 44% em clear, 52% em cloud;
- OCM × Swin com Focal Tversky: 4% em sombra, 0% em clear, 44% em cloud;
- 11 dos 24 pares (4 pares × 2 perdas × 3 classes) têm alguma inversão. Média em sombra: 22%.
- Menor diferença detectável em sombra, OCM × Swin, por ROI (80% de poder, 5%): 1,8 ponto com uma seed e 0,9 com cinco
  (entropia cruzada); 1,1 e 0,7 (Focal Tversky).

**Concordância em sombra:** τ entre BOA mediano e F1 = −0,21 (8 redes) e 0,03 (os 16 modelos). O Swin com Focal Tversky é o
1º em BOA e o 3º em F1; o OCM com entropia cruzada é o 1º em F1 e o 5º em BOA. Em clear as duas métricas concordam (τ 0,79);
em cloud, pouco (0,36).

**F1 agregado de sombra, Focal Tversky − entropia cruzada (IC com ROIs e seeds):** OCM −1,46 [−2,15; −0,81]; convnext −1,42
[−2,19; −0,64]; regnety −0,49 [−1,21; 0,15]; Swin −0,13 [−1,09; 0,73]. A queda é clara só no OCM e no convnext.

**Conclusão:**
- a perda muda a comparação entre arquiteturas em sombra, e isso resiste à variação entre seeds e à troca de BOA por F1;
- com Focal Tversky a vantagem do Swin é da média: na ROI típica os dois empatam;
- a escolha entre BOA e F1 decide qual rede é "a melhor" em sombra;
- em clear, OCM × Swin troca de sinal entre a média por ROI (+0,25) e o BOA mediano (−0,16): não dá para dizer que o OCM
  vence em clear sem citar a métrica.

**Ressalvas:** 5 seeds, e o bootstrap de 5 seeds tende a subestimar a variação entre elas; τ com 8 modelos é grosseiro e não é
um teste; as redes não são independentes (o OCM é feito de duas delas).

**Fontes:** `results/seed-flips-l1c13.csv`, `results/metric-agreement-l1c13.csv`, `results/class-metrics-all-models-l1c-test.csv`,
figura `results/sombra-seeds-e-metricas.png`; código em `src/cloudband/eval/robustness.py`.
Os intervalos de F1 e a menor diferença detectável foram calculados à parte e ainda não têm função no repositório.

### E13. Ponto de operação em sombra

**Data:** 23/12/2026. Só inferência, no molab (`operating_point_l1c13_molab.py`).

**Premissa:** a Focal Tversky (E11) aprende a separar sombra melhor, ou só prevê mais sombra? E a vantagem do OCM sobre o Swin
(E07) vem da rede ou do ponto em que cada uma opera?

**O que foi feito:**
- um viés constante somado ao log da probabilidade de sombra, de −4 a 4 em passos de 0,1, nos 30 checkpoints de 13 bandas;
- viés escolhido na validação e lido no teste; IC 95% com reamostragem de ROIs e de seeds;
- conferência: sem viés, as contagens são idênticas às salvas na avaliação (diferença de 0 pixel).

**Resultados, Focal Tversky − entropia cruzada movida para a mesma revocação (pontos, teste):**

| Rede | Viés médio | Revocação | Precisão | F1 | BOA por ROI | BOA mediano |
|---|---|---|---|---|---|---|
| OCM | 0,22 | −0,80 [−2,10; 0,34] | −2,54 [−3,73; −1,30] | −1,68 [−2,44; −1,01] | −0,32 [−0,84; 0,16] | +0,62 [0,18; 1,00] |
| convnext | 0,38 | −0,90 [−2,09; 0,19] | −1,96 [−3,01; −0,93] | −1,47 [−2,23; −0,72] | −0,38 [−0,87; 0,10] | +0,29 [−0,09; 0,70] |
| regnety | 0,42 | −0,28 [−1,53; 1,00] | −0,86 [−2,23; 0,46] | −0,58 [−1,23; 0,05] | −0,10 [−0,58; 0,43] | +0,41 [0,03; 0,94] |
| Swin | 0,48 | +0,63 [−0,89; 2,08] | −1,17 [−2,83; 0,49] | −0,31 [−1,13; 0,49] | +0,24 [−0,41; 0,81] | +0,41 [−0,07; 0,86] |

**OCM − Swin em sombra (pontos, teste):**

| | BOA por ROI, como treinados | BOA por ROI, revocação de 80% | F1, como treinados | F1, revocação de 80% |
|---|---|---|---|---|
| Entropia cruzada | +0,78 [0,20; 1,40] | **0,00 [−0,49; 0,48]** | +0,44 [−0,29; 1,19] | +0,34 [−0,39; 1,10] |
| Focal Tversky | −1,12 [−1,66; −0,61] | −0,42 [−0,96; 0,11] | −0,88 [−1,75; −0,08] | −1,01 [−1,85; −0,22] |
| Mudança com a perda | −1,90 [−2,64; −1,15] | −0,42 [−1,08; 0,19] | −1,33 [−2,32; −0,38] | −1,35 [−2,29; −0,46] |

Com entropia cruzada a diferença também é inconclusiva a 75% (+0,27 [−0,34; 0,85]) e a 85% (−0,04 [−0,43; 0,34]) de revocação.

**O BOA mediano premia prever sombra demais.** Com o viés de maior BOA mediano na validação (~1,3 a 1,7), sem treinar nada:

| Rede, entropia cruzada | BOA mediano | Revocação | Precisão | F1 |
|---|---|---|---|---|
| OCM | 89,8 → 93,5 | 77,0 → 90,9 | 82,4 → 64,9 | 79,6 → 75,7 |
| Swin | 89,2 → 93,4 | 75,7 → 91,6 | 82,9 → 62,3 | 79,1 → 74,1 |

É mais que qualquer diferença entre as redes de 13 bandas treinadas no protocolo único. O preço também aparece no F1 de cloud
(OCM, 92,2 → 91,1).

**Conclusão:**
- a Focal Tversky desloca o ponto de operação; no mesmo ponto ela não separa sombra melhor em nenhuma rede, e perde precisão com
  clareza no OCM e no convnext;
- a vantagem do OCM em sombra com entropia cruzada (E07) era de ponto de operação: a conclusão "o OCM vence o Swin em sombra" não
  vale mais como afirmação sobre a arquitetura;
- a maior parte da mudança de ranking de E12 em BOA também era. O que sobra é em F1: a Focal Tversky prejudica mais o OCM que o Swin;
- os escores da Focal Tversky são quase todos 0 ou 1: de −4 a 4 de viés, a revocação da regnety vai só de 79,8% a 81,1%
  (entropia cruzada: 27% a 99%). Quem treina com ela perde o ajuste depois do treino.

**Ressalvas:**
- a revocação foi igualada na validação, então no teste ela difere um pouco; a 80%, o OCM com Focal Tversky fica 1,4 ponto abaixo
  do Swin;
- 80% foi escolhido depois de ver os modelos, por estar perto do ponto da Focal Tversky; 75% e 85% só foram vistos com entropia
  cruzada;
- no BOA mediano sobra uma vantagem pequena da Focal Tversky (0,3 a 0,6), com intervalo acima de 0 no OCM e na regnety;
- com 60 épocas (seed 0) isto não se repete: a conclusão sobre a perda vale para o orçamento de 30 épocas (E19);
- só sombra, 13 bandas, um conjunto de dados.

**Fontes:** `results/operating-point-*.csv`, figura `results/ponto-de-operacao-sombra.png`; varreduras no Drive em
`results/operating_point/`; código em `src/cloudband/eval/operating_point.py`. Os valores a 75% e 85% e o F1 de cloud
foram calculados à parte.

### E14. Validação externa no KappaSet

**Data:** 24/12/2026. Só inferência, no molab (`kappaset_l1c13_molab.py`); diferenças de rótulo, reamostragem e seleção em D23.

**Premissa:** as conclusões de E12 e E13 valem em outro conjunto, com outros anotadores?

**O que foi feito:**
- os 30 checkpoints de 13 bandas (5 seeds × 2 perdas × 3 redes) e o ensemble do OCM em 9.237 sub-tiles de 1.077 produtos;
- 14 sub-tiles de 2 produtos ficaram fora, por estarem também no treino ou na validação do CloudSEN12+;
- a mesma varredura de viés de E13; IC 95% com reamostragem de produtos e de seeds;
- OmniCloudMask 3.0 e 4.0 não entram: treinaram no KappaSet.

**1. O BOA mediano premia sombra demais aqui também.** Viés de maior BOA mediano escolhido na validação do CloudSEN12+:

| Rede, entropia cruzada | BOA mediano | Revocação | Precisão | F1 |
|---|---|---|---|---|
| OCM | 90,6 → 92,1 | 74,4 → 85,2 | 59,3 → 42,7 | 66,0 → 56,9 |
| Swin | 90,7 → 92,0 | 74,6 → 85,8 | 60,3 → 40,9 | 66,7 → 55,4 |
| convnext | 89,4 → 91,1 | 73,3 → 84,6 | 58,9 → 41,3 | 65,3 → 55,5 |
| regnety | 90,9 → 91,9 | 74,1 → 85,9 | 57,1 → 38,5 | 64,5 → 53,2 |

O ganho de BOA é menor que no CloudSEN12+ (0,9 a 1,7 ponto, contra 3,7 a 4,2) e o preço em F1 é maior (9,1 a 11,3 pontos, contra
3,9 a 5,4).

**2. O viés escolhido no CloudSEN12+ serve para o BOA mediano, não para o F1.** Para o BOA ele fica a 0,3 ponto ou menos do melhor
possível aqui. Para o F1 ele piora o modelo (OCM, 66,0 → 65,2): o melhor viés no KappaSet é negativo (−0,8 a −0,9), isto é, prever
menos sombra.

**3. BOA mediano e F1 discordam em sombra** (τ = −0,36 nas 8 redes; −0,21 no CloudSEN12+). A regnety com Focal Tversky é a 1ª em
BOA mediano e a última em F1.

**4. Focal Tversky − entropia cruzada (pontos):**

| Rede | F1, como treinados | Precisão, mesma revocação | F1, mesma revocação |
|---|---|---|---|
| OCM | −1,90 [−2,68; −1,12] | −1,94 [−3,15; −0,72] | −1,26 [−2,09; −0,48] |
| convnext | −2,05 [−2,84; −1,19] | −1,73 [−3,05; −0,25] | −1,15 [−1,98; −0,26] |
| regnety | −2,22 [−2,85; −1,57] | +0,78 [−0,36; 1,86] | +0,58 [−0,18; 1,30] |
| Swin | −2,14 [−2,99; −1,41] | −0,85 [−2,39; 0,83] | −0,53 [−1,50; 0,39] |

**5. OCM − Swin em sombra (pontos):**

| | BOA por produto, como treinados | F1, como treinados | F1, revocação de 80% |
|---|---|---|---|
| Entropia cruzada | +0,29 [−0,14; 0,73] | −0,67 [−1,62; 0,14] | −0,29 [−1,42; 0,75] |
| Focal Tversky | −0,58 [−1,01; −0,13] | −0,42 [−1,07; 0,13] | −1,86 [−2,53; −1,20] |
| Mudança com a perda | −0,87 [−1,45; −0,31] | +0,25 [−0,68; 1,26] | −1,57 [−2,64; −0,35] |

**Conclusão:**
- as três conclusões de E13 se repetem: o BOA mediano premia excesso de sombra, a Focal Tversky não separa melhor, e OCM e Swin
  com entropia cruzada não se distinguem;
- a vantagem do OCM em sombra com entropia cruzada (E07) não se confirma nem como treinados;
- a perda ainda muda OCM − Swin em BOA, na mesma direção, com cerca de metade do tamanho de E12 (−1,90);
- um viés ajustado num conjunto não é o melhor em outro quando o critério é o F1.

**Ressalvas:**
- a precisão em sombra cai de 82% para 59% (OCM). Rótulos de outros anotadores, cenas escolhidas por serem difíceis e outra
  reamostragem entram nessa diferença, e este experimento não separa as causas;
- a "mesma revocação" foi fixada com os rótulos do próprio KappaSet, só para comparar modelos;
- a 80%, o OCM com Focal Tversky fica 1,2 ponto de revocação acima do Swin, porque os escores dela quase não se movem. Parte do
  −1,86 de F1 vem disso;
- na mesma revocação sobra uma vantagem pequena da Focal Tversky em BOA mediano (0,3 a 0,8), como em E13;
- 154 dos 1.079 produtos (14%) caem num quadrado da grade (110 km) que o CloudSEN12+ tem no treino ou na validação, em outra data.
  Continuam nas tabelas;
- a página do KappaSet fala em 1.038 produtos, e os nomes dos arquivos trazem 1.079. O motivo não foi verificado.

**Substitui** a leitura de 23/12/2026, que não tirava os 2 produtos repetidos (defeito na leitura do `s2_id`, D23). Nenhuma
estimativa citada aqui mudou mais que 0,1 ponto.

**Fontes:** `results/kappaset-*.csv`, figuras `results/kappaset-vies-ocm.png` e `results/kappaset-ponto-de-operacao-sombra.png`;
varreduras no Drive em `kappaset/sweeps/`. O τ foi calculado à parte, a partir de `kappaset-as-trained.csv`.

### E15. O preço de uma sombra perdida no BOA

**Data:** 25/12/2026. Só contas sobre contagens já salvas (teste do CloudSEN12+, 13 bandas).

**Premissa:** em E13 e E14 o BOA mediano sobe quando o modelo prevê sombra demais. A raridade da classe explica isso?

**O que foi feito:** o BOA de um patch é a média da revocação de sombra e da revocação do resto. Com π a fração de sombra do patch, um
pixel perdido custa 1/π e um falso custa 1/(1 − π). Portanto, um perdido vale (1 − π)/π falsos, e, com probabilidades calibradas, o
melhor é somar ln[(1 − π)/π] ao escore de sombra (Menon et al., 2021).

| Classe | Patches | Fração mediana da classe | Falsos por pixel perdido | Viés previsto (quartis) | Viés medido, entropia cruzada |
|---|---|---|---|---|---|
| Sombra | 671 | 12,3% | 7,2 | 2,0 (1,4 a 2,7) | 1,3 a 1,7 (E13) |
| Nuvem | 772 | 46,1% | 1,2 | 0,2 | −0,3 a 0,1 (E16) |

**Patches sem sombra não contam.** São 304 dos 975. O BOA de sombra não existe neles, então a sombra falsa ali não custa nada: 12,6% dos
falsos positivos do OCM com entropia cruzada e 14,2% com Focal Tversky.

**Faixas de PA e UA por patch, como o CloudSEN12 publica (% dos patches acima de 0,9, média das seeds):**

| Modelo | BOA mediano | PA acima de 0,9 | UA acima de 0,9 |
|---|---|---|---|
| OCM, entropia cruzada → Focal Tversky | 89,8 → 91,5 | 25,8 → 40,8 | 47,3 → 31,6 |
| Swin, entropia cruzada → Focal Tversky | 89,2 → 91,9 | 21,0 → 42,2 | 43,1 → 24,4 |

**Conclusão:** a raridade explica a direção do efeito e, aproximadamente, o tamanho. O BOA não equilibra os dois erros numa classe rara.

**Ressalvas:**
- a conta supõe probabilidades calibradas e uma decisão entre duas classes; o viés medido fica abaixo do previsto;
- o teste em nuvem, onde a conta prevê quase nenhum efeito, está em E16;
- o CloudSEN12 também deixa de fora os patches sem sombra: a regra reproduz a Tabela 6 dele (`AUDIT.md`) e está no código dos autores (E20).

**Fontes:** `results/preco-do-boa-cloudsen12.csv` e `results/sombra-faixas-pa-ua.csv`.

### E16. O preço do BOA, testado em nuvem, por raridade e em modelos publicados

**Data:** 25/12/2026. Só inferência, com o notebook `boa_price_molab.py`. As previsões foram escritas no plano do artigo 1 antes de rodar.

**Conferência:** sem viés, as varreduras repetem as contagens já salvas. A maior diferença num patch é 0,04% dos pixels.

**1. Nuvem como controle (entropia cruzada, 13 bandas, média de 5 seeds; viés escolhido na validação, efeito no teste em pontos).**

| Classe | Viés previsto | Viés escolhido | BOA mediano | Precisão | F1 |
|---|---|---|---|---|---|
| Sombra (12,3% do patch mediano) | 2,0 | 1,3 a 1,7 | +3,7 a +4,2 | −17,5 a −20,6 | −3,9 a −5,4 |
| Nuvem (46,1%) | 0,2 | −0,3 a 0,1 | −0,06 a +0,07 | −0,3 a +1,5 | −0,1 a 0,0 |

**2. Viés por raridade.** Patches em cinco grupos iguais, da classe mais rara à mais comum; o melhor viés é lido nos próprios patches do
grupo, então mostra o que a métrica premia, não um resultado ajustado.
- Em nuvem, o melhor viés vai de +1,5 a +2,2 no grupo mais raro (8,7% do patch) a −1,4 a −1,6 no mais comum (89%), nas quatro redes.
- Em sombra ele também cai com a raridade, mas menos do que a conta prevê: no CloudSEN12+ de 2,2 a 2,7 para 1,4 a 1,6 (previsto: de 3,5
  para 1,0); no KappaSet de 1,5 a 2,0 para 0,7 a 1,0 (previsto: de 4,9 para 0,9).
- Portanto, a raridade explica a direção nos três casos. O tamanho ela só acerta bem em nuvem.

Figura: `results/vies-previsto-e-melhor.png`.

**3. OmniCloudMask 1.0 a 4.0, pesos publicados, sombra no teste.** O viés de maior BOA mediano na validação rende +4,5, +4,3, +3,5 e +4,0
pontos de BOA (1.0 a 4.0) e tira 22,8, 22,0, 16,7 e 20,8 de precisão. Figura: `results/omnicloudmask-vies-sombra.png`;
  junto das nossas redes, em `artigos/figuras/fig1.pdf`.

Entre uma versão e a seguinte mudam coisas diferentes (`MODEL_CHANGELOG.md` da biblioteca; D14 e D20):

| Passo | O que mudou | Precisão, na mesma revocação (80%) | BOA mediano, na mesma revocação | Precisão, como publicadas | BOA mediano, como publicadas |
|---|---|---|---|---|---|
| 2.0 − 1.0 | convnextv2_nano por edgenext_small e interpolação sorteada; mesmos dados (CloudSEN12 High) | +0,92 [0,03; 1,80] | −0,54 [−0,82; −0,08] | −1,13 [−1,99; −0,27] | +0,28 [−0,14; 0,82] |
| 3.0 − 2.0 | mesmas redes; mais dados (KappaSet, Planetary Computer, super-resolução, negativos difíceis) | **+3,01 [1,86; 4,10]** | +0,17 [−0,37; 0,53] | +1,80 [0,70; 2,82] | +0,88 [0,15; 1,16] |
| 4.0 − 3.0 | mesmas redes, em outra biblioteca; mais dados (scribble, 2k, OCM scribble) | −0,05 [−0,98; 1,03] | +0,27 [0,00; 0,76] | +1,05 [0,17; 2,10] | −0,14 [−0,55; 0,24] |
| 4.0 − 1.0 | tudo acima | +3,88 [2,76; 5,02] | −0,10 [−0,49; 0,47] | +1,72 [0,69; 2,80] | +1,02 [0,27; 1,35] |

- O passo mais claro é 3.0 − 2.0: mesmas redes, mais dados, 3 pontos a mais de precisão e nenhuma diferença de BOA que se possa afirmar.
- O salto de precisão já está na 3.0. Na mesma revocação, a 4.0 não acrescenta precisão. Portanto, o scribble e o 2k, que o changelog só
  atribui à 4.0, não explicam o salto.
- Nenhum passo isola uma causa: a receita de treino de cada versão só se conhece por cadernos próximos. Um deles, público, lista os mesmos dados da 4.0, mas
  não diz a que versão corresponde e usa outra biblioteca.

**4. O mesmo na troca de perda.** Relendo E13: na mesma revocação, a Focal Tversky no OCM tem 2,54 pontos a menos de precisão e +0,62
[0,18; 1,00] de BOA mediano. No KappaSet, −1,94 e +0,76 [0,46; 0,99].

**5. KappaSet sem os 154 produtos em quadrados da grade compartilhados.** As conclusões de E14 ficam. O viés do CloudSEN12+ leva o OCM de
90,7 a 92,1 de BOA mediano e o F1 de 66,3 a 57,4. A Focal Tversky perde 1,9 a 2,2 de F1. Um ponto muda: na mesma revocação, OCM − Swin
com entropia cruzada passa de +0,31 [−0,07; 0,69] para +0,48 [0,01; 0,93] de BOA por produto; em precisão continua inconclusivo (−0,91
[−2,22; 0,32]).

**Conclusão:** o BOA mediano erra nos dois sentidos em sombra. Ele paga por prever sombra demais e não mostra ganho de precisão na mesma
revocação.

**Ressalvas:**
- a 3.0 e a 4.0 podem ter treinado com patches próximos do teste. Conferido em E17: poucos coincidem, e o ganho de precisão fica sem eles;
- os modelos treinados aqui só têm as mesmas redes da 1.0. Nem com ela a comparação é controlada: a 1.0 lê R-G-NIR e usa a receita dos
  autores. Por isso nenhuma conclusão deste experimento subtrai um modelo nosso de uma versão publicada;
- cada versão publicada é um conjunto de pesos só, então o intervalo reamostra apenas as ROIs;
- a revocação igualada é a agregada; o BOA mediano lê a revocação de cada patch;
- por que o melhor viés de sombra varia menos que o previsto não foi testado.

**Fontes:** `results/boa-price-*.csv`; figura dos itens 3 e 4 em `results/boa-e-precisao-mesma-revocacao.png`.

### E17. O nosso teste divide lugar com os dados do OmniCloudMask 3.0 e 4.0?

**Data:** 26/12/2026. Só o índice dos conjuntos de dados e contagens já salvas; nenhum treino.

**Premissa:** a 3.0 e a 4.0 somaram dados de treino. Se parte deles vem dos lugares do nosso teste, o ganho de precisão de 3.0 − 2.0 (E16)
pode estar inflado.

**O que foi feito:** os 975 patches de teste foram comparados com o scribble e o 2k do CloudSEN12+ e com o KappaSet, por lugar no chão, por
imagem do satélite e por quadrado da grade do Sentinel-2. Depois as versões foram comparadas de novo sem os patches em comum.

| Fonte | Patches da fonte | Teste: mesmo lugar | Teste: mesma imagem | Teste: mesmo quadrado da grade |
|---|---|---|---|---|
| CloudSEN12+ 2k | 847 | 5 | 0 | 27 |
| CloudSEN12+ scribble | 10.000 | 0 | 12 | 111 |
| KappaSet | não contado | não dá para saber | 0 | 53 |

Diferenças em sombra na mesma revocação (80%), com intervalo de 95% por ROI:

| Patches de teste | Precisão, 3.0 − 2.0 | BOA mediano, 3.0 − 2.0 | Precisão, 4.0 − 3.0 |
|---|---|---|---|
| Todos (975) | +3,01 [1,86; 4,10] | +0,17 [−0,37; 0,53] | −0,05 [−0,98; 1,03] |
| Sem o mesmo lugar (970) | +3,02 [1,85; 4,21] | +0,17 [−0,37; 0,52] | −0,05 [−0,96; 1,01] |
| Também sem a mesma imagem (958) | +3,00 [1,82; 4,20] | +0,19 [−0,37; 0,52] | −0,06 [−0,99; 1,01] |
| Também sem o mesmo quadrado da grade (817) | +2,69 [1,43; 3,96] | +0,16 [−0,54; 0,42] | +0,04 [−1,05; 1,22] |

**Conclusão:** a previsão registrada antes de rodar se confirmou. Cinco patches de teste dividem lugar com o treino, e o ganho de precisão de
3.0 − 2.0 fica acima de zero em todos os cortes. O BOA mediano continua sem mostrar esse ganho.

**Ressalvas:**
- o quadrado da grade tem cerca de 110 km de lado: estar no mesmo não é estar no mesmo lugar. É o corte mais severo, não o mais correto;
- não foram conferidos os exemplos difíceis e o scribble próprios do OmniCloudMask, nem as outras fontes que ele cita: não estão no índice;
- o teste diz se o ganho depende dos patches em comum, não de onde ele vem.

**Fontes:** `results/training-overlap.csv` e `results/training-overlap-versions.csv`; notebook `double_epochs_molab.py`.

### E18. Intervalos e testes para os resultados centrais

**Data:** 27/12/2026. Só contas sobre contagens já salvas (teste do CloudSEN12+ e KappaSet); nenhum treino nem inferência.

**Premissa:** o ganho de BOA com a constante, o resultado principal do artigo 1, estava só com a média das seeds. Ele resiste à troca de
regiões e de seeds? E o que "não difere" quer dizer em cada comparação?

**O que foi feito:**
- intervalo de 95% com 10.000 reamostragens de ROIs (produtos, no KappaSet) e das 5 seeds. Com e sem a constante são as mesmas redes,
  então as duas pontas usam as mesmas seeds em cada sorteio. As versões publicadas são um modelo só: o intervalo delas cobre só as ROIs;
- teste por troca: 10.000 sorteios que trocam os dois modelos dentro de cada ROI, com correção de Holm em cada tabela. Ele não cobre a
  variação entre seeds;
- uma diferença conta como **sustentada** quando o intervalo não inclui 0 **e** o p corrigido fica abaixo de 0,05;
- "sem efeito" só é afirmado quando o intervalo inteiro cabe em ±1 ponto. Para nuvem, esse limite foi registrado em 25/12/2026, antes de
  rodar o E16; para as outras comparações, não;
- conferência: as contagens reproduzem as tabelas de E13, E14 e E16.

**1. O que a constante escolhida na validação muda no teste (pontos):**

| Classe e modelos | Modelo | BOA mediano | Precisão |
|---|---|---|---|
| Sombra | regnety | +4,02 [3,36; 4,70] | −19,71 [−20,82; −18,64] |
| Sombra | convnext | +3,89 [3,16; 4,65] | −19,60 [−22,16; −16,28] |
| Sombra | OCM | +3,68 [3,13; 4,26] | −17,48 [−19,10; −16,01] |
| Sombra | Swin | +4,23 [3,59; 4,89] | −20,59 [−22,18; −18,91] |
| Sombra, publicadas | OmniCloudMask 1.0 | +4,51 [3,62; 5,14] | −22,78 [−24,05; −21,53] |
| Sombra, publicadas | OmniCloudMask 2.0 | +4,28 [3,25; 4,80] | −22,04 [−23,28; −20,82] |
| Sombra, publicadas | OmniCloudMask 3.0 | +3,46 [2,95; 4,31] | −16,71 [−17,84; −15,61] |
| Sombra, publicadas | OmniCloudMask 4.0 | +4,00 [3,40; 4,93] | −20,76 [−21,91; −19,61] |
| Sombra, KappaSet | regnety | +0,93 [0,55; 1,37] | −18,59 [−19,33; −17,29] |
| Sombra, KappaSet | convnext | +1,69 [1,23; 2,31] | −17,51 [−19,43; −14,45] |
| Sombra, KappaSet | OCM | +1,47 [1,05; 1,83] | −16,61 [−17,82; −15,25] |
| Sombra, KappaSet | Swin | +1,34 [0,99; 1,76] | −19,38 [−20,52; −17,87] |
| Nuvem | regnety | −0,03 [−0,22; 0,18] | +1,53 [0,89; 2,17] |
| Nuvem | convnext | +0,07 [−0,11; 0,19] | −0,32 [−1,06; 0,46] |
| Nuvem | OCM | −0,04 [−0,21; 0,11] | +0,38 [−0,71; 1,20] |
| Nuvem | Swin | −0,06 [−0,20; 0,06] | +0,23 [−0,57; 1,00] |

Em sombra, as 12 linhas são sustentadas nas duas métricas (p de Holm 0,005). Em nuvem, o BOA mediano não muda, e os quatro intervalos cabem
em ±0,25 ponto.

**2. Ganho em sombra menos ganho em nuvem**, nas mesmas redes e ROIs: de +3,72 a +4,30 pontos de BOA mediano; o menor limite inferior é 3,07.

**3. Queda do melhor viés, dos patches em que a classe é mais rara para aqueles em que é mais comum:**

| Rede | Sombra, CloudSEN12+ | Sombra, KappaSet | Nuvem, CloudSEN12+ |
|---|---|---|---|
| regnety | +0,80 [0,02; 1,60] | +0,66 [−0,08; 1,00] | +2,94 [2,50; 3,70] |
| convnext | +1,14 [0,38; 1,98] | +1,02 [0,62; 1,68] | +3,78 [3,08; 4,50] |
| OCM | +0,82 [0,34; 1,70] | +0,94 [0,38; 1,32] | +3,44 [2,44; 3,80] |
| Swin | +0,88 [0,42; 1,80] | +0,98 [0,40; 1,42] | +3,48 [2,96; 4,22] |

**4. Na mesma revocação de sombra (pontos):**

| Comparação | Precisão | Sustentada? | BOA mediano | Sustentada? |
|---|---|---|---|---|
| OmniCloudMask 2.0 − 1.0 | +0,92 [0,07; 1,83] | não | −0,54 [−0,83; −0,06] | não |
| OmniCloudMask 3.0 − 2.0 | +3,01 [1,87; 4,11] | sim | +0,17 [−0,37; 0,52] | não |
| OmniCloudMask 4.0 − 3.0 | −0,05 [−0,96; 1,01] | não | +0,27 [−0,00; 0,75] | não |
| OCM − Swin | +1,02 [−0,20; 2,24] | não | −0,08 [−0,50; 0,41] | não |
| Focal Tversky − entropia cruzada, regnety | −0,86 [−2,21; 0,51] | não | +0,41 [0,04; 0,93] | sim |
| Focal Tversky − entropia cruzada, convnext | −1,96 [−3,06; −0,89] | sim | +0,29 [−0,09; 0,72] | não |
| Focal Tversky − entropia cruzada, OCM | −2,54 [−3,74; −1,28] | sim | +0,62 [0,19; 0,99] | sim |
| Focal Tversky − entropia cruzada, Swin | −1,17 [−2,83; 0,41] | não | +0,41 [−0,08; 0,85] | não |
| OCM − Swin, KappaSet | −0,39 [−1,87; 0,93] | não | −0,09 [−0,33; 0,22] | não |
| Focal Tversky − entropia cruzada, regnety, KappaSet | +0,78 [−0,34; 1,88] | não | +0,30 [0,16; 0,46] | sim |
| Focal Tversky − entropia cruzada, convnext, KappaSet | −1,73 [−3,02; −0,29] | sim | +0,60 [0,33; 0,88] | sim |
| Focal Tversky − entropia cruzada, OCM, KappaSet | −1,94 [−3,22; −0,75] | sim | +0,76 [0,46; 0,98] | sim |
| Focal Tversky − entropia cruzada, Swin, KappaSet | −0,85 [−2,44; 0,81] | não | +0,38 [0,09; 0,66] | sim |

**Conclusão:**
- os três resultados centrais do artigo se sustentam. No KappaSet o ganho de BOA é menor (0,9 a 1,7 ponto), e a precisão cai tanto quanto;
- o OmniCloudMask 3.0 é mais preciso que o 2.0, e o BOA mediano deles difere em menos de 1 ponto;
- no OCM, a Focal Tversky tem menos precisão e mais BOA mediano nos dois conjuntos.

**O que não se sustenta, e o artigo não deve afirmar:**
- que o OmniCloudMask 2.0 é mais preciso que o 1.0 na mesma revocação;
- que a Focal Tversky muda a precisão da regnety ou do Swin;
- que o melhor viés cai com a frequência da classe na regnety, no KappaSet. No CloudSEN12+ ela passa por pouco.

**Ressalvas:**
- o p sozinho engana: sem as seeds, a precisão de OCM − Swin teria p de 0,005 antes da correção, e o intervalo com as seeds inclui 0;
- 5 seeds tendem a subestimar a variação entre treinos;
- as linhas sobre a Focal Tversky valem para 30 épocas (E19);
- a constante escolhida e os grupos de raridade ficam fixos na reamostragem;
- os intervalos de E13, E14 e E16 usam 2.000 reamostragens. Refeitos aqui com 10.000, os limites mudam no máximo 0,11 ponto;
- a concordância entre métricas (τ, E12 e E14) compara só 8 modelos e segue como descrição, sem teste.

**Fontes:** `results/significance-*.csv`; código em `src/cloudband/pipelines/significance.py`; tabelas também em `boa_price_molab.py`.

### E19. O dobro de épocas muda as conclusões?

**Data:** treinos em 26 e 27/12/2026; leitura em 27/12/2026.

**Premissa:** a melhor época ficou no fim do orçamento em muitos treinos de 30 épocas. Se as redes estavam subtreinadas, as conclusões do
artigo 1 podem depender do orçamento.

**O que foi feito:** regnety, convnext e Swin com cada perda, seed 0, 30 + 30 épocas no lugar de 15 + 15. LR, dados, aumentos e versões do
fastai e do torch iguais aos dos treinos de 30 épocas. Comparação com a seed 0 de 30 épocas. As previsões foram registradas em 26/12/2026,
antes de rodar.

**1. Constante e redes (pontos; teste do CloudSEN12+, sombra):**

| Conclusão | 30 épocas | 60 épocas |
|---|---|---|
| OCM: BOA mediano ganho com a constante | +3,74 | +3,50 |
| OCM: precisão perdida com a constante | −16,90 | −15,94 |
| Swin: BOA mediano ganho com a constante | +3,84 | +3,01 |
| OCM − Swin, entropia cruzada, mesma revocação: BOA por ROI | −0,47 [−0,94; 0,03] | −0,30 [−0,70; 0,15] |
| OCM − Swin, Focal Tversky, como treinados: BOA por ROI | −1,31 [−1,84; −0,78] | +0,04 [−0,49; 0,54] |
| Mudança de OCM − Swin com a perda, como treinados: BOA por ROI | −1,29 [−1,97; −0,66] | +0,45 [−0,17; 1,03] |

**2. Focal Tversky − entropia cruzada, na mesma revocação:**

| Rede | Precisão, 30 épocas | Precisão, 60 épocas | BOA mediano, 30 épocas | BOA mediano, 60 épocas |
|---|---|---|---|---|
| regnety | −1,03 [−1,93; −0,17] | −0,36 [−1,07; 0,40] | +0,00 [−0,34; 0,34] | +0,47 [0,16; 0,93] |
| convnext | −2,85 [−4,06; −1,72] | +1,20 [0,03; 2,45] | +0,25 [−0,22; 0,73] | +0,65 [0,27; 0,97] |
| OCM | −3,03 [−3,99; −2,08] | −0,93 [−1,88; 0,08] | +0,25 [−0,18; 0,72] | +1,03 [0,63; 1,37] |
| Swin | −0,69 [−1,61; 0,24] | +0,60 [−0,13; 1,37] | −0,08 [−0,48; 0,15] | +0,02 [−0,33; 0,38] |

**3. F1 em sombra, de 30 para 60 épocas, sem constante:**

| Rede | Entropia cruzada | Focal Tversky |
|---|---|---|
| regnety | 78,76 → 79,74 | 77,65 → 79,56 |
| convnext | 78,51 → 78,27 | 76,88 → 79,15 |
| OCM | 79,72 → 80,08 | 77,94 → 80,08 |
| Swin | 79,90 → 80,25 | 79,17 → 80,43 |

**As previsões:**

| Previsão | Resultado |
|---|---|
| A constante ainda rende mais de 2 pontos de BOA mediano no OCM com entropia cruzada, e tira precisão | Confirmada |
| No OCM e na mesma revocação, a Focal Tversky não ganha precisão | Confirmada, mas a perda encolhe e o intervalo passa a incluir 0 |
| Na mesma revocação, OCM − Swin em BOA por ROI fica abaixo de 1 ponto | Confirmada |

**Conclusão:**
- o que sustenta a contribuição do artigo não depende do orçamento: a constante rende BOA e custa precisão, e OCM e Swin não se distinguem
  em BOA por ROI nem em precisão na mesma revocação;
- a Focal Tversky estava subtreinada com 30 épocas: com 60, o F1 dela sobe nas quatro redes e alcança o da entropia cruzada no OCM;
- por isso, as conclusões de E11, E12, E13 e E18 sobre a **perda** valem para o orçamento de 30 épocas. Não se repetem aqui: a perda de
  precisão da Focal Tversky no OCM e na convnext, e a troca de ranking OCM × Swin quando a perda muda;
- o BOA mediano segue mostrando um ganho que a precisão não acompanha: no OCM, +1,03 [0,63; 1,37] de BOA e −0,93 [−1,88; 0,08] de precisão.

**Ressalvas:**
- uma seed: os intervalos cobrem só a variação entre ROIs. Isso mostra que a conclusão sobre a perda é frágil, não qual é a certa;
- na convnext, o ganho de precisão da Focal Tversky com 60 épocas passa por pouco, e ali a revocação dela também ficou 1,1 ponto maior;
- com 60 épocas a época guardada foi: entropia cruzada, regnety 60, convnext 47, Swin 35; Focal Tversky, regnety 60, convnext 56, Swin 57.
  A regnety ainda pode ganhar com mais épocas;
- a diferença de F1 entre 30 e 60 épocas não tem intervalo;
- em BOA mediano, OCM − Swin na mesma revocação fica em −0,40 [−0,79; −0,04] com 60 épocas (−0,43 [−0,87; −0,01] com 30), a favor do
  Swin. Com 5 seeds e 30 épocas o intervalo inclui 0 (E18);
- o LR foi buscado com o proxy de 5 + 5 épocas e não foi refeito.

**Decisão (27/12/2026):** o artigo limita a afirmação sobre a perda a 30 épocas e mostra o resultado de 60 como teste de sensibilidade. As
outras 4 seeds não serão treinadas.

**Fontes:** `results/double-epochs-*.csv`, figura `results/convergencia-60-epocas.png`; notebook `double_epochs_molab.py`.

---

### E20. E se os patches sem sombra contassem?

**Data:** 28/12/2026. Só contas sobre contagens já salvas; nenhum treino nem inferência.

**Premissa:** 304 dos 975 patches de teste não têm sombra (31,2%), e nós os deixamos fora do BOA de sombra. O ganho com a constante depende
dessa escolha?

**O que foi feito:** as contas de E18 repetidas com três outras formas de contar um patch sem a classe:
- **(a)** o BOA dele é só a revocação do resto;
- **(b)** a revocação que falta vale 100, como a opção `zero_division=1` no tutorial do CloudSEN12;
- **(c)** ela vale 0.

A constante é escolhida de novo na validação em cada forma. As previsões foram registradas no plano do artigo 1 antes de rodar.
Conferência: um cálculo à parte, sem o código do repositório, dá os mesmos ganhos.

**0. O que o CloudSEN12 faz: deixa de fora, como nós.** O texto do artigo ([Aybar 2022](https://doi.org/10.1038/s41597-022-01878-2), lido no PubMed Central)
só diz que PA e UA viram NaN nos patches sem nuvem, e que o BOA é a mediana de todos; não fala de sombra. O código responde. No repositório
[`cloudsen12/figures`](https://github.com/cloudsen12/figures) (`figure10/utils.R`), o BOA é a média das duas revocações, sai vazio quando o patch não tem
a classe, e a tabela usa `median(na.omit(...))`. Com os valores por patch publicados lá, 299 dos 975 patches ficam sem BOA de sombra, e os 24
números de BOA e de PA da Tabela 6b batem. O `AUDIT.md` já trazia essa conferência para as 22 linhas da Tabela 6. Portanto **a nossa forma é a oficial**, e (a), (b) e
(c) são testes de sensibilidade.

**1. BOA mediano de sombra que a constante rende (menor e maior modelo de cada linha, pontos):**

| Conjunto e modelos | Fora (nossa forma) | (a) | (b) | (c) |
|---|---|---|---|---|
| CloudSEN12+, as nossas 4 redes | +3,68 a +4,23 | +1,70 a +2,32 | +1,88 a +2,36 | +5,94 a +6,73 |
| CloudSEN12+, OmniCloudMask 1.0 a 4.0 | +3,46 a +4,51 | +1,79 a +2,25 | +1,75 a +2,32 | +6,79 a +7,63 |
| KappaSet, as nossas 4 redes | +0,93 a +1,69 | **−1,52 a −0,32** | **−0,86 a −0,42** | não se interpreta |
| Nuvem, CloudSEN12+ (controle) | −0,06 a +0,07 | −0,03 a +0,07 | 0,00 a +0,07 | −0,11 a +0,04 |

- **CloudSEN12+:** o ganho se sustenta nos 8 modelos e nas quatro formas. O menor limite inferior é 1,23. A precisão cai de 13 a 24 pontos.
- **KappaSet:** o ganho só existe na nossa forma. Em (a) e (b) ele vira perda, sustentada em 3 das 4 redes (na convnext o intervalo inclui 0). Explicação
  provável: 45% dos blocos não têm sombra, e neles a constante só pode piorar (sombra falsa média de 3,2% para 7,4% dos pixels,
  OCM, seed 0). Em (c), quase metade dos blocos fica com no máximo 50 de BOA, a mediana cai na borda desse grupo e o intervalo vai de 0 a mais de 15 pontos.
- **Nuvem:** nada muda. Os intervalos cabem em ±0,6 ponto.

**2. O mesmo modelo, sem constante, muda de nota conforme a forma (BOA mediano de sombra, CloudSEN12+):**

| Modelo | Fora | (a) | (b) | (c) |
|---|---|---|---|---|
| OCM, treinado aqui | 89,8 | 93,2 | 93,3 | 84,0 |
| Swin | 89,2 | 92,6 | 92,7 | 83,4 |
| OmniCloudMask 1.0 | 89,3 | 93,0 | 93,1 | 83,1 |
| OmniCloudMask 2.0 | 89,6 | 93,4 | 93,6 | 84,1 |
| OmniCloudMask 3.0 | 90,5 | 93,6 | 93,7 | 83,3 |
| OmniCloudMask 4.0 | 90,3 | 93,6 | 93,6 | 84,1 |

A diferença entre formas é de 9,3 a 10,4 pontos por modelo; entre o melhor e o pior dos 8 modelos, na nossa forma, é de 1,4. A 3.0 é a primeira
das quatro versões em três formas e a terceira em (c).

**3. Na mesma revocação (BOA mediano; a precisão não depende da forma):**

| Comparação | Precisão | Fora | (a) | (b) | (c) |
|---|---|---|---|---|---|
| OmniCloudMask 3.0 − 2.0 | **+3,01** | +0,17 [−0,37; 0,52] | +0,14 [−0,20; 0,35] | 0,00 [−0,29; 0,27] | **−1,27 [−2,19; −0,40]** |
| Focal Tversky − entropia cruzada, OCM | **−2,54** | **+0,62 [0,19; 0,99]** | **+0,74 [0,49; 0,96]** | **+0,67 [0,41; 0,90]** | −0,35 [−1,47; 0,56] |

Nenhuma forma mostra o ganho de precisão da 3.0; em (c) o BOA mediano aponta para o lado errado. Em negrito, o que é sustentado (E18).

**Previsões:**
- ganho menor em (a) e (b), com intervalo acima de 0: **confirmada no CloudSEN12+, errada no KappaSet**, onde o sinal inverte;
- ganho maior em (c): confirmada no CloudSEN12+;
- nuvem dentro de ±1 ponto: confirmada;
- 3.0 − 2.0 abaixo de 1 ponto nas três formas: **errada em (c)**, onde a 3.0 fica 1,27 ponto abaixo.

**Conclusão:** no CloudSEN12+, a constante rende BOA em qualquer forma de contar, mas o tamanho vai de 1,7 a 7,6 pontos. No KappaSet, o ganho depende da
forma, e aparece na oficial. A forma, sozinha, muda a nota de um modelo mais que qualquer troca de rede testada.

**O que o artigo não deve afirmar:**
- que o KappaSet confirma o ganho sem dizer que ele vale só com os blocos sem sombra de fora;
- que o CloudSEN12 não define como conta esses patches. O texto não diz para sombra, mas o código define.

**Ressalvas:**
- a forma oficial foi conferida no CloudSEN12 original (299 patches sem sombra); aqui usamos os rótulos do CloudSEN12+ (304);
- a constante do KappaSet é a escolhida no CloudSEN12+, onde há menos patches sem sombra. Escolhida no próprio KappaSet, ela seria outra;
- 2 blocos do KappaSet não têm nenhum pixel anotado e ficam fora em todas as formas.

**Fontes:** `results/absent-class-gain.csv`, `results/absent-class-equal-recall.csv` e `results/cloudsen12-official-shadow-boa.csv`; código em `significance.table_gain` e `table_equal_recall`, com `absent`.

### E21. Quanto custa cada rede

**Data:** 28/12/2026. Sem treino e sem dados: pesos sorteados, que não mudam o custo.

**Como foi medido:** entrada de 13 bandas e 509 × 509 pixels, lote de 1. Tempo em CPU, com 2 threads de um Intel Xeon a 2,30 GHz e PyTorch 2.15; mediana de
12 passadas, com as redes revezando. As operações são multiplicações com soma (MACs) de convoluções e produtos de matrizes, com a atenção do Swin incluída.

| Rede | Parâmetros (milhões) | Operações (G MACs) | Segundos por patch em CPU (mais rápido a mais lento) |
|---|---|---|---|
| U-Net + regnety_004 | 18,1 | 69,3 | 1,31 (1,09 a 1,56) |
| U-Net + convnextv2_nano | 32,6 | 247,5 | 3,70 (2,99 a 4,49) |
| OCM (as duas) | 50,7 | 316,8 | 5,05 (4,00 a 7,74) |
| Swin-T + UPerNet | 59,0 | 235,9 | 2,08 (1,80 a 3,74) |

**Conclusão:** na mesma revocação, OCM e Swin separam sombra de forma parecida (E13), e o Swin é 2,4 vezes mais rápido em CPU.

**Ressalvas:**
- a velocidade em GPU não foi medida, e a ordem pode mudar;
- a máquina é compartilhada, por isso a faixa de tempo é larga;
- o ensemble roda as duas redes em sequência.

**Frequência das classes,** contada no teste do CloudSEN12+: sombra tem 9,6% dos pixels anotados e falta em 304 dos 975 patches; nuvem tem 37,6% e falta em 199.

**Fonte:** `results/network-cost.csv`.

### E22. O que a constante de sombra faz com a máscara final

**Data:** 29/12/2026.

**Pergunta:** a constante que sobe o BOA mediano de sombra melhora a máscara que o usuário aplica, em que nuvem e sombra saem juntas? É o experimento
válido/inválido do CloudSEN12.

**Já visto antes da previsão:** no teste do CloudSEN12+, o BOA mediano da máscara final cai nos oito modelos (1,0 a 2,7 pontos).

**Previsão registrada em 29/12/2026, antes de rodar no KappaSet** `[SUGESTÃO DE IA]`: com a mesma constante, escolhida na validação do CloudSEN12+, o
BOA mediano da máscara final cai nas quatro redes. **Confirmada.**

**O que foi feito:** só contas sobre contagens salvas. A constante é a de E18, escolhida pelo BOA mediano de sombra na validação. Intervalo de 95% por ROIs (produtos
no KappaSet) e seeds; teste por troca dentro da ROI, com Holm em cada tabela. As contagens do KappaSet reproduzem as de E14.

**1. Uma coluna sobe e a outra cai (BOA mediano, em pontos):**

| Modelo | Sombra | Máscara nuvem + sombra | Pixel limpo que a máscara retira (%) | Nuvem e sombra que ela deixa passar (%) |
|---|---|---|---|---|
| OCM | +3,68 | −1,03 [−1,80; −0,37] | 4,7 → 7,0 | 7,2 → 5,2 |
| regnety | +4,02 | −1,36 [−2,19; −0,83] | 5,4 → 8,2 | 7,0 → 4,9 |
| convnext | +3,89 | −1,34 [−2,22; −0,69] | 5,0 → 7,7 | 7,9 → 5,7 |
| Swin | +4,23 | −1,71 [−2,43; −0,92] | 5,2 → 8,0 | 7,2 → 5,1 |
| OmniCloudMask 1.0 | +4,51 | −2,72 [−3,63; −1,50] | 6,1 → 9,6 | 6,3 → 4,2 |
| OmniCloudMask 2.0 | +4,28 | −2,33 [−3,24; −1,19] | 6,7 → 10,0 | 5,9 → 4,0 |
| OmniCloudMask 3.0 | +3,46 | −1,05 [−1,72; −0,34] | 5,2 → 7,3 | 6,5 → 4,9 |
| OmniCloudMask 4.0 | +4,00 | −1,69 [−2,22; −1,09] | 4,5 → 7,4 | 6,8 → 4,8 |
| KappaSet, OCM | +1,47 | −2,50 [−3,47; −1,71] | 10,3 → 13,5 | 10,7 → 8,8 |
| KappaSet, regnety | +0,93 | −3,41 [−4,25; −2,66] | 14,2 → 18,1 | 9,5 → 7,4 |
| KappaSet, convnext | +1,69 | −2,62 [−3,52; −1,74] | 9,2 → 12,3 | 11,9 → 9,8 |
| KappaSet, Swin | +1,34 | −2,93 [−3,86; −2,16] | 10,3 → 13,7 | 10,9 → 8,9 |

- As 12 quedas da máscara são sustentadas (E18), e valem nas quatro formas de contar os patches sem uma das classes (E20): a menor é −0,47 e a maior, −6,55.
  O ganho em sombra não tem essa robustez no KappaSet.
- Para cada pixel contaminado a mais que a máscara retira, ela retira 1,3 a 1,9 pixel limpo no CloudSEN12+ e 0,9 a 1,2 no KappaSet.

**2. O F1 da máscara não acompanha a queda do BOA.** No CloudSEN12+ ele cai pouco, 0,16 a 0,64, sem ser sustentado no OCM e na convnext. No KappaSet fica
igual ou sobe até 0,26. Portanto a constante é uma troca entre pixel limpo e contaminação, e não uma máscara pior em qualquer critério.

**3. Parte do ganho em sombra é legítima.** Como treinados, os oito modelos preveem sombra de menos (0,89 a 0,95 da área anotada). A constante de maior F1
na validação (0,1 a 0,3) rende 0,55 a 1,59 de BOA mediano, 14% a 35% do ganho, sem perder F1, e leva a área a 0,97 a 1,00. A constante que o BOA escolhe leva a área a 1,34 a 1,53.
Lida no teste, uma constante de 0,5 já dá 2,0 a 2,4 pontos em sombra e tira no máximo 0,22 da máscara.

**4. O que um ganho de precisão vale em BOA.** Na mesma revocação, o BOA de todos os pixels só muda por metade da queda de falsos positivos. Com 9,6% de sombra e 80% de
revocação, passar de 79 a 82 de precisão vale 0,20; em nuvem (37,6%) valeria 1,12. Com a revocação igualada de forma exata no teste:

| Comparação, 80% de revocação | Precisão | BOA de todos os pixels | BOA mediano |
|---|---|---|---|
| OmniCloudMask 3.0 − 2.0 | +3,32 [1,60; 5,28] | +0,22 [0,10; 0,36] | +0,04 [−0,66; 0,59] |
| OmniCloudMask 4.0 − 1.0 | +4,46 [2,88; 6,23] | +0,29 [0,18; 0,42] | −0,20 [−0,73; 0,39] |
| OmniCloudMask 4.0 − 3.0 | +0,82 [−0,20; 1,83] | +0,05 [−0,01; 0,12] | −0,09 [−0,39; 0,42] |
| OmniCloudMask 2.0 − 1.0 | +0,32 [−1,06; 1,62] | +0,02 [−0,07; 0,11] | −0,16 [−0,61; 0,26] |
| OCM − Swin | +0,72 [−0,75; 2,15] | +0,05 [−0,05; 0,15] | +0,08 [−0,47; 0,59] |

De 70% a 90% de revocação, a 3.0 tem 2,4 a 3,5 pontos a mais de precisão que a 2.0, com intervalos acima de 0, e o BOA mediano tem intervalos que incluem 0.

**5. A teoria acerta a constante quando se somam os pixels.** ln((1 − π)/π) dá 2,24 em sombra; medido, 2,0 a 2,4 nos oito modelos. Em nuvem, 0,51 contra 0,3 a 0,5. O desvio de
E16 é do BOA por patch e da mediana.

**6. A ordem dos modelos é frágil.** Como treinados, os oito cabem em 1,4 ponto de BOA mediano em sombra. Uma constante de 0,1 a 0,4 em um só deles o põe acima do líder.

**Conclusão:** a coluna de sombra, lida sozinha, não diz se a máscara ficou melhor. A mesma mudança, sem treino, sobe essa coluna e derruba a de válido/inválido no mesmo benchmark.

**Corrige:**
- **E13 e E16, "a métrica não mostra ganho de precisão":** ela mostra, mas comprimido. Como publicado, o BOA mediano separa a 3.0 da 2.0 (+0,88 [0,15; 1,16]).
- **E16, "4.0 − 3.0 = −0,05" e "2.0 − 1.0 = +0,92":** ali a revocação foi igualada na validação, e sobrou até 0,9 ponto no teste. Os valores exatos estão na tabela acima.
- **E13, Focal Tversky:** o BOA maior na mesma revocação só aparece na mediana. Por ROI é −0,32 [−0,84; 0,16], e por produto no KappaSet, −0,22 [−0,57; 0,11].
- **E15 e E16, "a raridade é a causa":** com a mesma fração (~26%), sombra pede uma constante de 1,4 a 1,6 e nuvem, de 0,8 a 1,0. A raridade é parte da causa.

**Ressalvas:**
- a máscara usa a mesma métrica que o artigo critica. O argumento é que duas colunas da mesma tabela se contradizem, e não que uma delas esteja certa;
- a revocação exata usa os rótulos do teste, só para comparar modelos;
- a escolha da constante na validação não entra nos intervalos;
- nuvem fina e espessa estão somadas nas contagens.

**Fontes:** `results/final-mask.csv`, `final-mask-absent-class.csv`, `clear-pixel-cost.csv`, `shadow-gain-split.csv`, `exact-recall.csv`, `bias-to-lead.csv`, `pooled-optimum.csv` e
`bias-curves-final-mask.csv`; código em `pipelines/final_mask.py`; figuras `artigos/figuras/fig1.pdf` e `figs5.pdf`.

---

### E23. Para quem a constante vale a pena: a curva de custo

**Data:** 30/12/2026.

**Pergunta:** quantos pixels limpos vale um pixel contaminado que passa? Para cada resposta, qual constante de sombra é a melhor na máscara final?

**A conta:** seja k o número de pixels limpos que se aceita perder para tirar um pixel contaminado a mais. O custo da máscara é k × (contaminados que passam) + (limpos retirados).
Com probabilidades calibradas, a melhor constante é ln k, porque um pixel vira sombra quando a chance de sombra passa de 1/k da chance de céu limpo. O BOA de uma classe
de fração π equivale a k = (1 − π)/π. São dois preços diferentes na mesma tabela: cerca de 9 na coluna de sombra (π = 9,6%) e perto de 1 na de válido/inválido.

**Já visto antes da previsão (E22):** em média, a constante que o BOA de sombra escolhe tira 1,3 a 1,9 pixel limpo por pixel contaminado no CloudSEN12+ e 0,9 a 1,2 no KappaSet.
Portanto, abaixo desse k ela perde de não somar nada, e acima ganha.

**Previsões registradas em 30/12/2026, antes de rodar** `[SUGESTÃO DE IA]` (o que deu está abaixo):
1. nos oito modelos, a constante de menor custo na validação fica a até 0,5 de ln k, para k = 2, 3, 5 e 10;
2. a constante que o BOA de sombra escolhe só é a de menor custo para k entre 5 e 13;
3. para k = 2 e k = 3, uma constante menor que a do BOA custa menos no teste, com o intervalo da diferença longe de 0, nos oito modelos.

**O que foi feito:** só contas sobre as contagens salvas. As constantes vão de −4 a 4; as escolhas são feitas na validação do CloudSEN12+ e lidas no teste e no KappaSet. Intervalo de 95% por
ROIs (produtos) e seeds; teste por troca dentro da ROI, com Holm na tabela inteira.

**O que deu nas previsões:**

| Previsão | Resultado |
|---|---|
| 1. A melhor constante fica a até 0,5 de ln k | **Só em k = 2.** Em k = 3 a convnext (2,0 contra 1,1) e o Swin (1,7) já passam. Em k = 5 todas menos uma pedem 2,3 a 3,5, contra 1,6, e em k = 10 quase todas batem no limite testado, 4. Os modelos são confiantes demais em céu limpo onde há sombra |
| 2. A constante do BOA só é a melhor para k entre 5 e 13 | **Falhou.** Ela é a melhor para k entre 2,1 e 3,5 |
| 3. Em k = 2 e 3, uma constante menor custa menos | **Falhou.** As duas custam praticamente o mesmo: a diferença só é sustentada em 2 dos 16 casos, e nunca passa de 0,18 pixel limpo por 100 pixels |

**1. A partir de que preço a constante ganha de não somar nada, e em que preço ela é a melhor:**

| Modelo | Ganha acima de k = | É a melhor em k = |
|---|---|---|
| OCM | 1,30 [1,11; 1,52] | 2,4 [2,0; 2,7] |
| regnety | 1,49 [1,30; 1,72] | 2,6 [2,2; 3,2] |
| convnext | 1,34 [1,13; 1,55] | 2,2 [2,0; 2,6] |
| Swin | 1,43 [1,23; 1,66] | 2,6 [2,1; 3,2] |
| OmniCloudMask 1.0 | 1,81 [1,58; 2,09] | 3,4 [2,7; 3,9] |
| OmniCloudMask 2.0 | 1,88 [1,60; 2,19] | 3,5 [2,9; 4,3] |
| OmniCloudMask 3.0 | 1,44 [1,22; 1,70] | 2,1 [1,8; 2,5] |
| OmniCloudMask 4.0 | 1,60 [1,38; 1,84] | 2,7 [2,4; 3,4] |
| KappaSet, quatro redes | 0,93 a 1,19 | 1,2 a 1,7 |

**2. O tamanho.** No CloudSEN12+, com k = 2, não somar nada custa 4% a 8% mais que o menor custo possível, e a constante do BOA, no máximo 2,6%. Com k = 3, 10% a 16% contra no máximo 1,6%.
Com k = 1 a ordem se inverte: a constante custa 6% a 13% mais que o menor custo possível, e não somar nada, menos de 1%.

**3. Por que as duas colunas discordam.** Cada uma cobra um preço. O BOA de válido/inválido equivale a k = 1,12 (no KappaSet, 0,63), e nesse preço o melhor é não somar quase nada. Abaixo do ponto em que a
constante passa a valer a pena, a nota da máscara tem de cair. A coluna de sombra cobra (1 − π)/π = 9,4 sombras falsas por sombra achada, mas conta outra coisa: 51% a 55% dos pixels que viram sombra já
tinham saído da máscara como nuvem. Para a máscara eles não mudam nada. Por isso 2,2 a 2,7 sombras falsas por sombra achada viram só 1,3 a 1,9 pixel limpo por pixel contaminado.

**Conclusão:** a constante não é um truque ruim. Para quem aceita perder 2 a 3 pixels limpos por pixel contaminado, ela é quase a melhor escolha. O problema é o preço ficar escondido: duas colunas
da mesma tabela usam preços diferentes, e nenhuma diz qual.

**Muda em E22:** a leitura "a constante piora a nota da máscara" continua certa, mas não serve de argumento contra a constante. O preço de cada usuário decide.

**Ressalvas:**
- o preço é por pixel e igual para nuvem e sombra. Numa série temporal, o custo real depende de quantas datas limpas sobram, e isso não foi medido;
- acima de k ≈ 6, a melhor constante bate no limite testado, então o menor custo possível está superestimado;
- a constante só mexe em sombra. Mexer também na de nuvem poderia baixar mais o custo.

**De onde vem o método:** a curva de custo é de [Drummond e Holte 2006](https://doi.org/10.1007/s10994-006-8199-5), e o preço embutido na acurácia balanceada, de
[Smits 2010](https://doi.org/10.1186/1471-2288-10-89).

**Fontes:** `results/cost-curve.csv`, `cost-curve-prices.csv`, `cost-by-price.csv` e `cost-curve-added-shadow.csv`; código em `pipelines/cost_curve.py`; figura `artigos/figuras/fig4.pdf`.

---

### E24. A constante em cenas reais

**Data:** 30/12/2026.

**Pergunta:** como fica, na imagem, a troca que E22 e E23 medem em números?

**Regra de escolha das cenas, escrita em 30/12/2026, antes de olhar qualquer imagem ou de separar os patches em grupos** `[SUGESTÃO DE IA]`:
1. **Quem concorre:** os patches de teste do CloudSEN12+ em que as duas notas existem (têm sombra, céu limpo e algo além de cada um).
2. **O que se mede em cada patch:** a mudança do BOA de sombra e a do BOA da máscara (nuvem e sombra juntas) com a constante de E22, em média nos oito modelos. Primeiro a média das seeds, depois a dos modelos.
3. **Grupos:** pelo sinal das duas mudanças: sombra sobe e máscara cai; as duas sobem; as duas caem; sombra cai e máscara sobe. Mudança igual a zero fica fora dos grupos e é contada.
4. **Quais grupos aparecem:** todos os que têm pelo menos 5% dos patches concorrentes. A figura informa a fração de cada um.
5. **A cena de cada grupo:** a mais típica, isto é, a de menor soma das distâncias às medianas do grupo, em quatro medidas: as duas mudanças, a fração de sombra e a de céu limpo. Cada distância é dividida
   pela distância interquartil do grupo. Empate: o primeiro identificador em ordem alfabética.
6. **Sem troca por gosto.** Uma cena só é trocada pela seguinte da lista se a imagem não puder ser lida ou se a região (ROI) já estiver na figura, e a troca é anotada aqui.
7. **Modelos:** o ensemble OCM, seed 0, no texto principal; o OmniCloudMask 4.0, nas mesmas cenas, no material complementar. Cada um com a sua constante, escolhida na validação.

**Previsão:** o grupo em que a sombra sobe e a máscara cai é o mais comum. **Confirmada.**

**O que a regra deu** (30/12/2026, sobre as contagens salvas, sem ver imagem): 608 patches concorrem.

| Grupo | Patches | Sombra, mudança mediana | Máscara, mudança mediana | Céu limpo, mediana | Cena escolhida |
|---|---|---|---|---|---|
| Sombra sobe, máscara cai | 339 (55,8%) | +3,6 | −2,3 | 27% | `ROI_00085__20190623T182921_20190623T183717_T11TPJ` |
| As duas sobem | 192 (31,6%) | +6,5 | +1,4 | 78% | `ROI_00106__20200304T152639_20200304T153356_T18LTN` |
| As duas caem | 76 (12,5%) | −1,4 | −5,0 | 29% | `ROI_07063__20191108T075131_20191108T081042_T35JNK` |
| Sombra cai, máscara sobe | 1 (0,2%) | | | | não aparece |

As duas notas sobem juntas onde há muito céu limpo, e discordam onde há pouco. É o que E23 leva a esperar: com pouco céu limpo, cada pixel limpo perdido pesa mais no BOA da máscara. Essa leitura
foi feita depois de ver os números.

**O que as cenas mostram** (inferência em [`scenes_molab.py`](../notebooks/05_l1c13_training/scenes_molab.py), 30/12/2026). Os 12 mapas batem pixel a pixel com as contagens salvas (diferença 0), e nenhuma cena precisou ser trocada.
BOA do patch, em %; perdido e recuperado, em % do patch:

| Cena | Modelo | Sombra | Máscara | Limpo perdido | Recuperado | Já fora como nuvem |
|---|---|---|---|---|---|---|
| a, sombra sobe e máscara cai | OCM, seed 0 | 91,7 → 94,0 | 94,0 → 91,6 | 1,6 | 0,7 | 2,6 |
| | OmniCloudMask 4.0 | 89,5 → 94,1 | 94,2 → 91,4 | 1,9 | 1,0 | 3,4 |
| b, as duas sobem | OCM, seed 0 | 88,7 → 93,9 | 88,8 → 90,6 | 1,1 | 1,2 | 0,7 |
| | OmniCloudMask 4.0 | 85,5 → 92,5 | 89,0 → 90,9 | 1,2 | 1,3 | 1,1 |
| c, as duas caem | OCM, seed 0 | 88,7 → 88,6 | 90,5 → 87,4 | 2,5 | 1,9 | 5,7 |
| | OmniCloudMask 4.0 | 88,9 → 89,1 | 92,1 → 88,4 | 2,9 | 2,2 | 5,7 |

O grupo é o da média dos oito modelos. Na cena c, a nota de sombra do OmniCloudMask 4.0 sobe 0,3 em vez de cair; a legenda diz isso.

**Achado depois de ver as imagens, em três cenas só:** a constante alarga as bordas, em vez de inventar manchas novas. Do pixel limpo perdido, 33% (OCM) e 39% (4.0) está a até 2 pixels (20 m) da borda da máscara no rótulo, e 69%
e 79% a até 5 pixels. Do pixel limpo em geral, são 7% e 18%. Como a borda da sombra é a parte mais incerta do rótulo, uma parte da troca pode estar onde o próprio rótulo é duvidoso. As contagens salvas não têm a posição
dos pixels, então medir isso no teste inteiro exige inferência nova.

**Corrigido por E25:** isso não vale para o teste inteiro. Lá, só 19% a 23% do pixel limpo perdido está a até 20 m de uma borda, e 56% a 63% está a mais de 50 m.

**Fontes:** `results/scene-changes.csv` (todos os patches), `scene-chosen.csv`, `scene-scores.csv` e `scenes.npz` (imagens, rótulos e mapas); figuras `fig3.pdf` e `figs2.pdf`; código em `pipelines/scenes.py`.

---

### E25. As duas notas sem as bordas do rótulo

**Data:** regra registrada em 30/12/2026, antes de rodar; rodado no mesmo dia.

**Pergunta:** a mesma constante sobe a nota de sombra e derruba a da máscara. Isso continua quando se ignoram os pixels junto das bordas do rótulo, onde o próprio rótulo é duvidoso?

**De onde veio:** nas três cenas de E24, a constante quase só alarga bordas. Um revisor pode dizer que a contradição entre as duas notas é ruído de anotação.

**O que será feito** `[SUGESTÃO DE IA]`: nova inferência, sem treino, nos patches de validação e de teste do CloudSEN12+, com as 5 seeds das redes de 13 bandas (entropia cruzada) e o OmniCloudMask 1.0 a 4.0. As previsões
dos modelos são as mesmas; só muda quais pixels contam.

**Regra, escrita antes de rodar** `[SUGESTÃO DE IA]`:
1. **Borda:** onde se encontram dois rótulos diferentes, entre céu limpo, nuvem e sombra. Um pixel sai se houver um pixel de outro rótulo a até *w* pixels dele. Sai, portanto, uma faixa de *w* de cada lado. As duas notas perdem os mesmos pixels.
2. **Larguras:** 1, 2 e 5 pixels (10, 20 e 50 m). **A leitura principal é 2.** As outras mostram se a conclusão depende da largura.
3. **Constante:** a mesma de E22, escolhida na validação com todos os pixels, porque a pergunta é sobre as mesmas máscaras. Como teste de sensibilidade, ela é escolhida de novo na validação sem as bordas.
4. **Mesmos patches:** sem as bordas, alguns patches ficam sem sombra ou sem céu limpo e perdem a nota. A comparação "com todos os pixels" é refeita só nos patches que restam.
5. **Quando a contradição se sustenta num modelo:** a nota de sombra sobe e a da máscara cai, as duas com intervalo de 95% (regiões e seeds) fora do zero e p < 0,05 pelo teste de troca, com Holm sobre os 16 testes da largura
   (8 modelos × 2 notas).
6. **Conferência:** com largura 0, as contagens têm de repetir as já salvas; senão o notebook para.

O código foi conferido antes com o que já existia: com todos os pixels ele repete as mudanças e os intervalos de E18 e E22 nos oito modelos, e nas três cenas de E24 a faixa de 2 pixels pega os mesmos 33% e 39%.

**Previsões, escritas antes de rodar** `[SUGESTÃO DE IA]`. Já se conheciam só as três cenas de E24 e as contagens sem posição:
1. com 2 pixels, a nota de sombra ainda sobe e a da máscara ainda cai nos oito modelos;
2. as duas mudanças ficam menores que nos mesmos patches com todos os pixels, nos oito modelos;
3. a contradição se sustenta em pelo menos 5 dos 8 modelos. A dúvida maior é o OCM, que parte da menor queda (−1,03);
4. no teste inteiro, de 25% a 50% do pixel limpo perdido está a até 2 pixels de uma borda, contra menos de 15% do pixel limpo em geral.

**O que cada resultado muda no artigo, decidido antes:**

| Com 2 pixels, a contradição se sustenta em | O artigo passa a dizer |
|---|---|
| 5 a 8 modelos | A contradição não vem só das bordas. O teste entra no material complementar, com uma frase nos resultados |
| 1 a 4 modelos | Ela é menor fora das bordas, e isso vai para o texto principal, com os modelos em que não se sustenta |
| nenhum | A contradição mora nas bordas do rótulo. O texto principal e o resumo dizem isso, e o título é revisto |

**Limites já conhecidos:**
- isso testa o erro de rótulo junto das bordas, e não uma nuvem fina ou uma sombra inteira mal rotulada;
- tirar as bordas também tira pixels difíceis de verdade, com rótulo certo. Uma mudança menor não prova que o rótulo estava errado;
- sombras pequenas somem com 5 pixels, então ali restam só as grandes;
- o KappaSet fica de fora: exigiria inferência nova em 9.237 blocos, e a pergunta é sobre o rótulo do CloudSEN12+.

**O que deu** ([`label_edges_molab.py`](../notebooks/05_l1c13_training/label_edges_molab.py), 30/12/2026). Com largura 0, as 18 varreduras repetem as contagens salvas (diferença 0).

| Previsão | Resultado |
|---|---|
| 1. Com 20 m, a sombra ainda sobe e a máscara ainda cai nos oito | **Confirmada** |
| 2. As duas mudanças ficam menores | **Só em sombra.** A queda da máscara fica igual: a diferença entre as duas contas vai de −0,10 a +0,27, com intervalos que incluem 0 nos oito |
| 3. A contradição se sustenta em pelo menos 5 dos 8 | **Confirmada, nos 8**, e também com 10 e 50 m |
| 4. De 25% a 50% do pixel limpo perdido está a até 20 m de uma borda | **Falhou:** são 19% a 23%. Do pixel limpo em geral, 3,3% |

**1. Mudança com a constante de E22, em pontos de BOA mediano.** "Todos" é com todos os pixels, nos mesmos patches (670 em sombra, 706 na máscara):

| Modelo | Sombra, todos | Sombra, sem 20 m | Máscara, todos | Máscara, sem 20 m |
|---|---|---|---|---|
| OCM | +3,67 | +1,87 [1,43; 2,43] | −1,01 | −1,14 [−1,86; −0,39] |
| regnety | +4,01 | +2,03 [1,52; 2,50] | −1,34 | −1,58 [−2,32; −0,93] |
| convnext | +3,87 | +2,19 [1,65; 2,80] | −1,34 | −1,61 [−2,41; −0,80] |
| Swin | +4,23 | +2,25 [1,68; 2,88] | −1,62 | −1,64 [−2,38; −1,04] |
| OmniCloudMask 1.0 | +4,50 | +2,36 [1,81; 2,88] | −2,65 | −2,65 [−3,55; −1,91] |
| OmniCloudMask 2.0 | +4,31 | +1,97 [1,24; 2,74] | −2,21 | −2,14 [−3,05; −1,24] |
| OmniCloudMask 3.0 | +3,45 | +1,87 [1,43; 2,42] | −1,00 | −0,91 [−1,65; −0,42] |
| OmniCloudMask 4.0 | +3,98 | +2,30 [1,73; 2,94] | −1,66 | −1,62 [−2,18; −0,94] |

Todos os p corrigidos ficam em 0,0016. Sem 50 m, a sombra ganha só 0,57 a 0,92, e a máscara ainda perde 0,87 a 2,54.

**2. As duas notas dependem das bordas de formas diferentes** (leitura feita depois de ver os números). O ganho em sombra cai a 46% a 58% do que era sem 20 m e a 13% a 26% sem 50 m. A perda da máscara quase não se mexe.
Parte disso é teto: sem as bordas, a nota de sombra parte de 93,4 a 94,7, e não de 89 a 90. Em proporção do que faltava para 100, a constante recupera 36% a 42% com todos os pixels, 33% a 43% sem 20 m e 21% a 37% sem 50 m.
Portanto, o certo é dizer que metade dos pontos que a nota de sombra ganha está junto das bordas, e não que a constante só funciona ali.

**3. Onde a constante age no teste inteiro.** Do pixel limpo que ela tira, 19% a 23% está a até 20 m de uma borda, 37% a 44% a até 50 m e 56% a 63% mais longe que isso. Do que ela recupera de nuvem e sombra, 28% a 32% está a
até 20 m. As três cenas de E24 davam 33% a 39% e 69% a 79% para o pixel limpo: são típicas nas notas, mas não nisso. Muito céu limpo é perdido em sombra falsa longe de qualquer nuvem ou sombra anotada, e por isso a máscara perde nota mesmo sem as bordas.

**4. Constante escolhida de novo sem as bordas.** Na validação sem 20 m ela cai de 1,3–1,9 para 1,0–1,4, embora a sombra fique um pouco mais rara (8,9% → 7,7%). As bordas pedem, portanto, parte da constante. Com ela, a contradição se sustenta nos
oito com 20 e com 50 m, e em sete com 10 m (no OmniCloudMask 2.0 o intervalo da máscara inclui 0). A queda da máscara é menor, 0,63 a 1,15 com 20 m.

**Conclusão:** pela tabela acima, "5 a 8 modelos": a contradição não vem só das bordas do rótulo. O teste vai para o material complementar (`figs3.pdf`), com uma frase nos resultados.

**Fontes:** `results/label-edges-scores.csv`, `label-edges-verdict.csv`, `label-edges-where.csv` e `label-edges-check.csv`; código em `pipelines/label_edges.py`; figura `artigos/figuras/figs3.pdf`.

---

### E26. A troca ao longo da constante, o preço de cada patch e um limite para a perda

**Data:** regra registrada em 30/12/2026, antes dos intervalos e testes.

**Pergunta:** quanto da nota de sombra se ganha antes de a nota da máscara cair? A queda da máscara vem do preço de cada patch? E um método de treino que as pessoas usam faz a mesma troca?

**De onde veio:** uma revisão do roteiro por quatro agentes de IA (30/12/2026). Três críticas foram conferidas e procedem:
- o preço de 1,12 vale para os pixels somados, e nessa conta a máscara cai só 0,17 a 0,66. A queda de 1,0 a 2,7 é da mediana dos patches;
- o tamanho da queda depende de a constante ser a do extremo, a de maior nota de sombra;
- a Focal Tversky já fazia a mesma troca, e o plano não dizia.

**Já visto antes desta regra** (por isso não conta como previsão): as mudanças sem intervalo com constantes de 0,5 e 1,0 no teste; as da regra abaixo com limites de 0,1, 0,25 e 0,5 no CloudSEN12+ e no KappaSet; a mudança da máscara por
faixa de céu limpo no OCM e na 4.0; e o BOA mediano de sombra e de céu limpo da Focal Tversky em 30 épocas. O KappaSet deixa, portanto, de ser um teste cego para o limite de 0,5.

**Regra** `[SUGESTÃO DE IA]`. Tudo sai de contagens salvas:
1. **Constante com limite:** na validação do CloudSEN12+, a de maior BOA mediano de sombra entre as que baixam o BOA mediano da máscara em no máximo 0,5 ponto. Os limites de 0,25 e 1,0 mostram a sensibilidade. Lida no teste e no KappaSet.
2. **Leitura:** mudança das duas notas, com intervalo de 95% (regiões e seeds) e teste de troca, com Holm sobre as 24 comparações de cada constante (12 casos × 2 notas). "Perda pequena" quer dizer intervalo inteiro acima de −1 ponto.
3. **Incerteza da escolha:** a constante é escolhida de novo em cada reamostragem da validação, e o intervalo da mudança é refeito com isso dentro.
4. **Preço do patch:** num patch, a nota da máscara cai exatamente quando os pixels limpos perdidos por contaminado recuperado passam da razão entre céu limpo e contaminação daquele patch. A mudança é lida em cinco faixas de céu limpo (0–10, 10–25, 25–50, 50–75 e 75–100%).
5. **Quatro formas de somar a máscara:** mediana dos patches, média dos patches, média das regiões e todos os pixels.
6. **Focal Tversky menos entropia cruzada,** nas quatro redes, sem constante, 30 épocas: as duas notas, com Holm sobre 8 testes. Com 60 épocas só há uma seed: intervalo só de regiões, como sensibilidade.

**Previsões** `[SUGESTÃO DE IA]`:
1. com o limite de 0,5, o ganho em sombra se sustenta nos 12 casos, e a perda da máscara é pequena nos 8 do CloudSEN12+, mas não nos 4 do KappaSet;
2. nos oito modelos, a mudança mediana da máscara sobe de faixa em faixa com o céu limpo, negativa nas três primeiras e positiva na última;
3. a queda da máscara com a constante de E22 se sustenta também na média das regiões, nos oito modelos;
4. com a Focal Tversky em 30 épocas, a alta da sombra se sustenta nas quatro redes e a queda da máscara em pelo menos três. Com 60 épocas os sinais são os mesmos.

**O que cada resultado muda no artigo, decidido antes:**
- se a previsão 1 falhar em sombra no CloudSEN12+, a constante com limite não é recomendada;
- se a perda não for pequena no KappaSet, o artigo diz que o limite escolhido num conjunto não se transfere;
- se a queda da máscara com a Focal Tversky se sustentar em menos de três redes, ela volta para o material complementar.

#### Resultado (30/12/2026)

As tabelas novas repetem os valores de E18 e E22 para a constante de maior nota de sombra.

**1. Constante com limite.** Limite de 0,5 ponto na validação:

| Modelo | Constante | Sombra | Máscara | Máscara, com a escolha refeita | Parte do ganho máximo |
|---|---|---|---|---|---|
| OCM | 0,48 | +2,02 [1,46; 2,60] | −0,14 [−0,42; 0,13] | [−0,68; 0,13] | 55% |
| regnety | 0,64 | +2,46 [1,81; 3,16] | −0,15 [−0,61; 0,17] | [−0,79; 0,14] | 61% |
| convnext | 0,66 | +2,40 [1,98; 2,86] | −0,18 [−0,51; 0,13] | [−0,68; 0,10] | 62% |
| Swin | 0,62 | +2,74 [2,36; 3,05] | −0,23 [−0,56; 0,06] | [−0,96; 0,04] | 65% |
| OmniCloudMask 1.0 | 0,60 | +2,68 [2,10; 2,94] | −0,31 [−0,65; 0,04] | [−0,94; 0,07] | 59% |
| OmniCloudMask 2.0 | 0,30 | +1,66 [1,06; 1,83] | +0,02 [−0,29; 0,20] | [−0,56; 0,20] | 39% |
| OmniCloudMask 3.0 | 0,60 | +2,26 [1,85; 2,76] | −0,03 [−0,48; 0,18] | [−0,68; 0,14] | 65% |
| OmniCloudMask 4.0 | 0,60 | +2,38 [2,08; 3,07] | −0,12 [−0,40; 0,21] | [−0,54; 0,21] | 60% |
| KappaSet, OCM | 0,48 | +1,02 [0,72; 1,34] | −0,54 [−0,97; −0,27] | [−1,75; −0,26] | 69% |
| KappaSet, regnety | 0,64 | +0,98 [0,72; 1,37] | −0,96 [−1,46; −0,57] | [−2,12; −0,45] | 105% |
| KappaSet, convnext | 0,66 | +1,27 [1,01; 1,71] | −0,67 [−0,93; −0,38] | [−1,53; −0,30] | 76% |
| KappaSet, Swin | 0,62 | +1,20 [0,98; 1,45] | −0,75 [−1,05; −0,51] | [−1,81; −0,36] | 89% |

- O ganho em sombra se sustenta nos 12 casos.
- No CloudSEN12+, nenhuma das oito mudanças da máscara se distingue de 0, e os oito intervalos ficam acima de −1, também com a escolha da constante refeita em cada reamostragem.
- No KappaSet, as quatro quedas se sustentam, de 0,54 a 0,96. O intervalo fica acima de −1 em duas redes; com a escolha refeita, em nenhuma.
- Limite de 0,25: sombra +1,17 a +2,09 e máscara −0,16 a +0,04 no CloudSEN12+; no KappaSet, máscara −0,35 a −0,72. Limite de 1,0: sombra +2,90 a +3,57 e máscara −0,24 a −0,64; no KappaSet, −1,27 a −1,60.
- Uma constante de 0,5 para todos, sem escolha, dá quase o mesmo: sombra +1,96 a +2,42 e máscara −0,05 a −0,22 no CloudSEN12+.

**2. Onde a máscara perde,** com a constante de maior nota de sombra (mediana dos patches de cada faixa, oito modelos do CloudSEN12+):

| Céu limpo no patch | Patches | Mudança da máscara | Preço mediano do patch |
|---|---|---|---|
| 0–10% | 97 | −9,43 a −5,22 | 0,05 |
| 10–25% | 127 | −6,36 a −2,97 | 0,19 |
| 25–50% | 187 | −2,59 a −1,27 | 0,54 |
| 50–75% | 146 | −0,40 a +0,01 | 1,66 |
| 75–100% | 152 | +0,85 a +1,18 | 6,09 |

A constante gasta 1,3 a 1,9 pixel limpo por contaminado recuperado. De 62% a 72% dos patches têm preço menor que isso. No KappaSet a primeira faixa cai menos que a segunda (−1,02 a −1,85 contra −2,96 a −3,90): a ordem não vale lá.

**3. Quatro formas de somar a máscara,** mesma constante:

| | Mediana dos patches | Média dos patches | Média das regiões | Todos os pixels |
|---|---|---|---|---|
| CloudSEN12+ | −1,03 a −2,72 | −1,94 a −3,52 | −0,17 a −0,67 | −0,17 a −0,66 |
| KappaSet | −2,50 a −3,41 | −1,92 a −2,52 | −2,06 a −2,46 | −0,50 a −0,94 |

As quedas têm intervalo sem o 0 em todas as formas, menos uma: o OCM no CloudSEN12+, na média das regiões (−0,17 [−0,36; 0,00]) e em todos os pixels (−0,17 [−0,35; 0,00]). A média das regiões junta os pixels de cada região antes da conta.
Com a constante limitada, no CloudSEN12+, a soma dos pixels fica igual ou sobe até 0,09, mas a **média dos patches cai 0,29 a 0,67 nos oito modelos, com os oito intervalos abaixo de 0** (acrescentado em 31/12/2026; o valor já estava na tabela). "Não se distingue de 0" vale para a mediana, a leitura do benchmark, e não para toda forma de somar.

**4. Focal Tversky menos entropia cruzada,** sem constante:

| Rede | Sombra, 30 épocas | Máscara, 30 épocas | Sombra, 60 épocas, seed 0 | Máscara, 60 épocas, seed 0 |
|---|---|---|---|---|
| OCM | +1,71 [1,31; 2,10] | −0,92 [−1,65; −0,30] | +2,01 [1,56; 2,32] | −0,30 [−1,02; 0,27] |
| regnety | +2,30 [1,92; 2,77] | −0,89 [−1,56; −0,33] | +2,17 [1,68; 2,60] | −0,59 [−1,48; −0,10] |
| convnext | +1,95 [1,39; 2,43] | −1,23 [−1,94; −0,66] | +2,68 [2,18; 3,10] | −0,72 [−1,39; 0,04] |
| Swin | +2,71 [2,05; 3,32] | −0,56 [−1,30; −0,05] | +1,19 [0,79; 1,48] | −0,58 [−1,10; 0,16] |

Com 30 épocas, as oito mudanças se sustentam. Com 60, a queda da máscara só se sustenta na regnety.

**5. Visto só depois, no gráfico, sem previsão:** a Focal Tversky perde mais máscara do que uma constante que dá a mesma nota de sombra. Pareando pela nota de sombra do teste (constante de 0,31 a 0,71), a máscara da Focal Tversky fica abaixo em:

| Rede | 30 épocas, 5 seeds | 60 épocas, seed 0 |
|---|---|---|
| OCM | −0,82 [−1,50; −0,29] | −0,19 [−0,82; 0,28] |
| regnety | −0,78 [−1,38; −0,28] | −0,60 [−1,22; −0,08] |
| convnext | −1,13 [−1,75; −0,64] | −0,63 [−1,28; 0,00] |
| Swin | −0,31 [−0,98; 0,18] | −0,61 [−1,07; 0,04] |

É exploratório: sem teste com correção, e o par é feito com os rótulos do teste.

**Previsões:**

| # | O que deu |
|---|---|
| 1 | Confirmada em sombra (12 de 12) e na máscara do CloudSEN12+ (8 de 8). No KappaSet, a perda não é pequena em 2 das 4 redes, não nas 4 como previsto; com a escolha refeita, em nenhuma ela é pequena |
| 2 | Confirmada nos oito modelos do CloudSEN12+. No KappaSet, fora da previsão, a ordem falha na primeira faixa |
| 3 | Falhou por um: 7 dos 8 modelos; no OCM o intervalo toca o 0 |
| 4 | Confirmada: 4 de 4 nas duas notas com 30 épocas; os mesmos sinais com 60 |

**O que muda no artigo, pela regra acima:**
- a constante com limite vira a recomendação prática, com um aviso: o limite escolhido no CloudSEN12+ não se transfere para o KappaSet;
- a explicação passa a ser o preço de cada patch. O preço de 1,12 só vale para os pixels somados, onde a queda é de 0,2 a 0,7;
- a Focal Tversky entra no texto principal como exemplo de um método que faz a mesma troca, com 30 épocas; com 60, só os sinais se repetem.

**Fontes:** `results/trade-off-changes.csv`, `trade-off-choice.csv`, `trade-off-by-clear.csv`, `trade-off-prices.csv`, `trade-off-ways.csv`, `trade-off-loss.csv`, `trade-off-same-shadow.csv` e `trade-off-path.csv`; código em `pipelines/trade_off.py`; figura `artigos/figuras/fig2.pdf`.

---

### E27. A constante ou a dilatação da máscara

**Data:** regra registrada em 30/12/2026, antes de rodar.

**Pergunta:** alargar a máscara em alguns pixels é o jeito comum de deixar passar menos nuvem e sombra. A constante faz algo que a dilatação não faz? E a queda da nota da máscara continua numa máscara já dilatada?

**De onde veio:** o parecer de 30/12/2026 apontou que o plano não falava de dilatação. As contagens salvas não têm posição, por isso é preciso rodar a inferência de novo. Nada é treinado.

**Já visto antes desta regra:** em E25, 56 a 63% dos pixels limpos que a constante tira ficam a mais de 50 m de uma borda do rótulo. A dilatação só age junto das bordas da previsão. Isso orienta as previsões 1 e 2.

**Regra** `[SUGESTÃO DE IA]`:
1. **Modelos e dados:** as quatro redes de 13 bandas (entropia cruzada, 5 seeds) e o OmniCloudMask 1.0 a 4.0, na validação e no teste do CloudSEN12+.
2. **Dilatação:** a máscara de nuvem e sombra é alargada por um disco de raio 1, 2, 3, 4, 6 ou 12 pixels (10 a 120 m), depois da constante. Ela só muda a máscara, não diz qual classe o pixel novo tem. Raio 0 tem de repetir as contagens salvas.
3. **Mesmo céu limpo perdido:** para cada raio, a constante que tira a mesma quantidade de pixels limpos do teste (interpolada entre duas constantes vizinhas) e a contaminação que cada uma deixa, em % da contaminação. Intervalo de 95% com regiões e seeds, com o pareamento refeito em cada reamostragem. Raio principal: 2 pixels.
4. **Custo:** com preço de 1, 2 e 3 pixels limpos por contaminado, três receitas escolhidas na validação pelo menor custo: só a constante, só a dilatação e as duas juntas. Comparações: constante menos dilatação, e as duas juntas menos só a dilatação. Holm sobre 48 testes (8 modelos × 3 preços × 2). Vale como diferença só a que tem intervalo sem o 0 e p ajustado abaixo de 0,05.
5. **Nota da máscara:** em cada raio, a mudança do BOA mediano da máscara quando se soma a constante de maior nota de sombra (a de E22). Holm sobre 48 testes (8 modelos × 6 raios).

**Previsões** `[SUGESTÃO DE IA]`:
1. com o mesmo céu limpo perdido por 20 m de dilatação, a constante deixa menos contaminação nos oito modelos, com intervalo sem o 0;
2. com preço 2 e 3, a constante custa menos que a dilatação em pelo menos seis modelos, com diferença sustentada; com preço 1, em menos da metade;
3. as duas juntas custam menos que só a dilatação, com preço 3, nos oito modelos;
4. a constante ainda baixa a nota mediana da máscara, com queda sustentada, nos oito modelos com 20 e 60 m de dilatação e em pelo menos seis com 120 m.

**O que cada resultado muda no artigo, decidido antes:**
- se a dilatação deixar menos contaminação com o mesmo céu limpo, ou custar menos, o artigo recomenda a dilatação para a máscara e deixa a constante só para quem precisa da classe sombra;
- se as duas juntas ganharem de cada uma, o artigo diz que elas se somam;
- se a queda da nota sumir depois de 20 ou 60 m, o resumo diz que a contradição vale para a máscara sem dilatação.

**Onde roda:** `notebooks/05_l1c13_training/dilation_molab.py`, no molab, com GPU. Código em `src/cloudband/pipelines/dilation.py`.

#### Resultado (31/12/2026)

O raio 0 repetiu as contagens salvas sem nenhuma diferença, nos 18 arquivos.

**1. Com o mesmo céu limpo perdido, as duas quase empatam.** Constante menos dilatação, em % da contaminação:

| Modelo | 20 m (principal) | 60 m |
|---|---|---|
| OCM | +0,06 [−0,11; 0,21] | −0,00 [−0,29; 0,26] |
| regnety | −0,01 [−0,16; 0,13] | −0,12 [−0,40; 0,13] |
| convnext | +0,18 [0,01; 0,33] | +0,11 [−0,17; 0,37] |
| Swin | −0,02 [−0,20; 0,15] | −0,18 [−0,53; 0,14] |
| OmniCloudMask 1.0 | +0,04 [−0,09; 0,16] | −0,07 [−0,31; 0,16] |
| OmniCloudMask 2.0 | −0,05 [−0,22; 0,10] | −0,19 [−0,50; 0,08] |
| OmniCloudMask 3.0 | +0,06 [−0,10; 0,21] | −0,17 [−0,49; 0,10] |
| OmniCloudMask 4.0 | −0,01 [−0,18; 0,14] | −0,10 [−0,35; 0,12] |

De 10 a 60 m, a diferença fica entre −0,19 e +0,22. Para comparar, 20 m de dilatação baixam a contaminação que passa em 1,4 a 1,9 ponto. Com 120 m, nenhuma constante até 4 tira tanto céu limpo na maioria dos modelos, então não há comparação.

**2. Custo por 100 pixels anotados,** com cada receita escolhida na validação:

| Preço | Constante − dilatação | As duas − só a dilatação |
|---|---|---|
| 1 | −0,01 a +0,07; sustentada só na convnext, a favor da dilatação | −0,01 a +0,03; nenhuma sustentada |
| 2 | −0,07 a +0,17; nenhuma sustentada | −0,18 a −0,09; sustentada nos 8 |
| 3 | −0,09 a +0,29; nenhuma sustentada | −0,38 a −0,20; sustentada em 7 (no 2.0, p ajustado 0,065) |

O ganho de usar as duas é pequeno: 1,0% a 2,2% do custo da dilatação com preço 2, e 1,8% a 3,4% com preço 3.

**3. A constante ainda baixa a nota da máscara já dilatada,** e mais: −2,37 a −3,72 com 20 m, −2,94 a −5,05 com 60 m, −2,62 a −5,45 com 120 m, contra −1,03 a −2,72 sem dilatar. As 48 quedas se sustentam. A dilatação sozinha também mexe na nota mediana: −0,19 a +0,23 com 10 m, −0,21 a −1,12 com 20 m e −4,85 a −6,57 com 60 m.

**Previsões:**

| # | O que deu |
|---|---|
| 1 | **Falhou.** A constante não deixa menos contaminação em nenhum modelo; na convnext, deixa um pouco mais |
| 2 | **Falhou** com preço 2 e 3: nenhuma diferença sustentada. Com preço 1, em um modelo e a favor da dilatação |
| 3 | Falhou por um: 7 de 8 |
| 4 | Confirmada: 8 de 8 em todos os raios |

**Visto depois, sem previsão:**
- **A constante de maior nota de sombra equivale, na máscara, a uma dilatação de 23 a 30 m.** É a dilatação que tira o mesmo céu limpo (interpolada entre raios); a contaminação que passa difere em até 0,23 ponto. Portanto, os 3,5 a 4,5 pontos a mais na nota de sombra dão à máscara o que uma borda fixa já daria.
- **As duas juntas contra só a constante,** nas quatro versões do OmniCloudMask: −0,09 a −0,13 com preço 2 e −0,19 a −0,27 com preço 3, sustentadas. Nas nossas redes só há o valor sem intervalo, na mesma direção (−0,14 a −0,59). O notebook agora calcula essa tabela também.

**O que muda no artigo, pela regra acima:**
- a dilatação não ganhou, então o artigo não a recomenda no lugar da constante. Mas a constante também não ganhou: para quem só usa a máscara, as duas se equivalem. A constante serve a quem precisa da classe sombra;
- as duas se somam a partir de preço 2, com ganho pequeno. Contra só a constante, isso está testado nas versões publicadas;
- a queda da nota não some com a dilatação, então o resumo não precisa de ressalva.

**Limite:** só no CloudSEN12+. No KappaSet a dilatação não foi medida.

**Fontes:** `results/dilation-check.csv`, `dilation-same-clear.csv`, `dilation-cost.csv`, `dilation-mask-score.csv`, `dilation-sum-published.csv` e `dilation-path.csv`; figura `artigos/figuras/fig5.pdf`.

### E28. Escolher o limite no próprio KappaSet

**Data:** regra registrada em 31/12/2026, antes de rodar.

**Pergunta:** o artigo aconselha escolher a constante com um limite para a perda da máscara e conferir esse limite nos próprios dados. O conselho funciona? E quantas imagens anotadas são precisas?

**De onde veio:** em E26 a constante escolhida no CloudSEN12+ com limite de 0,5 passou do limite no KappaSet (−0,54 a −0,96). Na avaliação da revista (31/12/2026), um agente apontou que a receita nunca foi testada com a escolha feita no conjunto de quem usa.

**Já visto antes desta regra:** as mudanças de E26 no KappaSet com as constantes do CloudSEN12+ e com 0,5 e 1,0 fixas, e a curva das duas notas ao longo da constante (figura 2). Portanto, já se sabia que uma constante menor perde menos. Não se sabia se o limite escolhido em uma parte vale na outra, nem quanto sobra de sombra.

**Regra** `[SUGESTÃO DE IA]`. Tudo sai de contagens salvas:
1. **Modelos:** as quatro redes de 13 bandas, entropia cruzada, 5 seeds, nos 9.237 blocos do KappaSet.
2. **Divisão:** 1.000 divisões ao acaso em duas metades, por quadrado da grade do Sentinel-2, para que o mesmo lugar não caia nas duas. Uma metade escolhe a constante, a outra só é lida.
3. **Escolha:** por seed, a mesma de E26: a maior nota mediana de sombra entre as constantes de 0 a 4 que baixam a nota mediana da máscara em no máximo 0,5 ponto.
4. **Leitura:** mudança das duas notas na outra metade, média das seeds. O valor relatado é a média das divisões. A faixa de 95% vem das divisões, com as seeds sorteadas de novo em cada uma. A variação entre metades tem o tamanho da de uma amostra inteira, então ela serve de intervalo aproximado.
5. **Comparação:** a constante de E26, trazida do CloudSEN12+, lida nas mesmas metades.
6. **Formas de somar a máscara:** mediana dos blocos (principal), média dos blocos e todos os pixels.
7. **Quantas imagens:** a escolha refeita com só 10, 25, 50, 100 ou 200 quadrados da primeira metade. Mede-se em que parte das escolhas, uma por seed e divisão, a máscara perde mais de 0,5 e mais de 1 ponto.

**Previsões** `[SUGESTÃO DE IA]`:
1. com a escolha local, a perda média da máscara fica em até 0,5 nas quatro redes, e a faixa de 95% fica acima de −1 em pelo menos três;
2. a nota de sombra sobe nas quatro, com a faixa acima de 0, mas menos que com a constante trazida;
3. a constante local é menor que a trazida nas quatro;
4. a média dos blocos ainda cai nas quatro, menos que com a constante trazida;
5. com 25 quadrados, mais de 10% das escolhas perdem mais de 1 ponto; com a metade inteira, menos de 5%.

**O que cada resultado muda no artigo, decidido antes:**
- se a previsão 1 valer e a sombra subir nas quatro, a receita fica, com "escolha nos seus dados" e o número de imagens que isso pede;
- se a perda média ficar em até 0,5 mas a faixa passar de −1 em duas ou mais redes, o artigo diz que o limite vale em média, sem garantia, e mostra com que frequência falha;
- se a perda média passar de 0,5 em duas ou mais redes, a receita sai do artigo e fica só o diagnóstico.

**Onde roda:** aqui, sem GPU. Código em `src/cloudband/pipelines/local_limit.py`.

#### Resultado (31/12/2026)

São 939 quadrados da grade; cada metade tem cerca de 470, ou 4.500 blocos.

**1. O limite escolhido no KappaSet vale na outra metade, em média.** Média das 1.000 divisões e faixa de 95%:

| Rede | Origem da constante | Constante | Sombra | Máscara, mediana | Máscara, média dos blocos | Máscara, todos os pixels |
|---|---|---|---|---|---|---|
| OCM | KappaSet | 0,40 | +0,92 [0,58; 1,26] | −0,46 [−0,89; −0,15] | −0,37 [−0,66; −0,16] | −0,08 |
| OCM | CloudSEN12+ | 0,48 | +1,03 [0,74; 1,38] | −0,58 [−0,97; −0,27] | −0,47 [−0,70; −0,26] | −0,12 |
| regnety | KappaSet | 0,33 | +0,68 [0,47; 1,02] | −0,44 [−0,81; −0,18] | −0,33 [−0,56; −0,17] | −0,09 |
| regnety | CloudSEN12+ | 0,64 | +1,02 [0,72; 1,41] | −0,98 [−1,47; −0,60] | −0,74 [−1,04; −0,46] | −0,23 |
| convnext | KappaSet | 0,50 | +1,08 [0,70; 1,63] | −0,46 [−0,90; −0,16] | −0,43 [−0,73; −0,21] | −0,05 |
| convnext | CloudSEN12+ | 0,66 | +1,33 [1,01; 1,78] | −0,66 [−0,94; −0,41] | −0,60 [−0,77; −0,45] | −0,08 |
| Swin | KappaSet | 0,40 | +0,85 [0,56; 1,16] | −0,45 [−0,83; −0,20] | −0,39 [−0,67; −0,21] | −0,08 |
| Swin | CloudSEN12+ | 0,62 | +1,20 [0,97; 1,47] | −0,77 [−1,07; −0,54] | −0,66 [−0,82; −0,51] | −0,14 |

O limite é gasto quase por inteiro, então ele é um alvo, não uma garantia: mesmo com a metade inteira, 33% a 40% das escolhas perdem mais de 0,5.

**2. Pede muitas imagens.** Faixa das quatro redes, cada escolha sendo uma seed em uma divisão:

| Quadrados que escolhem | Blocos (mediana) | Perda média da máscara | Escolhas que perdem mais de 1 ponto | Escolhas em que a sombra não sobe |
|---|---|---|---|---|
| 10 | 73 | 0,82 a 0,90 | 26% a 30% | 10% a 14% |
| 25 | 186 | 0,59 a 0,67 | 16% a 21% | 6% a 9% |
| 50 | 384 | 0,57 a 0,65 | 13% a 15% | 2% a 4% |
| 100 | 821 | 0,57 a 0,65 | 14% a 15% | 0% a 1% |
| 200 | 1.927 | 0,49 a 0,54 | 7% a 13% | 0,2% ou menos |
| 469 | 4.542 | 0,44 a 0,46 | 1% a 2% | 0% |

**Previsões:** as cinco se confirmaram.

| # | O que deu |
|---|---|
| 1 | Perda média de 0,44 a 0,46; as quatro faixas acima de −1 |
| 2 | Sombra +0,68 a +1,08, contra +1,02 a +1,33 com a constante trazida |
| 3 | 0,33 a 0,50, contra 0,48 a 0,66 |
| 4 | Média dos blocos −0,33 a −0,43, contra −0,47 a −0,74 |
| 5 | Com 25 quadrados, 16% a 21% perdem mais de 1 ponto; com a metade inteira, 1% a 2% |

**Visto depois, sem previsão:**
- Sem o quadrado com mais blocos (494 dos 9.237), nada muda: perda média de 0,46 a 0,48 com a metade inteira, e 15% a 22% das escolhas com 25 a 100 quadrados perdem mais de 1 ponto.
- Com 25 a 100 quadrados, a perda média (0,57 a 0,67) é parecida com a da constante trazida no OCM e na convnext (0,58 e 0,66). Poucas imagens não bastam para corrigir a transferência.

**O que muda no artigo, pela regra acima:** a receita fica, com "escolha nos seus dados" e com o número de imagens: centenas de lugares anotados. Sem isso, a constante pequena é uma aposta com perda esperada de 0,6 a 1,0 ponto na máscara, e o artigo diz.

**Limites:** um só conjunto externo; os blocos do KappaSet se concentram em poucos quadrados; a nota de sombra usa a contagem do CloudSEN12, que deixa fora os blocos sem sombra, e em E20 o ganho lá dependia dessa escolha, com a constante maior.

**Fontes:** `results/local-limit-changes.csv` e `local-limit-squares.csv`; os mesmos com `-without-largest`.

### E29. Teste de uso: a imagem sem nuvem feita com cada máscara

**Data:** regra registrada em 31/12/2026, antes de rodar.

**Pergunta:** a constante que sobe a nota de sombra e baixa a da máscara deixa a imagem sem nuvem melhor ou pior? Ou seja, qual das duas colunas aponta para o lado certo neste uso?

**De onde veio:** na avaliação da revista (31/12/2026), dois agentes apontaram a falta de um teste de uso. As notas dizem quantos pixels cada máscara erra, mas não o que isso faz com a imagem.

**Já visto antes desta regra:** só a estrutura dos dados. São 195 regiões no teste, cada uma com 5 datas do mesmo lugar; pelo rótulo, a soma da fração limpa nas 5 datas tem mediana de 2,7. Nenhuma composição foi feita.

**Regra** `[SUGESTÃO DE IA]`:
1. **Modelos:** as quatro redes de 13 bandas (entropia cruzada, 5 seeds) e o OmniCloudMask 1.0 a 4.0.
2. **Composição:** em cada pixel, a mediana das datas que a máscara chama de limpas, em B02, B03, B04 e B08. Um pixel sem nenhuma data limpa recebe a mediana de todas as datas, sem máscara.
3. **Referência:** a mesma composição feita com a máscara do anotador. Ficam de fora os pixels sem nenhuma data limpa no rótulo.
4. **Medida principal, a distância:** diferença absoluta média de reflectância até a referência, em pontos percentuais, média das 4 bandas. Ela já inclui os pixels vazios, então é a mesma área para toda máscara.
5. **Também relatados:** pixels vazios (%); a distância dividida entre pixels que perderam data limpa, que deixaram passar data contaminada, as duas coisas e vazios; a distância em NDVI e em B11; e a distância até uma referência com a máscara do anotador alargada em 20 m, porque a borda do rótulo é incerta.
6. **Máscaras:** sem constante; com as duas constantes de E26 (limite de 0,5 e maior nota de sombra, escolhidas na validação); e alargada em 10, 20, 30, 40 e 60 m, sem constante. Para dar a escala, a composição sem máscara nenhuma.
7. **Comparações principais:** cada constante menos nenhuma, na distância. Intervalo de 95% com regiões e seeds, teste de troca por região, Holm sobre 16 (8 modelos × 2). Vale como diferença só a que tem intervalo sem o 0 e p ajustado abaixo de 0,05.
8. **Contra a dilatação:** a constante que perde o mesmo céu limpo que 20 m de dilatação, como em E27, na distância e nos pixels vazios.
9. **Exemplos para a figura:** com o OCM, as três regiões mais próximas dos percentis 10, 50 e 90 da mudança de distância com a constante de maior nota de sombra.

**Previsões** `[SUGESTÃO DE IA]`:
1. a constante de maior nota de sombra baixa a parte da distância que vem de contaminação e sobe a que vem de datas limpas perdidas, nos oito modelos;
2. na distância total as duas quase se cancelam: ela baixa em pelo menos cinco modelos, mas a diferença se sustenta em no máximo quatro;
3. com a constante limitada, a distância muda menos que com a maior, nos oito;
4. com o mesmo céu limpo perdido, a constante deixa mais pixels vazios que 20 m de dilatação em pelo menos seis modelos, porque a sombra falsa tende a cair no mesmo lugar em várias datas;
5. na distância, a constante não ganha da dilatação, com diferença sustentada, em nenhum modelo.

**O que cada resultado muda no artigo, decidido antes:**
- se a constante de maior nota de sombra baixar a distância, com diferença sustentada, em cinco ou mais modelos, o artigo diz que neste uso a coluna de sombra aponta para o lado certo, e a da máscara não;
- se ela subir a distância em cinco ou mais, a coluna da máscara é que acerta, e o artigo avisa contra escolher pela nota de sombra para compor imagens;
- fora desses dois casos, o artigo diz que 3,5 a 4,5 pontos a mais na nota de sombra não mudam a imagem de forma clara neste teste;
- se a dilatação ganhar da constante em cinco ou mais, ela passa a ser a recomendação para compor imagens.

**Limites já conhecidos:** cinco datas escolhidas por cobertura de nuvem, espalhadas por mais de um ano na maioria das regiões; não é uma série temporal. A imagem é L1C, sem correção atmosférica. Parte da distância vem da mudança real do lugar entre as datas, e isso conta contra perder data limpa.

**Onde roda:** `notebooks/05_l1c13_training/composite_molab.py`, no molab, com GPU. Código em `src/cloudband/pipelines/composite.py`.

#### Resultado (31/12/2026)

As máscaras repetiram as contagens salvas sem nenhuma diferença, nos 8 modelos. Para a escala: sem máscara nenhuma, a distância é de 3,76 pontos de reflectância; com os modelos sem constante, 0,84 a 0,95.

**1. A constante de maior nota de sombra afasta a imagem da referência.** Mudança da distância, em pontos de reflectância:

| Modelo | Constante limitada | Maior nota de sombra | Dilatação de 20 m |
|---|---|---|---|
| OCM | +0,006 [−0,005; 0,019] | **+0,068 [0,031; 0,111]** | +0,028 [0,009; 0,049] |
| regnety | +0,018 [0,003; 0,035] | **+0,095 [0,057; 0,139]** | +0,049 [0,026; 0,074] |
| convnext | +0,014 [−0,003; 0,036] | **+0,091 [0,041; 0,152]** | +0,020 [0,002; 0,041] |
| Swin | +0,010 [−0,004; 0,025] | **+0,095 [0,050; 0,150]** | +0,035 [0,015; 0,057] |
| OmniCloudMask 1.0 | +0,014 [0,002; 0,029] | **+0,124 [0,079; 0,177]** | +0,060 [0,034; 0,090] |
| OmniCloudMask 2.0 | +0,008 [−0,001; 0,021] | **+0,134 [0,079; 0,198]** | +0,061 [0,038; 0,091] |
| OmniCloudMask 3.0 | +0,021 [0,004; 0,043] | **+0,100 [0,048; 0,165]** | +0,043 [0,022; 0,069] |
| OmniCloudMask 4.0 | +0,026 [0,003; 0,057] | **+0,128 [0,063; 0,210]** | +0,043 [0,023; 0,065] |

Em negrito, as diferenças sustentadas: as oito da constante maior (p ajustado de 0,0016 a 0,0030) e nenhuma da limitada (0,06 a 0,43). A dilatação sem constante não estava nos testes.

**2. De onde vem.** A constante maior tira 0,10 a 0,14 ponto da parte que é contaminação e soma 0,18 a 0,25 na parte que é data limpa perdida. Pixels vazios quase não contam: 0,01% a 0,06% sem constante e 0,02% a 0,13% com ela.

**3. Contra a dilatação, com o mesmo céu limpo perdido.** Na distância, a constante menos 20 m de dilatação dá +0,001 a +0,036, com intervalo acima de 0 em dois modelos (OmniCloudMask 3.0 e convnext). Nos vazios não há diferença. O empate de E27 vale também aqui.

**Previsões:**

| # | O que deu |
|---|---|
| 1 | Confirmada: contaminação cai e datas perdidas sobem nos 8 |
| 2 | **Falhou.** Eu esperava que a distância baixasse em pelo menos cinco; ela subiu nos oito, e com diferença sustentada |
| 3 | Confirmada: a limitada muda menos nos 8 |
| 4 | **Falhou.** A constante não deixa mais pixels vazios que a dilatação; a maior diferença é de 0,008 ponto percentual |
| 5 | Confirmada: a constante não ganha da dilatação em nenhum modelo |

**Visto depois, sem previsão:**
- **O sinal vira com o número de datas limpas do pixel.** Com a constante maior: uma data limpa, −0,23 a −0,31; duas, −0,06 a +0,02; três, +0,22 a +0,31; quatro, +0,18 a +0,25; cinco, +0,16 a +0,25. Com uma, os 8 intervalos ficam abaixo de 0; com três ou mais, os 8 ficam acima. Com a constante limitada o desenho é o mesmo, em escala menor. A leitura: com três ou mais datas a mediana já descarta a contaminação, então perder data só atrapalha; com uma, qualquer contaminação entra direto. Só 9% dos pixels têm uma data limpa; 74% têm duas ou três.
- **A nota da máscara acompanha a imagem melhor que a de sombra.** Nas 194 regiões com as duas notas, a da máscara e a imagem vão para o mesmo lado em 81% a 87% das regiões; a de sombra, em 26% a 39%, porque ela sobe em 95% a 97% das regiões e a imagem piora em 63% a 78%. Correlação de postos com a mudança da distância: −0,65 a −0,76 para a máscara e −0,30 a −0,43 para a sombra.
- **No teste, a constante de menor distância é 0 ou 0,1 nos oito modelos,** com 95% das reamostragens até 0,4.
- **Poucas regiões pesam muito.** Sem as 10 que mais mudam, a alta cai para 0,02 a 0,07, e sem as 20, para 0,01 a 0,04. Continua positiva nos oito.

**O que muda no artigo, pela regra acima:** neste uso, a coluna da máscara é que aponta para o lado certo, e o artigo avisa contra escolher a constante pela nota de sombra para compor imagens. A dilatação não ganhou em cinco, então não vira recomendação.

**Limites:**
- **A referência decide parte do resultado.** Com a máscara do anotador alargada em 20 m, a constante maior ainda sobe a distância nos oito (+0,007 a +0,059), mas o intervalo só exclui 0 em dois (OmniCloudMask 1.0 e 2.0). A virada por número de datas limpas se mantém nos oito.
- **Perder uma data limpa conta como erro mesmo que a imagem continue limpa,** porque o lugar mudou entre as datas (mais de um ano, na maioria). A nota da máscara também pune céu limpo perdido, então as duas medidas têm uma premissa em comum. Numa série densa e curta, perder uma data deve custar menos.
- Cinco datas, L1C sem correção atmosférica, só no CloudSEN12+.

**Fontes:** `results/composite-check.csv`, `composite-recipes.csv`, `composite-same-clear.csv`, `composite-path.csv`, `composite-best.csv`, `composite-views.csv`, `composite-regions.csv` e `composite-picked.csv`; figura `artigos/figuras/fig6.pdf`.

---

### E30. A constante lida com a eficácia, uma métrica que desconta a frequência da classe

**Data:** 31/12/2026. **Exploratório:** sem regra nem previsão escritas antes, feito depois de E16 a E29 e sem correção de Holm. Aqui só se diz quando o intervalo de 95% (regiões e seeds) exclui 0.

**Pergunta:** Tang et al. (2024) propõem a eficácia para descontar a frequência da classe. Ela também premia a constante?

**Como:** pixels somados, com as constantes já escolhidas na validação em E26. Eficácia de sombra: média de (precisão − s) ÷ (1 − s) e (revocação − s) ÷ (1 − s), com s a fração de sombra. Eficácia da máscara: (acurácia − Σs²) ÷ (1 − Σs²), com céu limpo contra nuvem ou sombra. Ao lado, o BOA dos **mesmos** pixels somados, para a diferença não vir da forma de somar. A conta reproduz a Tabela 2 de Tang (experimento I B). Uma terceira constante é a de maior eficácia de sombra na validação.

**Resultado:** mudança no teste, em pontos; menor e maior entre os modelos. Entre parênteses, quantos intervalos excluem 0.

| Constante | Conjunto | BOA de sombra | Eficácia de sombra | BOA da máscara | Eficácia da máscara |
|---|---|---|---|---|---|
| Maior nota de sombra (1,3 a 1,9) | CloudSEN12+, 8 | +4,94 a +6,16 (8) | **−3,27 a −2,00 (8)** | −0,66 a −0,17 (7) | −1,63 a −0,58 (8) |
| | KappaSet, 4 | +2,70 a +2,95 (4) | **−4,37 a −3,15 (4)** | −0,94 a −0,50 (4) | −0,52 a +0,20 (1, queda) |
| Perda da máscara até 0,5 (0,3 a 0,7) | CloudSEN12+, 8 | +1,49 a +3,10 (8) | −0,23 a +0,16 (0) | 0,00 a +0,09 (2) | −0,08 a +0,08 (0) |
| | KappaSet, 4 | +1,48 a +1,70 (4) | −1,52 a −1,00 (4) | −0,22 a −0,08 (3) | +0,04 a +0,27 (3) |
| Maior eficácia (0,1 a 0,3) | CloudSEN12+, 8 | +0,68 a +1,63 (8) | +0,04 a +0,24 (3) | +0,01 a +0,05 (5) | 0,00 a +0,07 (1) |
| | KappaSet, 4 | +0,40 a +0,87 (4) | −0,69 a −0,26 (4) | −0,06 a −0,01 (2) | +0,06 a +0,09 (3) |

**Leitura:**
- As duas métricas são apresentadas como resposta à classe rara e dão sinais opostos para a mesma mudança. A métrica usada na escolha muda a constante: 1,3 a 1,9 com o BOA mediano, 0,1 a 0,3 com a eficácia. Parte dessa distância pode vir da mediana dos patches, porque a escolha pelo BOA somado não foi feita.
- A eficácia usa a precisão, por isso cobra a sombra falsa, que o BOA divide por todo o resto da imagem. O F1 já apontava para o mesmo lado (E13, E22).
- No KappaSet, até a constante de maior eficácia baixa a eficácia: também ela não se transfere.

**O que não diz:** que a eficácia é a métrica certa. Ela também embute um peso entre os erros.

**No artigo:** resposta curta a uma objeção e uma linha no material complementar.

**Fontes:** `results/trade-off-efficacy.csv`; código em `pipelines/trade_off.py`; ficha `literatura/fichas/tang-2024-eficacia.md`.

---

### E31. O que a constante gasta em cada faixa de céu limpo

**Data:** 31/12/2026. **Exploratório:** pedido por um agente que revisou o rascunho do artigo. Sem regra nem previsão, sem intervalo.

**Pergunta:** E26 comparou o preço de cada patch com um gasto só, o de todos os pixels. O gasto também muda de patch para patch?

**Como:** pixels limpos perdidos por contaminado recuperado, com a constante de maior nota de sombra, somados dentro de cada faixa. Média das seeds nas contagens.

| Céu limpo no patch | Patches | Preço mediano | Gasto, 8 modelos | Patches em que gasta mais que o preço |
|---|---|---|---|---|
| 0–10% | 97 | 0,05 | 0,45 a 0,66 | 78% a 95% |
| 10–25% | 127 | 0,19 | 1,15 a 1,89 | 91% a 98% |
| 25–50% | 187 | 0,54 | 1,74 a 2,44 | 79% a 89% |
| 50–75% | 146 | 1,65 | 1,41 a 2,33 | 42% a 65% |
| 75–100% | 152 | 6,09 | 1,66 a 2,57 | 14% a 28% |
| Todos com nota da máscara | 709 | 0,69 | 1,38 a 1,97 | 60% a 72% |

**Conclusão:** o gasto muda, mas muito menos que o preço. A explicação de E26 fica, agora medida e não só deduzida da fórmula.

**No artigo:** Tabela IV. O artigo também usa `results/trade-off-operating-points.csv`, com as notas de cada modelo sem constante e com as duas (Tabela II).

**Fontes:** `results/trade-off-spent-by-clear.csv`; código em `pipelines/trade_off.py`.

---

### E32. A constante em toda a máscara, em vez de só na sombra

**Data:** regra registrada em 31/12/2026, antes de rodar; rodou em 01/01/2027.

**Pergunta:** quem só usa a máscara de nuvem e sombra não precisa mexer na sombra: pode mover direto o limite entre limpo e o resto. Isso é melhor do que a constante só na sombra e do que a dilatação? E o que muda no KappaSet?

**De onde veio:** dois avaliadores do rascunho apontaram que faltava essa comparação. Um deles mostrou também um erro nosso. Com quatro classes, somar ln(preço) só à sombra não é a regra ótima, mesmo com probabilidades calibradas: com limpo 0,6, sombra 0,2 e nuvem fina 0,2, preço 2 pede mascarar (0,8 contra 0,6), mas ln 2 na sombra deixa o pixel limpo (0,4 contra 0,6). Então a frase do rascunho "as redes confiam demais no céu limpo" não segue do que foi medido.

**Já visto antes desta regra:** todos os resultados de E13 a E31, no mesmo teste. Em E27, a constante só na sombra empatou com a dilatação. As contagens salvas não servem para esta conta, porque guardam só a classe vencedora.

**Regra** `[SUGESTÃO DE IA]`:
1. **Três jeitos de mascarar mais**, todos com constantes de −4 a 4, passo 0,1:
   - *sombra*: a constante do artigo, só no log da probabilidade de sombra;
   - *todas as classes*: a mesma constante em nuvem grossa, nuvem fina e sombra, com a classe de maior valor. É igual a subtrair a constante do limpo;
   - *soma*: mascarar quando ln(p nuvem grossa + p nuvem fina + p sombra) + c ≥ ln(p limpo). Com probabilidades calibradas e preço λ, a melhor constante é ln λ.
   A dilatação de E27 entra como quarto jeito. Nos dois jeitos novos, o pixel que sai de limpo recebe a classe contaminada mais provável.
2. **Modelos e dados:** no CloudSEN12+, os oito modelos de E27, validação e teste. No KappaSet, as quatro redes de 13 bandas (entropia cruzada, 5 seeds) e o OmniCloudMask 1.0 e 2.0; as versões 3.0 e 4.0 treinaram com o KappaSet. Tudo o que se usa no KappaSet é escolhido na validação do CloudSEN12+.
3. **Mesmo céu limpo perdido (leitura principal):** cada jeito tira os mesmos pixels limpos que a constante de maior nota de sombra tira no teste; compara-se a contaminação que passa, em % dela, menos a da constante de sombra. Intervalo de 95% com regiões e seeds, com o pareamento refeito em cada reamostragem.
4. **Equivalência:** duas maneiras são equivalentes quando o intervalo inteiro fica dentro de ±0,5 ponto da contaminação. É cerca de um terço do que 20 m de dilatação removem (1,4 a 1,9). Intervalo que contém o 0 mas sai dessa margem é "inconclusivo", não "igual".
5. **Custo:** preço 1, 2 e 3, cada jeito escolhido na validação pelo menor custo. Testes: soma − sombra e soma − dilatação, com Holm sobre 48 testes no CloudSEN12+ e 36 no KappaSet. "Todas as classes" entra só como descrição.
6. **As duas notas:** a mudança da nota de sombra e da nota da máscara com cada jeito, na constante que tira na validação o mesmo céu limpo. Só estimativa e intervalo.
7. **Calibração:** a constante de menor custo com preço 2, 3, 5 e 10 contra ln(preço), na regra da soma. Só estimativa.
8. **As duas constantes do artigo no KappaSet,** agora também com o OmniCloudMask 1.0 e 2.0, com Holm sobre 24 testes.

**Previsões** `[SUGESTÃO DE IA]`:
1. com o mesmo céu limpo perdido, a soma deixa menos contaminação que a constante de sombra nos oito modelos do CloudSEN12+, com intervalo sem o 0 em pelo menos seis;
2. com preço 2 e 3, a soma custa menos que a dilatação em pelo menos cinco dos oito modelos, com diferença sustentada; com preço 1, em menos da metade;
3. a soma também baixa a nota da máscara, com intervalo sem o 0, em pelo menos seis dos oito, porque a causa é o céu limpo gasto em patches com pouco limpo, e não a classe que recebe a constante;
4. a soma sobe menos a nota de sombra do que a constante de sombra, nos oito modelos;
5. na regra da soma, a melhor constante na validação passa de ln(preço) em pelo menos cinco dos oito modelos com preço 2, ou seja, as redes confiam demais no limpo;
6. no KappaSet, a constante de maior nota de sombra baixa a nota da máscara no OmniCloudMask 1.0 e 2.0, com diferença sustentada.

**O que cada resultado muda no artigo, decidido antes:**
- se a soma deixar menos contaminação que a constante de sombra em pelo menos seis modelos, o artigo recomenda a soma para quem só usa a máscara e deixa a constante de sombra para quem precisa da classe;
- se também custar menos que a dilatação em pelo menos cinco modelos, com preço 2 ou 3, o artigo a recomenda no lugar da dilatação nesses preços; se custar mais, recomenda a dilatação;
- se todas forem equivalentes pela regra 4, o artigo diz que o jeito não importa, só o quanto se mascara;
- se a soma não baixar a nota da máscara, a explicação pelo preço do patch tem de ser revista antes da submissão;
- a frase sobre redes confiantes demais no limpo só volta se a previsão 5 se confirmar.

**Resultado,** em 01/01/2027. Sem constante, as máscaras do CloudSEN12+ são idênticas às salvas. No KappaSet, as 16 mudanças das quatro redes repetem as de E26.

Contaminação que passa, menos a da constante de sombra, com o mesmo céu limpo perdido (% da contaminação):

| Modo | CloudSEN12+ (8 modelos) | KappaSet (6 modelos) |
|---|---|---|
| Soma | **−0,09 a −0,59**; 7 intervalos abaixo de 0 | **−0,29 a −0,68**; 6 abaixo de 0 |
| Todas as classes | −0,04 a −0,51 | −0,02 a −0,56 |
| Dilatação | −0,23 a +0,08; 8 equivalentes (±0,5) | −0,10 a +0,26; 6 equivalentes |

Custo da soma menos o da dilatação, em % do custo da dilatação:

| Preço | CloudSEN12+ | KappaSet |
|---|---|---|
| 1 | −2,5 a −0,1; 3 de 8 sustentadas | −2,2 a +2,5; 4 a favor da soma, 2 contra (OmniCloudMask 1.0 e 2.0) |
| 2 | −7,0 a +0,5; 3 de 8 | −11,1 a −3,1; 6 de 6 |
| 3 | −12,9 a −2,7; 7 de 8 | −19,7 a −12,5; 6 de 6 |

**Previsões:**

| # | Previsão | Resultado |
|---|---|---|
| 1 | A soma deixa menos contaminação que a sombra | **Confirmada:** nos oito, sete com intervalo sem o 0 |
| 2 | Custa menos que a dilatação com preço 2 e 3, em cinco ou mais | **Em parte:** sete com preço 3, três com preço 2. Com preço 1, três, como previsto |
| 3 | Também baixa a nota da máscara | **Confirmada:** −0,55 a −2,01, sete intervalos abaixo de 0 |
| 4 | Sobe menos a nota de sombra | **Confirmada** nos oito: +0,9 a +2,0 contra +3,5 a +4,5 |
| 5 | A melhor constante da soma passa de ln 2 em cinco ou mais | **Falhou:** dois. A distância até ln(preço) vai de −0,59 a +0,11 com preço 2 |
| 6 | No KappaSet, a constante de sombra baixa a máscara no OmniCloudMask 1.0 e 2.0 | **Confirmada:** −4,02 [−5,15; −2,86] e −3,42 [−4,26; −2,58] |

**Conclusão:** pela regra escrita antes, o artigo passa a recomendar a soma para quem só usa a máscara, no lugar da constante de sombra e, com preço 3, no lugar da dilatação. A constante de sombra fica para quem precisa da classe. A explicação pelo preço do patch se mantém. A frase sobre redes confiantes demais no limpo não volta.

**Limites:** a soma não foi testada na composição (E29). A margem de ±0,5 foi escrita depois de ver a dilatação no CloudSEN12+ (E27), mas antes de vê-la no KappaSet.

**Fontes:** `results/joint-*.csv`; `fig5.pdf`.

**Onde roda:** `notebooks/05_l1c13_training/joint_molab.py`, no molab, com GPU. Código em `src/cloudband/pipelines/joint.py`.

---

### E33. Contas pedidas pelos avaliadores, com os dados salvos

**Data:** 31/12/2026. **Exploratório:** pedido depois de os resultados serem vistos. Sem regra nem previsão.

**Perguntas:** (a) as duas notas discordam entre as versões publicadas do OmniCloudMask, como distribuídas? (b) a constante também baixa a máscara nas redes treinadas por 60 épocas? (c) o preço do patch, sozinho, diz se a máscara dele sobe ou desce?

**a) Versões publicadas, duas a duas.** Mais nova menos mais antiga, em pontos; Holm sobre 12 testes:

| Par | Nota de sombra | Nota da máscara |
|---|---|---|
| 2.0 − 1.0 | +0,28 [−0,13; 0,84] | **−0,88 [−1,20; −0,39]** |
| 3.0 − 1.0 | **+1,16 [0,45; 1,48]** | +0,28 [−0,07; 0,82] |
| 4.0 − 1.0 | **+1,02 [0,28; 1,37]** | **+0,70 [0,34; 1,24]** |
| 3.0 − 2.0 | **+0,88 [0,14; 1,15]** | **+1,16 [0,77; 1,59]** |
| 4.0 − 2.0 | +0,74 [−0,04; 1,04] | **+1,58 [1,17; 2,01]** |
| 4.0 − 3.0 | −0,14 [−0,56; 0,25] | **+0,43 [0,12; 0,69]** |

Em negrito, as diferenças sustentadas. Em nenhum par as duas notas vão para lados opostos com sustentação. Só o par 2.0 − 1.0 tem os sinais opostos com a sombra subindo, e a subida não se sustenta. **O artigo não pode dizer que o efeito já trocou uma classificação publicada.**

**b) 60 épocas, seed 0,** com a constante escolhida na validação das próprias redes:

| Rede | Constante | Sombra | Máscara |
|---|---|---|---|
| OCM | 1,2 | +3,50 [2,99; 3,96] | −0,68 [−1,29; −0,05] |
| regnety | 1,6 | +3,59 [2,78; 4,24] | −1,49 [−2,75; −1,09] |
| convnext | 1,7 | +4,23 [3,59; 4,86] | −1,28 [−2,08; −0,71] |
| Swin | 2,0 | +3,00 [2,39; 3,48] | −1,87 [−2,41; −1,35] |

O efeito continua. Intervalo só com as regiões, porque há uma seed.

**c) O preço do patch.** Supondo que o modelo gasta o mesmo em todo patch, o preço (limpo ÷ contaminado) acerta o sinal da mudança da máscara em 79% a 83% dos patches que mudam. Responder sempre o sinal mais comum acerta 65% a 74%. A correlação de postos entre o preço e a mudança é de 0,69 a 0,72.

**Fontes:** `results/trade-off-version-pairs.csv`, `trade-off-long-training.csv` e `trade-off-price-predicts.csv`; código em `pipelines/trade_off.py`.

---

### E34. Modelos publicados de outras famílias, e a soma na imagem sem nuvem

**Data:** regra registrada em 02/01/2027, antes de rodar.

**Perguntas:** (a) a constante de sombra também sobe a nota de sombra e baixa a da máscara em outras redes publicadas? (b) entre modelos publicados, as duas notas chegam a dar vencedores diferentes? (c) a soma de E32 também é melhor que a constante de sombra e que a dilatação na imagem sem nuvem de E29?

**De onde veio:** na segunda avaliação do rascunho (02/01/2027), os quatro agentes deram a novidade como o ponto mais fraco. Todos os modelos do artigo são nossos ou do OmniCloudMask, e a soma, que o artigo passou a recomendar, não foi testada no uso.

**Já visto antes desta regra:** todos os resultados de E01 a E33. Das outras famílias, nenhuma nota foi calculada aqui; só se leram o código, as licenças e os dados de treino. [Luo 2025](literatura/fichas/luo-2025-swin-unet.md) relata que o CloudS2Mask tem F1 de sombra maior e F1 de céu limpo menor que a rede deles.

**Modelos conferidos antes:**

| Modelo | O que há | Licença | Treino e risco de favorecimento no nosso teste |
|---|---|---|---|
| UNetMobV2 V1 e V2 ([pesos](https://huggingface.co/isp-uv-es/cloudsen12_models)) | Probabilidades, 13 bandas L1C | CC BY-NC 4.0 | Da equipe do CloudSEN12. A V1 serviu de referência na revisão dos rótulos do CloudSEN12+, o que pode favorecê-la. A página não diz que splits a V2 usou |
| DTACSNet (`dtacs4bands`, mesma página) | Probabilidades, B08, B04, B03 e B02 | CC BY-NC 4.0 | Treino no CloudSEN12 |
| CloudS2Mask ([código e pesos](https://github.com/DPIRD-DMA/CloudS2Mask)) | Probabilidades, 13 bandas L1C | MIT | CloudSEN12, KappaSet e outros. Dos 12.135 patches extras que os autores publicam, nenhum é de um produto do nosso teste, e 10 dos 975 patches do teste têm algum no mesmo quadrado de 110 km. Luo 2025 diz que o treino incluiu o teste do CloudSEN12+; o resumo do artigo original usa esse mesmo teste para avaliar. Não dá para decidir daqui |
| SEnSeIv2, Sen2Cor | Só a máscara pronta (`cloudsen12-extra`) | A do CloudSEN12+ | SEnSeIv2: treino com vários conjuntos, CloudSEN12 entre eles. Sen2Cor: regras físicas |
| Fmask 4 e KappaMask L1C e L2A | Só a máscara pronta ([CloudSEN12-high](https://huggingface.co/datasets/csaybar/CloudSEN12-high)) | CC BY-NC 4.0 | Fmask: regras físicas. KappaMask: treino no KappaSet, não no CloudSEN12 |

Ficam de fora: s2cloudless, QA60, Cloud Score+ e CD-FCNN, que não têm classe de sombra; `landsat30`, feito para 30 m; e a entrada `cloudsen12`, versão anterior da mesma rede.

**Regra** `[SUGESTÃO DE IA]`:
1. **Inferência:** cada rede como os autores a distribuem, com a configuração padrão. UNetMobV2 e DTACSNet recebem a reflectância (número ÷ 10.000). O CloudS2Mask roda a 10 m, com um modelo só e sem aumento no teste. Todas com borda espelhada até 512 pixels.
2. **Conferência:** a máscara da UNetMobV2 V1 e da V2 feita aqui contra a que acompanha o conjunto, nas três classes. Menos de 95% de pixels iguais é erro de entrada, e nada abaixo vale. Toda rede com probabilidades tem de passar de 80 de nota mediana em nuvem.
3. **(a) Constante:** nas quatro redes com probabilidades, a constante de maior nota de sombra na validação, lida no teste, nas duas notas. Intervalo com regiões, teste de troca, Holm sobre 8. Também a soma contra a constante de sombra com o mesmo céu limpo perdido, como em E32 (estimativa e intervalo).
4. **(b) Vencedores:** os 13 modelos publicados, como distribuídos: OmniCloudMask 1.0 a 4.0, as quatro redes de (a) e as cinco máscaras prontas. As duas notas de cada um no teste e a diferença em cada um dos 78 pares, com Holm sobre 156. Um par é "oposto" quando as duas notas vão para lados diferentes e as duas diferenças se sustentam. Cada par é lido nos patches que os dois modelos têm.
5. **Classes das máscaras prontas:** Sen2Cor 3 = sombra, 8, 9 e 10 = nuvem; KappaMask 2 = sombra, 3 e 4 = nuvem; Fmask 2 = sombra, 4 = nuvem; SEnSeIv2 como o CloudSEN12 (1 e 2 = nuvem, 3 = sombra). O resto é limpo. O SEnSeIv2 não tem os códigos documentados na página: se houver código fora de 0 a 3, ele fica de fora.
6. **Ordem dos patches:** o CloudSEN12-high não traz os nomes ao lado das matrizes. Cada linha é ligada ao patch com a anotação mais parecida, com pelo menos 90% de pixels iguais. Linhas sem par ficam de fora. Se menos de 80% dos patches com alguma nota tiverem par, essas três máscaras saem.
7. **(c) Imagem sem nuvem:** a composição e a distância de E29, agora também com a soma, com constantes de −2 a 2. Doze modelos: os oito de E29 e as quatro redes de (a).
   - *Principal:* a soma menos a constante de sombra, e a soma menos 20 m de dilatação, cada uma com o mesmo céu limpo perdido no teste. Estimativa e intervalo de 95%, com o pareamento refeito em cada reamostragem.
   - *Contra nenhuma constante:* a soma na constante que, na validação, perde o céu limpo que a constante de sombra perde. Teste de troca por região, Holm sobre 12.
   - Tudo se repete contra a referência com a máscara do anotador alargada em 20 m.

**Previsões** `[SUGESTÃO DE IA]`:
1. a constante sobe a nota de sombra, com diferença sustentada, nas quatro redes;
2. ela baixa a nota da máscara, com diferença sustentada, em pelo menos três das quatro;
3. com o mesmo céu limpo perdido, a soma deixa menos contaminação que a constante de sombra em pelo menos três das quatro, com intervalo sem o 0;
4. há pelo menos um par oposto, e o CloudS2Mask está nele;
5. na imagem, com o mesmo céu limpo perdido, a soma fica mais perto da referência que a constante de sombra em pelo menos dez dos doze modelos, com intervalo sem o 0 em pelo menos seis;
6. contra 20 m de dilatação, a soma fica mais perto em pelo menos sete, com intervalo sem o 0 em menos da metade;
7. mesmo assim, a soma afasta a imagem da referência, contra nenhuma constante, em pelo menos nove dos doze.

**O que cada resultado muda no artigo, decidido antes:**
- se 1 e 2 se confirmarem, o artigo diz que o efeito aparece em redes de três grupos (o nosso, o do OmniCloudMask e CloudS2Mask, que têm o mesmo primeiro autor, e o do CloudSEN12); se a máscara cair em menos de três das quatro, o resumo passa a limitar o efeito às redes nossas e ao OmniCloudMask;
- se houver par oposto, o artigo diz que a coluna escolhida muda o vencedor entre modelos publicados e dá o nome do par; se não houver, diz isso no mesmo lugar em que hoje fala só das versões do OmniCloudMask;
- um par oposto que só exista com a UNetMobV2 V1 ou com o CloudS2Mask leva junto a ressalva de favorecimento da tabela acima;
- se a soma ficar mais perto que a constante de sombra em dez ou mais, a recomendação da soma vale também para compor imagens; se ficar mais longe em sete ou mais, o artigo limita a recomendação à contagem de pixels;
- se a soma também afastar a imagem contra nenhuma constante em nove ou mais, o artigo mantém o aviso de E29: para compor com várias datas, não mascarar mais do que a rede já mascara.

**Resultado,** em 02/01/2027. Conferências: a UNetMobV2 V1 rodada aqui dá 97,9% de pixels iguais à máscara publicada, e a V2, 96,8%. Nota de nuvem das quatro redes: 91,6 a 93,1. As máscaras das doze composições são idênticas às das contagens. No CloudSEN12-high, 734 dos 975 patches acharam a sua linha; os outros têm uma classe só, ou ficaram sem par. Recalculada aqui com as contagens salvas, a tabela da constante sai idêntica à do notebook.

**(a) A constante nas quatro redes** (Holm sobre 8):

| Rede | Constante | Sombra | Máscara | Soma − sombra, contaminação com o mesmo limpo perdido |
|---|---|---|---|---|
| UNetMobV2 V1 | 1,4 | **+4,04 [3,37; 4,92]** | **−1,21 [−1,77; −0,51]** | −0,35 [−0,58; −0,12] |
| UNetMobV2 V2 | 1,7 | **+3,55 [2,78; 4,47]** | **−1,74 [−2,39; −1,16]** | −0,21 [−0,40; −0,03] |
| DTACSNet | 1,5 | **+5,57 [4,57; 6,89]** | **−1,88 [−3,23; −1,30]** | −1,71 [−2,18; −1,26] |
| CloudS2Mask | 1,6 | **+2,78 [2,19; 3,55]** | **−0,69 [−1,17; −0,27]** | −0,16 [−0,28; −0,03] |

**(b) Treze modelos como distribuídos.** Nenhum dos 78 pares é oposto com sustentação; 59 diferenças de sombra e 61 de máscara se sustentam. Melhores em sombra: CloudS2Mask 91,2, SEnSeIv2 90,5 e OmniCloudMask 3.0 90,5. Na máscara: SEnSeIv2 92,3, OmniCloudMask 4.0 92,3 e 3.0 91,8. Bem abaixo, nas duas: KappaMask L1C (75,1 e 81,8), Fmask 4 (72,6 e 81,5), KappaMask L2A (65,2 e 75,6) e Sen2Cor (50,7 e 67,5).

**(c) Imagem sem nuvem,** em milésimos de reflectância, doze modelos:

| Comparação | Diferença | Intervalos |
|---|---|---|
| Soma − constante de sombra, mesmo limpo perdido | −0,7 a −0,1, negativa nos doze | 5 abaixo de 0 |
| Soma − 20 m de dilatação | −0,4 a 0,0, negativa nos doze | 1 abaixo de 0 (DTACSNet) |
| Soma − 20 m, com a referência alargada em 20 m | −0,2 a +0,6, positiva em onze | 10 acima de 0 |
| Soma − nenhuma constante | +0,5 a +1,2, positiva nos doze | 6 sustentadas |
| O mesmo, com a referência alargada | −0,3 a +0,5 | 0 sustentadas |

**Previsões:**

| # | Previsão | Resultado |
|---|---|---|
| 1 | A constante sobe a sombra nas quatro redes | **Confirmada** |
| 2 | Baixa a máscara em três ou mais | **Confirmada:** nas quatro |
| 3 | A soma deixa menos contaminação em três ou mais | **Confirmada:** nas quatro; em duas (V2 e CloudS2Mask) o intervalo cabe em ±0,5 |
| 4 | Há par oposto, com o CloudS2Mask | **Falhou:** nenhum par |
| 5 | Na imagem, a soma ganha da constante de sombra em dez ou mais, seis sem o 0 | **Em parte:** doze, mas só cinco sem o 0 |
| 6 | Ganha de 20 m de dilatação em sete ou mais, sem o 0 em menos da metade | **Confirmada:** doze, e um. Mas o lado muda com a referência alargada |
| 7 | Afasta a imagem contra nenhuma constante em nove ou mais | **Confirmada:** doze |

**Exploratório, pensado depois de ver o resultado:**
- *Com a constante, o vencedor muda.* Sete das oito redes publicadas com probabilidades passam ao **primeiro lugar em sombra** entre os treze quando recebem a constante e as outras ficam como distribuídas. Na máscara, caem para 7º a 9º. (O CloudS2Mask já era o primeiro em sombra; os outros seis, não.) A exceção é a DTACSNet, que vai de 9º a 5º em sombra. Em 96 comparações entre um modelo com a constante e outro sem, **36 têm vencedores opostos nas duas notas, com as duas diferenças sustentadas** (Holm sobre 192). Em 26 delas, o modelo estava atrás em sombra antes da constante.
- *A causa, testada.* Se os patches com até 50% de céu limpo ficam sem a constante e os outros a recebem, a nota da máscara **sobe** 0,2 a 0,5 nos doze modelos, em vez de cair 0,7 a 2,7 (dez intervalos acima de 0). Se só os patches com mais de 75% de limpo ficam sem ela, a queda aumenta (107% a 157% do total).
- *O resto se repete nas quatro redes:* constante limitada de 0,4 a 0,8, com sombra +1,9 a +2,6 e máscara −0,11 a +0,21, sem queda sustentada; por pixels somados, a máscara muda −0,38 a +0,42; a constante passa a valer a pena com preço de 0,9 a 1,5. O preço acerta o sinal em 68% a 79% dos patches, contra 62% a 72% da resposta mais comum.

**Conclusão:** pela regra escrita antes, o artigo diz que o efeito aparece em redes de três grupos. Diz também que, como distribuídos, os modelos publicados não trocam de posição entre as duas notas. A frase nova é que **basta a constante para criar a troca**. A recomendação da soma fica para quem conta pixels: na imagem, o ganho sobre a constante de sombra é pequeno, o ganho sobre a dilatação depende da referência, e o aviso de E29 continua (para compor com várias datas, não mascarar mais do que a rede já mascara).

**Limites:** UNetMobV2 V1 serviu de referência na revisão dos rótulos, e não se sabe se o CloudS2Mask viu parte do teste. Isso pode mudar o nível de cada um, mas não a mudança causada pela constante dentro do mesmo modelo. Fmask e KappaMask são lidos em 734 patches.

**Fontes:** `results/families-*.csv`, `trade-off-held.csv`.

**Onde roda:** `notebooks/05_l1c13_training/families_molab.py`, no molab, com GPU. Código em `src/cloudband/pipelines/families.py`.

---

### E35. Contas pedidas na terceira avaliação do rascunho

**Data:** 02/01/2027. Tudo exploratório, com contagens já salvas; nenhum modelo foi rodado.

**De onde veio:** quatro avaliadores novos leram o rascunho depois de E34. Duas críticas mudaram o que o artigo diz:
- a frase "nenhum par tem vencedores opostos" estava errada sem a palavra *sustentados*. Em 8 dos 78 pares, quem ganha em sombra perde na máscara; nenhum tem as duas diferenças sustentadas depois de Holm. No par CloudS2Mask × SEnSeIv2, os dois intervalos excluem o 0 antes da correção;
- dar a constante a um modelo e deixar os outros sem ela favorece esse modelo. Falta comparar todos com a constante.

**1. Todas as redes com a sua constante** (8 redes publicadas com probabilidades, 28 pares, Holm sobre 56 em cada leitura):

| | Como distribuídas | Cada uma com a sua constante |
|---|---|---|
| Sombra, diferença mediana entre duas redes | 1,09 | **0,56** |
| Sombra, faixa das sete melhores | 2,09 | 1,19 |
| Máscara, diferença mediana entre duas redes | 0,73 | **1,55** |
| Máscara, faixa das mesmas sete | 1,58 | 2,67 |
| Pares com vencedores diferentes nas duas notas | 7 | 8 |
| Desses, com as duas diferenças sustentadas | 0 | 3 |

Os três pares são OmniCloudMask 1.0 × UNetMobV2 V1 e OmniCloudMask 2.0 × UNetMobV2 V1 e V2. A constante quase não muda quantas vezes as notas discordam. O que ela faz é aproximar as redes em sombra e afastá-las na máscara. Parte da aproximação pode vir de haver menos espaço perto do topo da nota.

**2. A decomposição por céu limpo, com sorteio.** Tirar a constante dos 411 patches com até 50% de céu limpo faz a nota da máscara subir 0,2 a 0,5 (E34). Tirá-la de 411 patches sorteados deixa uma queda de 0,26 a 0,84, na média de 1.000 sorteios. Isso mede de onde a queda vem; não é um teste independente da causa, porque a conta do preço já diz onde a máscara tem de perder.

**3. A escolha da constante limitada, repetida.** Com a escolha refeita em cada reamostragem, o intervalo da nota da máscara desce até −0,5 a −1,4 no CloudSEN12+ (12 modelos) e −1,5 a −2,1 no KappaSet (4).

**4. Com os pixels somados.** A constante de maior acurácia balanceada é de 1,9 a 2,9 em sombra, perto do esperado pela raridade (2,24), e de 0,2 a 1,1 na máscara (esperado 0,11). Portanto é a mediana dos patches, e não a regra de quatro classes, que puxa a constante de sombra para 1,3 a 1,9. O F1 da máscara muda −0,64 a +0,73 com a constante maior e cai em 11 dos 12 modelos.

**5. KappaSet.** As redes já chamam sombra demais como treinadas (1,24 a 1,30 vez a área anotada); a constante leva a 2,0 a 2,2 vezes e tira 9 a 11 pontos de F1 de sombra. Reamostrando quadrados de 110 km em vez de produtos, a queda da máscara continua com intervalo abaixo de 0 nas quatro redes.

**O que não foi feito:** a nota da máscara no KappaSet sem os 152 produtos que dividem quadrado com o treino ou a validação do CloudSEN12+. A lista deles não está nos dados salvos aqui. O artigo diz isso nos limites.

**Fontes:** `results/families-tuned.csv`, `families-choice.csv`, `families-path.csv`, `trade-off-held-at-random.csv`, `trade-off-pooled.csv`, `kappaset-mask-by-square.csv`. Código: `table_tuned` em `pipelines/families.py`; `table_choice`, `table_held_at_random` e `table_pooled` em `pipelines/trade_off.py`.

---

## 3. Decisões que mudam o que foi testado

| Data | Decisão | Motivo | Registro |
|---|---|---|---|
| 29/10/2026 | Teste principal só L1C; L2A como resultado secundário | O L2A são as mesmas cenas; somar inflaria o teste pareado | ADR-0023 D5 |
| 31/10/2026 | Protocolo v2: aumentos do OCM e validação a 10 m | Ver E03 | ADR-0023 rev. 2 |
| 15/11/2026 | Não retreinar os modelos R-G-NIR depois da correção do recorte | Defeito igual para as duas arquiteturas; teste lido com o recorte certo | D17, L1 |
| 20/11/2026 | Experimento de 13 bandas só em L1C, primeira camada adaptada pelo timm | O L2A não tem B10 | D18, L2 |
| 22/11/2026 | Receita da v1.0 do OCM, sem a interpolação aleatória da v2.0 | A interpolação aleatória não está no artigo | D14, D16, PR #29 |
| 28/11/2026 | RegNetZ com a receita do repositório anterior, não com a ADR-0023 | Objetivo era reproduzir o resultado antigo | D19 |
| 10/12/2026 | Chamar os pesos distribuídos de "OmniCloudMask X (biblioteca)" | Os números são nossos, rodando a biblioteca, e não do artigo | PR #44 |
| 13/12/2026 | Experimento de perda `l1c13-ft`: Focal Tversky no lugar da entropia cruzada, o resto igual ao `l1c13` | Medir o efeito só da perda, que a RegNetZ misturava com a receita | D21 |
| 13/12/2026 | Remover a U-Net + RegNetZ-D8 do código e da avaliação | A receita dela mistura perda, arquitetura e treino; o `l1c13-ft` isola a perda | D19, D21 |
| 13/12/2026 | Experimento `rgb`: OCM, Swin e DINOv3 ViT-L/16 (satélite) + UPerNet em B04, B03 e B02, só L1C | Comparar o DINOv3 com as mesmas bandas; ele só lê RGB | D22 |
| 23/12/2026 | Incluir o DINOv3 ConvNeXt-L web no `rgb`, ao lado do ViT-L de satélite | No CloudSEN12 do GEO-Bench-2 o ViT-L satélite está entre os piores e o ConvNeXt-L web é o melhor (`literatura/fichas/simumba-2025-geo-bench-2.md`) | D22 |

---

## 4. Resultados descartados ou substituídos

| O quê | Por quê | Substituído por |
|---|---|---|
| Todas as runs e buscas de LR do protocolo v1 | Aumentos não aplicados e validação reamostrada (E03) | Runs `-v2` |
| Runs do convnext treinadas a 3e-3 antes da busca própria dele | A busca deu outro LR (ADR-0023 D2) | convnext a 3e-4 |
| Contagens e figuras sem `crop2` no nome | Recorte errado (E05) | Contagens `phase2-v2-crop2-*` |
| CloudSEN12+ da Fase 0 (94,32 / 93,91 / 88,02) | Pixels somados e recorte antigo | BOA mediano por patch com recorte corrigido (E06) |

---

## 5. Ainda não testado

O que já foi proposto e ainda não rodou. O desenho de cada item está em `artigos/artigo-1-avaliacao-cloudsen12.md`.

| Item | Pergunta | Precisa de treino? |
|---|---|---|
| RGB com DINOv3 (`rgb`, pronto para treinar; ConvNeXt-L web incluído em 23/12/2026) | Com as mesmas três bandas, os DINOv3 (ViT-L satélite e ConvNeXt-L web), todos treinados com LR por camada, superam OCM e Swin? (D22) | Sim, 25 runs e 30 candidatos de LR |
| R-G-NIR só L1C com recorte corrigido | Isolar o efeito das bandas (LIMITATIONS L2) e o efeito do recorte (L1) | Sim |
| Validação externa no PixBox | As conclusões valem no PixBox S2 e no PixBox L8 (só R-G-NIR)? | Não, só inferência |
| n = 57 do projeto anterior | De onde vinha o n da faixa clear 0–10%? (E05) | Não |
| Estudo de bandas e foundation model | Qual a melhor combinação de três bandas? Um modelo RGB grande compensa a falta do NIR? | Sim (dissertação) |
