# Artigo 1: em sombra, o ponto de operação explica o ranking no CloudSEN12+

Revisão de 24/12/2026, depois da validação externa no KappaSet (E14), que confirma a tese. **A tese mudou em 23/12, com o
E13.** A anterior era "a perda decide o ranking entre
arquiteturas". O E13 mostrou que, em BOA, a perda e a arquitetura mudavam sobretudo o ponto de operação.

**Veredito:** pronto com pendências. O resultado central está completo e se repete no KappaSet. Faltam a leitura das referências e a
escrita; nada obrigatório exige treino novo.

**Ideia central:** este artigo mostra a quem compara ou escolhe modelos de máscara de nuvem que, no CloudSEN12+, as diferenças de
BOA em sombra entre arquiteturas e entre perdas são em grande parte diferenças de ponto de operação, e que o BOA mediano por patch
premia prever sombra demais. A base é uma comparação controlada (4 redes × 2 perdas × 5 seeds, mesmo protocolo) em que cada
modelo é relido no mesmo ponto de operação, escolhido na validação. Isso importa porque um viés constante, sem treino, muda o BOA
mediano em cerca de 4 pontos, mais que qualquer troca de rede ou de perda que testamos.

**Tipo, leitor e veículo:** comparação de modelos com foco em avaliação; leitores de sensoriamento remoto e de visão
computacional aplicada. **Veículo: IEEE JSTARS** (justificativa na seção 6).

**Extensão:** cerca de 7.000 palavras, formato de duas colunas do IEEE, resumo de 150 a 250 palavras.

**Suposições:**
- artigo em inglês;
- resultado principal nas 13 bandas em L1C, que treinaram com o recorte corrigido;
- R-G-NIR como material complementar, com a limitação L1 declarada.

Título provisório: "Operating points, not architectures: what shadow scores on CloudSEN12+ measure"

Títulos alternativos:
- "What a cloud-shadow benchmark rewards: operating points, losses and metrics on CloudSEN12+"
- "Same separation, different threshold: a controlled evaluation of cloud-shadow segmentation"

---

## 1. O que já temos e o que falta

### Já temos

| Resultado | Números | Onde |
|---|---|---|
| Comparação controlada com entropia cruzada, 13 bandas | OCM − Swin por ROI: sombra +0,78 [0,42; 1,15], p < 0,0001; clear +0,25; cloud +0,32 | E07 |
| A mesma comparação em R-G-NIR (complementar) | OCM − Swin em sombra +1,73 por ROI | E06 (recorte antigo, L1) |
| Ablação da perda nas 4 redes | Focal Tversky − entropia cruzada em sombra: +0,93 (OCM) a +2,83 (Swin) por ROI; clear e cloud ~−0,5 | E11 |
| A troca precisão × revocação | Sombra: revocação +2 a +6,5; precisão −5 a −7; F1 igual (Swin, 79,13 → 79,00) ou menor (OCM, 79,58 → 78,12) | E11, `class-metrics-l1c13-ce-vs-ft.csv` |
| O ranking muda com a perda | Com Focal Tversky, OCM − Swin em sombra = −1,12 [−1,60; −0,68], p 0,004; diferença mediana −0,10; OCM vence em 48% das ROIs | E11 |
| Cauda e falhas completas | O Swin com Focal Tversky tem a melhor cauda de sombra e 0,30% de falhas completas, contra 0,80% com entropia cruzada | E09, E11 |
| Referência externa ao protocolo | OmniCloudMask 1.0 a 4.0 no mesmo teste | E06 |
| **Perda × arquitetura, testada diretamente** | A Focal Tversky muda OCM − Swin em sombra em −1,90 ponto de BOA por ROI, IC com ROIs e seeds [−2,63; −1,19]; em F1 agregado, −1,33 [−2,27; −0,38] | E12 |
| **Inversão por seed** | Com uma seed por modelo, o vencedor OCM × Swin em sombra muda em 32% das escolhas (entropia cruzada) e 4% (Focal Tversky) | E12 |
| **Concordância entre métricas** | Em sombra, τ entre BOA mediano e F1 = −0,21 nas 8 redes; o 1º em BOA (Swin, Focal Tversky) é o 3º em F1, e o 1º em F1 (OCM, entropia cruzada) é o 5º em BOA | E12 |
| **Tabelas exatas** | Precisão, revocação, F1 e IoU dos 16 modelos | E12, `class-metrics-all-models-l1c-test.csv` |
| **Focal Tversky no mesmo ponto de operação** | Na mesma revocação, a precisão da Focal Tversky é menor no OCM (−2,54 [−3,73; −1,30]) e no convnext (−1,96), e inconclusiva na regnety e no Swin; nenhuma rede separa melhor com ela | E13 |
| **OCM − Swin no mesmo ponto de operação** | Com entropia cruzada, +0,78 vira 0,00 [−0,49; 0,48] a 80% de revocação | E13 |
| **O BOA mediano premia excesso de sombra** | Um viés constante leva o OCM de 89,8 a 93,5 de BOA mediano, com a precisão indo de 82% a 65% e o F1 de 79,6 a 75,7 | E13 |
| **Validação externa, KappaSet** (9.237 sub-tiles, 1.077 produtos) | O viés do CloudSEN12+ sobe o BOA mediano do OCM de 90,6 para 92,1 e derruba o F1 de 66,0 para 56,9; OCM − Swin com entropia cruzada = +0,29 [−0,14; 0,73]; a Focal Tversky perde ~2 pontos de F1 nas quatro redes e não separa melhor em nenhuma; τ entre BOA mediano e F1 = −0,36 | E14 |
| Protocolo auditado | Divisão por ROI sem vazamento; LR e checkpoint escolhidos na validação; defeito do recorte corrigido | E02, E03, E05 |

### Falta, em ordem (só o item 3, opcional, exige treino)

| # | O quê | Para quê | Custo |
|---|---|---|---|
| 1 | **PixBox S2.** Elo com os números publicados do OCM. Por ser amostra pontual, não testa o BOA por patch, que é o centro do argumento `[SUGESTÃO DE IA: passar a opcional depois do E14]` | Responde a "como isso se compara ao que já foi publicado" | Só inferência; recomendado, não bloqueia |
| 2 | Ler na íntegra as referências marcadas, começando por Bice 2021 e PANGAEA (Nordström 2023 e GEO-Bench-2 já lidos, em `docs/literatura/`); aprofundar a busca sobre limiar em máscaras de nuvem | Ver seção 2 | |
| 3 | **Sensibilidade ao orçamento de épocas** `[SUGESTÃO DE IA]`. Uma seed de OCM (duas redes) e Swin, com cada perda, com o dobro de épocas | Responde a "subtreinado": a melhor época ficou no fim nas 15 runs com Focal Tversky | 6 treinos; recomendado, não bloqueia |

Complementos baratos, mantidos do plano de 10/12:
- **Tolerância de borda:** recalcular as métricas sem uma faixa de 1 a 2 pixels em volta das bordas do rótulo. Mostra que fração dos erros de sombra, e da troca da Focal Tversky, está em bordas ambíguas.
- **Custo:** parâmetros, FLOPs e patches por segundo.
- **Recurso aberto:** contagens de confusão por patch de todos os modelos, seeds e perdas, mais o código de avaliação.

Conjuntos externos (detalhes do plano de 10/12):
- **PixBox S2:** 17.351 pixels de especialista em 29 produtos L1C, 28 disponíveis (D11). Tem 1.246 pixels de sombra, 361 deles também nuvem. Sobreamostra casos difíceis. É o elo com os números publicados do OCM. Limites: amostra pontual, sem BOA por patch nem cauda. `[A VERIFICAR]` se traz as 13 bandas.
- **PixBox L8:** 18.830 pixels em 11 produtos; só os modelos R-G-NIR rodam.
- **KappaSet:** feito (E14). 9.251 sub-tiles S2 L1C com máscaras densas e as 13 bandas, licença CC BY 4.0. Dois produtos repetidos do
  CloudSEN12+ ficaram fora. A 3.0 e a 4.0 treinaram nele e não entram. Diferenças de rótulo e reamostragem em D23.
- **Reserva:** Sentinel-2 Cloud Mask Catalogue ([Zenodo](https://doi.org/10.5281/zenodo.4172870)).

---

## 2. Literatura (o que muda em relação ao plano de 10/12)

- **Perda em nuvem.** Trabalhos que propõem perdas para nuvem e sombra comparam a perda dentro do próprio modelo
  `[A VERIFICAR: se repetem com várias seeds]`: a Filtered Jaccard Loss ([Mohajerani 2021](https://doi.org/10.1109/JSTARS.2021.3070786), não lido na
  íntegra) e a Lovász no CLiSA ([arXiv 2311.17475](https://doi.org/10.48550/arXiv.2311.17475), preprint, não lido na
  íntegra). Não encontrei estudo que troque só a perda entre arquiteturas, com várias seeds, e mostre o ranking mudar.
  Busca feita na web e no OpenAlex em 10 e 23/12/2026; isso não prova ineditismo.
- **Limiar e perda já foram ligados na imagem médica, e o artigo precisa partir daí.** Nordström et al.
  ([arXiv 2304.04116](https://doi.org/10.48550/arXiv.2304.04116), preprint; [ficha](../literatura/fichas/nordstrom-2023-limiar-marginal.md)) mostram que a entropia cruzada com o
  limiar certo iguala ou supera a soft-Dice. Bice et al. ([2021](https://doi.org/10.1002/acm2.13331), não lido na íntegra) mostram que o
  limiar de 0,5 costuma ser ruim e que somar uma perda Dice reduz a sensibilidade a ele. Portanto, **"a Focal Tversky só move o
  limiar" não é uma novidade geral**. O que não encontrei: isso em nuvem e sombra, com a Focal Tversky, e aplicado ao ranking
  entre arquiteturas e à métrica do benchmark. Busca na web em 23/12/2026; não prova ineditismo.
- **O trabalho mais próximo é o GEO-Bench-2** ([Simumba 2025](https://doi.org/10.48550/arXiv.2511.15658), preprint;
  [ficha](../literatura/fichas/simumba-2025-geo-bench-2.md), lido na íntegra). Ele inclui o CloudSEN12+ com os mesmos 535 patches de
  validação e 975 de teste, mas só 4.000 de treino (nós usamos 8.490), busca hiperparâmetros por modelo e retreina com 5 seeds.
  O nosso protocolo segue o dele. Portanto, o artigo **não pode** dizer que ninguém usa várias seeds no CloudSEN12+, nem que
  ninguém mede como o ranking muda: eles medem isso para encoder congelado, decoder, bandas e LR.
  O que este artigo acrescenta é o efeito da perda, da métrica e do ponto de operação, com sombra à parte. Eles usam um índice de
  Jaccard só e não informam a perda.
- **PANGAEA** ([Marsocci 2024](https://doi.org/10.48550/arXiv.2412.04204), preprint, não lido na íntegra): protocolo padronizado para
  modelos geoespaciais.
- **Comparações específicas de nuvem no CloudSEN12.** MSCloudCAM ([arXiv 2510.10802](https://doi.org/10.48550/arXiv.2510.10802),
  preprint) e Cloud-Adapter ([Zou 2025](https://doi.org/10.1109/TGRS.2025.3597410)) usam uma rodada por modelo.
- **Métricas e variância em geral:** [Maier-Hein 2024](https://doi.org/10.1038/s41592-023-02151-z),
  [Reinke 2024](https://doi.org/10.1038/s41592-023-02150-0) e [Bouthillier 2021](https://doi.org/10.48550/arXiv.2103.03098),
  os três não lidos na íntegra. Em nuvem, [López-Puigdollers 2021](https://doi.org/10.3390/rs13050992) treinou 10 cópias
  de cada modelo, mas não tratou sombra à parte nem a perda.
- **Focal Tversky:**
  - criada para dar mais peso à revocação ([Abraham 2019](https://doi.org/10.1109/ISBI.2019.8759329), não lido na íntegra; Tversky: [Salehi 2017](https://doi.org/10.1007/978-3-319-67389-9_44), não lido na íntegra);
  - já usada no CloudSEN12+ sem ablação ([arXiv 2604.08956](https://doi.org/10.48550/arXiv.2604.08956), preprint), o que reforça a pergunta: quem a adota está comparando arquitetura ou perda?
  - O artigo não afirma que a troca é nova. Ele mostra que, no mesmo ponto de operação, ela não traz separação melhor.

---

## 3. Roteiro

### 1. Introdução (cerca de 900 palavras)
Função: o leitor entende que a ordem entre modelos de nuvem depende de escolhas de treino e avaliação que os trabalhos
não controlam.

- P1: sombra é a classe mais rara e mais difícil, e é onde os modelos mais diferem `[FONTE: CMIX, Skakun 2022, não lido na íntegra]` `[AUTOR: E07]`.
- P2: comparações recentes de modelos de nuvem no CloudSEN12 usam uma rodada por modelo `[FONTE: MSCloudCAM; Cloud-Adapter]`.
  Portanto, uma diferença de 1 a 2 pontos não diz se vem da arquitetura, da seed, da perda ou da métrica.
- P3: protocolos com várias seeds já existem e incluem o CloudSEN12+ (GEO-Bench-2) e já mostram que o ranking depende do protocolo, mas não medem a perda, a métrica nem o ponto de operação numa classe rara `[FONTE: GEO-Bench-2; PANGAEA, A VERIFICAR]`.
- P4: perguntas e contribuições:
  - Q1: as diferenças entre modelos resistem à seed e à métrica?
  - Q2: a perda muda a separação ou só o ponto de operação?
  - Q3: a diferença entre arquiteturas resiste ao mesmo ponto de operação?
  - Q4: isso vale fora do CloudSEN12+?
  - mais o protocolo de relato e as contagens por patch e por viés abertas.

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
- P4: as duas perdas: entropia cruzada e Focal Tversky (α 0,3, β 0,7, γ 0,75), as duas com os pixels sem dado fora da soma `[AUTOR: D21]`.
- P5: referência externa: OmniCloudMask 1.0 a 4.0 rodados no mesmo teste. Não fazem parte da comparação controlada `[AUTOR: E06, D20]`.

### 3. Avaliação (cerca de 900 palavras)
Função: definir cada métrica e teste antes dos resultados.

- P1: BOA por patch e a mediana (convenção do CloudSEN12); revocação, precisão, F1 e IoU agregados; % de falhas completas; cauda `[AUTOR]`.
- P2: comparação pareada por ROI: bootstrap com 10.000 reamostragens, Wilcoxon, Holm `[AUTOR]`.
- P3: inversão por seed, menor diferença detectável, e bootstrap que reamostra ROIs e seeds `[AUTOR: E12]`.
- P4: varredura do viés de sombra, escolhido na validação e aplicado no teste; comparação à mesma revocação `[AUTOR: E13]`.

### 4. Resultados (cerca de 2.300 palavras)
Função: desmontar, passo a passo, uma diferença que parecia de arquitetura e de perda.

- P1 (Q1): como treinados, o OCM vence o Swin em sombra com entropia cruzada (+0,78 de BOA por ROI) e perde na média com Focal
  Tversky (−1,12); a perda muda a diferença em −1,90 `[AUTOR: E07, E11, E12]`.
- P2 (Q1): mas esse ranking já é frágil: com uma seed por modelo o vencedor muda em 32% das escolhas, e BOA mediano e F1 não
  ordenam as redes igual (τ −0,21) `[AUTOR: E12]`. Figura 1: `sombra-seeds-e-metricas.png`.
- P3 (Q2): portanto, relemos os modelos no mesmo ponto de operação. Um viés de 0,2 a 0,5 leva a entropia cruzada à revocação da
  Focal Tversky com precisão igual ou maior `[AUTOR: E13]`. Figura 2: `ponto-de-operacao-sombra.png`.
- P4 (Q3): e a vantagem do OCM sobre o Swin com entropia cruzada desaparece (0,00 [−0,49; 0,48]) `[AUTOR: E13]`.
- P5 (Q3): o que sobra é em F1: a Focal Tversky prejudica mais o OCM que o Swin (−1,35 [−2,29; −0,46]) `[AUTOR: E13]`.
- P6 (Q1): porque o BOA mediano premia prever sombra demais: seu máximo está em vieses de ~1,3 a 1,7, onde a precisão cai a 61–65%
  `[AUTOR: E13]`.
- P7: além disso, a Focal Tversky satura os escores, e o ponto de operação quase não pode mais ser ajustado `[AUTOR: E13]`.
- P8 (Q4): no KappaSet, o viés de maior BOA mediano repete o padrão: BOA +1,5 e F1 −9,1 no OCM. A vantagem do OCM não se confirma, e
  a Focal Tversky não separa melhor `[AUTOR: E14]`. Figura 3: `kappaset-vies-ocm.png`.
- P9 (Q4): mas o viés de maior F1 não se transfere: no KappaSet o melhor é negativo. Portanto, o ponto de operação precisa ser declarado e
  ajustado no conjunto de uso `[AUTOR: E14]`.

### 5. Discussão (cerca de 1.000 palavras)
- P1: recomendações de relato:
  - várias seeds;
  - testes pareados por região;
  - precisão e revocação por classe junto do BOA;
  - perda e ponto de operação declarados;
  - cauda junto da mediana `[SUGESTÃO DE IA]`.
- P2: para quem escolhe um modelo, vale treinar com entropia cruzada e ajustar o viés ao custo de cada erro, em vez de trocar de
  perda `[SUGESTÃO DE IA]`. Um mascaramento conservador quer revocação; uma análise de séries quer precisão.
- P3: limites:
  - um conjunto de treino;
  - L1C;
  - redes pequenas a médias;
  - melhor época no fim do orçamento;
  - versões da biblioteca sem receita controlada.

### 6. Conclusão (cerca de 300 palavras)
- P1: respostas curtas a Q1–Q4 e o protocolo de relato.

---

## 4. Objeção mais forte

**"É óbvio que mudar o limiar troca precisão por revocação."**

Resposta: a troca é óbvia, e a relação entre perda e limiar já é conhecida na imagem médica (Nordström 2023). O tamanho do efeito
neste benchmark, não. O artigo mostra que ela basta para criar e apagar o ranking entre duas
arquiteturas, que reproduz o ganho de uma perda proposta para classes raras, e que a métrica padrão do benchmark tem o máximo num
ponto com 65% de precisão. Isso entra na introdução (P3) e na discussão (P1).

**Outras objeções:**
- "Os modelos estão subtreinados", porque a melhor época ficou no fim. Resposta: o orçamento é igual para todos, e o item 3 testa a sensibilidade.
- "Um conjunto só." Resposta: o KappaSet repete as três conclusões (E14). Limite: 14% dos produtos ficam num quadrado da grade que o
  CloudSEN12+ também tem, em outra data.

---

## 5. Verificações de IA

- **Contribuição principal:** comparação de modelos com foco em avaliação. Com isso, agora sabemos que no CloudSEN12+ o ponto de operação explica a maior parte das diferenças de BOA em sombra entre as arquiteturas e as perdas testadas.
- **O que continua válido com novos modelos:** o protocolo de relato, a análise de ponto de operação e as contagens por patch abertas, que servem para reavaliar qualquer modelo novo.
- **Riscos de evidência:**
  - separação de dados: OK (por ROI, auditada);
  - uso do teste: OK (viés escolhido só na validação); a revocação comum de 80% foi fixada depois de ver os modelos, e isso precisa ser dito;
  - comparação justa: OK (mesmo protocolo, LR buscado por rede e por perda);
  - métrica: OK (BOA, F1, IoU, cauda, concordância em E12);
  - variação: OK (5 seeds, nos intervalos de E12); 5 seeds ainda subestimam a variação;
  - causa do ganho: OK (E11 isola a perda, E13 separa limiar de aprendizado);
  - generalização: OK para sombra em L1C (E14, um conjunto externo); os valores absolutos não são comparáveis entre os conjuntos;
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
| Contribuição | Pendente | Procurar trabalhos que já comparem modelos de nuvem no mesmo ponto de operação |
| Evidência | Pendente | Ler na íntegra PANGAEA, Maier-Hein, Reinke, Bouthillier |
| Viabilidade | OK | Nada obrigatório exige treino novo |
| Ética e direitos | Pendente | CloudSEN12+ CC BY; KappaSet CC BY 4.0; licença do PixBox; pesos V1 do OCM não comerciais (só citar) `[A VERIFICAR]` |
| Formato | Pendente | Duas colunas, resumo de 150–250 palavras, ORCID; limite de páginas não consta na página do periódico `[A VERIFICAR]` |
| Uso de IA | Pendente | O IEEE exige declarar, nos agradecimentos, o conteúdo gerado por IA, inclusive código, com o sistema e as seções |

Regras consultadas em 23/12/2026:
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
- este roteiro.

---

## 7. Antes de escrever (ordem)

1. Confirmar a instituição na lista do acordo CAPES–IEEE e o veículo com o orientador.
2. Ler na íntegra Bice 2021 e aprofundar a busca sobre ponto de operação em máscaras de nuvem.
3. PixBox S2, se o orientador pedir o elo com os números publicados (item 1).
4. Mais épocas, se der tempo de GPU (item 3).
5. Ler as outras referências marcadas e escrever.

---

## 8. Artigo 2 (dissertação): bandas e foundation models

- **Experimento `rgb`:** OCM, Swin e DINOv3 ViT-L/16 de satélite em B04, B03 e B02 (pronto para treinar, D22). O DINOv3 foi publicado no TMLR em 04/2026 `[A VERIFICAR: referência final]`. Um trabalho do CVPRW 2026 relata que a versão de satélite não alcança a versão web no GEO-Bench `[A VERIFICAR: ler o original]`, por isso vale testar a versão web também `[SUGESTÃO DE IA]`.
  **Alerta (23/12/2026):** no CloudSEN12 do GEO-Bench-2, o DINOv3 ViT-L SAT fica em ~0,61 de Jaccard e o DINOv3 ConvNeXt-L web em ~0,70 (lidos no gráfico). O ConvNeXt-L web entrou no experimento (decisão do autor, 23/12/2026).
- **Fase 3:** DOFA congelado, 286 combinações de três bandas, classificador linear e kNN, reflectância × embedding, LOBO.
- **Fase 4:** retreinar as combinações vencedoras com o protocolo da Fase 2. A perda sai do artigo 1: entropia cruzada como principal, com F1 reportado.

---

## Fontes
- Nordström, M.; Hult, H.; Maki, A. (2023). Marginal thresholding in noisy image segmentation. arXiv 2304.04116. https://doi.org/10.48550/arXiv.2304.04116 (preprint)
- Bice, N. et al. (2021). A sensitivity analysis of probability maps in deep-learning-based anatomical segmentation. J Appl Clin Med Phys 22(8), 105–119. https://doi.org/10.1002/acm2.13331 (não lido na íntegra)
- Mohajerani, S.; Saeedi, P. (2021). Cloud and cloud shadow segmentation for remote sensing imagery via filtered Jaccard loss function and parametric augmentation. IEEE JSTARS. https://doi.org/10.1109/JSTARS.2021.3070786 (não lido na íntegra)
- CLiSA (2023). arXiv 2311.17475. https://doi.org/10.48550/arXiv.2311.17475 (preprint, não lido na íntegra)
- Marsocci, V. et al. (2024). PANGAEA: a global and inclusive benchmark for geospatial foundation models. arXiv 2412.04204. https://doi.org/10.48550/arXiv.2412.04204 (preprint, não lido na íntegra)
- Simumba, N. et al. (2025). GEO-Bench-2. arXiv 2511.15658. https://doi.org/10.48550/arXiv.2511.15658 (preprint; também no TMLR, 2026)
- Siméoni, O. et al. (2025). DINOv3. arXiv 2508.10104. https://doi.org/10.48550/arXiv.2508.10104 (preprint; versão no TMLR 04/2026, não lido na íntegra)
- Zou, X. et al. (2025). Adapting vision foundation models for robust cloud segmentation in remote sensing images. IEEE TGRS. https://doi.org/10.1109/TGRS.2025.3597410
- MSCloudCAM (2025). arXiv 2510.10802. https://doi.org/10.48550/arXiv.2510.10802 (preprint)
- López-Puigdollers, D.; Mateo-García, G.; Gómez-Chova, L. (2021). Remote Sensing 13(5), 992. https://doi.org/10.3390/rs13050992
- Maier-Hein, L. et al. (2024). Metrics reloaded. Nature Methods. https://doi.org/10.1038/s41592-023-02151-z (não lido na íntegra)
- Reinke, A. et al. (2024). Understanding metric-related pitfalls in image analysis validation. Nature Methods. https://doi.org/10.1038/s41592-023-02150-0 (não lido na íntegra)
- Bouthillier, X. et al. (2021). Accounting for variance in machine learning benchmarks. arXiv 2103.03098. https://doi.org/10.48550/arXiv.2103.03098 (preprint, não lido na íntegra)
- Salehi, S. S. M. et al. (2017). Tversky loss function for image segmentation using 3D fully convolutional deep networks. MLMI 2017. https://doi.org/10.1007/978-3-319-67389-9_44 (não lido na íntegra)
- CLIPSeg com poucos dados no CloudSEN12+ (2026). arXiv 2604.08956. https://doi.org/10.48550/arXiv.2604.08956 (preprint)
- Domnich, M. et al. (2021). KappaMask. Remote Sensing 13(20), 4100. https://doi.org/10.3390/rs13204100 (não lido na íntegra)
- Abraham, N.; Khan, N. M. (2019). ISBI 2019. https://doi.org/10.1109/ISBI.2019.8759329 (não lido na íntegra)
- Skakun, S. et al. (2022). CMIX. Remote Sensing of Environment. https://doi.org/10.1016/j.rse.2022.112990 (não lido na íntegra)
- Wright, N. et al. (2025). OmniCloudMask. Remote Sensing of Environment, 114694. https://doi.org/10.1016/j.rse.2025.114694
- Aybar, C. et al. (2022). CloudSEN12. Scientific Data. https://doi.org/10.1038/s41597-022-01878-2; Aybar, C. et al. (2024). CloudSEN12+. Data in Brief. https://doi.org/10.1016/j.dib.2024.110852
- KappaSet (2022). Zenodo. https://zenodo.org/records/7100327; PixBox S2 (2021). Zenodo. https://zenodo.org/record/5036991; PixBox L8 (2021). Zenodo. https://zenodo.org/record/5040271
