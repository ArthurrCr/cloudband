# Plano de artigo: quanto de um benchmark de nuvem é sinal?

**Veredito:** pronto com pendências. Nada bloqueia: os dados e os checkpoints existem, e as pendências são análises baratas e uma ablação de perda. O estudo completo de bandas e o foundation model ficam para a dissertação (última seção).

**Ideia central:** este artigo mostra a quem compara ou escolhe modelos de máscara de nuvem [pergunta: quanto das diferenças reportadas no CloudSEN12+ sobrevive à variação entre seeds, à troca de métrica e ao ajuste do ponto de operação], com base em modelos treinados sob o mesmo protocolo (5 seeds), nas versões 1.0 a 4.0 da biblioteca OmniCloudMask, em testes pareados por ROI e em um conjunto externo. Isso importa porque as comparações publicadas usam uma rodada por modelo e o BOA mediano, e uma conclusão do tipo "o modelo A é melhor em sombra" pode refletir só a seed ou o limiar de decisão.

**Tipo, leitor e veículo:** comparação de modelos com foco em avaliação. Leitores: sensoriamento remoto e visão computacional aplicada. Veículo a definir: artigo completo no IEEE JSTARS ou no Remote Sensing (MDPI); se o texto for cortado para as perguntas 1 e 2, uma nota no IEEE GRSL `[A VERIFICAR: escopo, limite, taxas e política de IA]`.

**Extensão:** cerca de 7.000 palavras em artigo completo.

**Suposições:**
- artigo em inglês;
- L1C como nível principal;
- regnety U-Net como rede das ablações, por ser barata e por empatar com o Swin `[AUTOR]`.

Títulos alternativos:
- "How much of a cloud segmentation benchmark is signal? Seeds, metrics and operating points on CloudSEN12+"
- "Controlled, multi-seed evaluation of cloud and cloud-shadow segmentation on CloudSEN12+"

## Perguntas e o que fortalece cada uma

O texto anterior era simples porque só relatava resultados. A versão abaixo transforma cada resultado em uma pergunta com um teste que pode dar errado. Isso é o que um parecerista procura.

| # | Pergunta | Análise | Custo |
|---|---|---|---|
| P1 | A diferença entre modelos é maior que a variação entre seeds? | Probabilidade de inversão de ranking com uma seed por modelo; menor diferença detectável com 195 ROIs e 5 seeds | Nenhum treino: usa as métricas por seed que já existem |
| P2a | O BOA mediano ordena os modelos como F1, IoU e a cauda? | Concordância de rankings (Kendall τ) entre métricas, com os modelos treinados e as quatro versões da biblioteca | Nenhum treino |
| P2b | Quanto do BOA de sombra muda só com o ponto de operação? | Curva de varredura de um viés no logit de sombra: BOA, F1, precisão e revocação. Viés escolhido na validação e aplicado ao teste. Comparação dos modelos no mesmo ponto de operação | Só inferência, com as probabilidades salvas; a biblioteca exporta confiança |
| P2c | A Focal Tversky aprende algo diferente ou só muda o ponto de operação, e isso depende da arquitetura? | Ablação arquitetura × perda nas 13 bandas: regnety, convnextv2 (e o ensemble OCM formado pelos dois) e Swin-T, cada um com Focal Tversky no protocolo único, 5 seeds. As versões com entropia cruzada já existem. Depois, a mesma comparação com o viés de P2b ajustado | 15 treinos (10 sem o convnextv2, perdendo o ensemble) |
| P3 | Sob protocolo igual, CNN contra transformer e R-G-NIR contra 13 bandas: o que resiste aos testes? | Resultados atuais com bootstrap, Wilcoxon e Holm; acrescentar RGB no regnety | Já feito, mais 5 treinos para RGB (recomendado) |
| P4 | As conclusões de P1 a P3 valem fora do CloudSEN12+? | PixBox Sentinel-2 (pixels de especialista; único lugar com números publicados do OCM); KappaSet (máscaras densas); PixBox Landsat 8 só para os modelos R-G-NIR (troca de sensor) | Só inferência. Pipelines do PixBox já existem (Fase 0); falta a inferência em cena inteira com os nossos modelos e o leitor do KappaSet |

Complementos baratos, que reforçam sem mudar o foco:
- **Tolerância de borda:** recalcular as métricas ignorando uma faixa de 1 a 2 pixels em volta das bordas do rótulo e medir que fração dos erros de sombra está ali. Isso separa erro do modelo de ambiguidade da anotação.
- **Custo:** parâmetros, FLOPs e patches por segundo de cada modelo.
- **Recurso aberto:** publicar as contagens de confusão por patch de todos os modelos e seeds, junto com o código de avaliação. Assim, qualquer um recalcula qualquer métrica sem treinar nada. Isso também vira contribuição.

Total de treinos novos: de 15 a 20 rodadas (Focal Tversky em três redes, mais RGB). O resto é inferência e análise.

## O que a literatura já cobre

**Variância e métricas em geral.**
- Há recomendações gerais de escolha de métrica para análise de imagens ([Maier-Hein 2024](https://doi.org/10.1038/s41592-023-02151-z), não lido na íntegra) e um catálogo de armadilhas de métrica, como a dependência da prevalência da classe ([Reinke 2024](https://doi.org/10.1038/s41592-023-02150-0), não lido na íntegra).
- A variância de treino em benchmarks de aprendizado de máquina também já foi estudada ([Bouthillier 2021](https://doi.org/10.48550/arXiv.2103.03098), preprint, não lido na íntegra).
- O que falta é quantificar isso para máscaras de nuvem e sombra, que é o que este artigo faz.

**Variância em nuvem.**
- [López-Puigdollers 2021](https://doi.org/10.3390/rs13050992) treinou 10 cópias de cada modelo no Landsat-8 e observou que isso contrasta com a prática de reportar o melhor caso. É o precedente mais próximo.
- Esse estudo não trata sombra como classe separada, nem ponto de operação ou concordância entre métricas.

**Comparações no CloudSEN12.**
- MSCloudCAM ([arXiv 2510.10802](https://doi.org/10.48550/arXiv.2510.10802), preprint) e Cloud-Adapter ([Zou 2025](https://doi.org/10.1109/TGRS.2025.3597410)) reportam uma rodada por modelo, sem variância ou testes.
- O Cloud-Adapter fixa a semente em 42.

**Focal Tversky.**
- Foi criada para desbalanceamento ([Abraham 2019](https://doi.org/10.1109/ISBI.2019.8759329), não lido na íntegra; [Salehi 2017](https://doi.org/10.1007/978-3-319-67389-9_44), não lido na íntegra).
- Já é usada no CloudSEN12+ sem ablação ([arXiv 2604.08956](https://doi.org/10.48550/arXiv.2604.08956), preprint).
- Aqui ela é o caso de estudo de P2c, não a contribuição.

**Conjuntos externos.**
- **PixBox Sentinel-2:** 17.351 pixels classificados por especialista em 29 produtos L1C ([Zenodo](https://zenodo.org/record/5036991)); 28 cenas estão disponíveis (DIVERGENCES D11).
  - Sombra é um atributo independente da nuvem: 1.246 pixels de sombra, 361 deles também nuvem `[AUTOR: pixbox_classes.md]`.
  - O PixBox sobreamostra casos difíceis de propósito `[AUTOR: cmix_protocol.md]`.
  - O artigo do OCM reporta resultados no PixBox, então ele é o elo com os números publicados. A Fase 0 já pontuou a biblioteca nele `[AUTOR]`.
  - Limites: amostra pontual (sem BOA por patch, cauda ou borda), só 28 cenas para testes pareados e poucos pixels de sombra.
  - `[A VERIFICAR]` se o arquivo do Zenodo traz as 13 bandas ou só as usadas na Fase 0.
- **PixBox Landsat 8:** 18.830 pixels em 11 produtos ([Zenodo](https://zenodo.org/record/5040271)), com pipeline já pronta. Só os modelos R-G-NIR rodam em Landsat, o que testa a portabilidade, que é o argumento a favor de R-G-NIR.
- **KappaSet:** 9.251 sub-tiles rotulados de 1.038 produtos Sentinel-2 L1C, em várias regiões do mundo ([Zenodo](https://zenodo.org/records/7100327)), do grupo do KappaMask ([Domnich 2021](https://doi.org/10.3390/rs13204100), não lido na íntegra).
  - Máscaras densas, então dá para repetir a análise por patch.
  - Os sub-tiles não têm georreferência, então a sobreposição com o CloudSEN12+ só pode ser checada pelos IDs dos produtos `[A VERIFICAR]`.
  - Os pesos V4 do OCM foram treinados com o KappaSet `[AUTOR: notas_tecnicas_implementacao.md]`, então a versão 4.0 sai da comparação nele.
- **Reserva:** o Sentinel-2 Cloud Mask Catalogue (513 subcenas a 20 m, classes clear, nuvem e sombra) ([Zenodo](https://doi.org/10.5281/zenodo.4172870)).

Busca feita no OpenAlex e na web em 10/12/2026. Não encontrei estudo que quantifique a variação entre seeds e o efeito do ponto de operação em sombra no CloudSEN12+, o que não prova ineditismo.

## Roteiro

### 1. Introdução (cerca de 900 palavras)
Função: o leitor entende que as comparações atuais podem não sustentar o que afirmam.
- P1: sombra é a classe mais difícil e mais rara, e é onde os modelos mais diferem `[FONTE: CMIX, Skakun 2022, não lido na íntegra]` `[AUTOR]`.
- P2: os trabalhos no CloudSEN12 comparam uma rodada por modelo pelo BOA mediano ou pelo IoU `[FONTE: MSCloudCAM; Cloud-Adapter]`.
- P3: em visão computacional, já se sabe que seed e métrica mudam conclusões `[FONTE: Bouthillier 2021; Reinke 2024]`, mas isso não foi medido para nuvem e sombra no Sentinel-2.
- P4: perguntas P1 a P4 e contribuições:
  - medição da variância e do efeito do ponto de operação;
  - comparação controlada entre CNN e transformer e entre conjuntos de bandas;
  - teste externo;
  - protocolo de relato e dados abertos.

### 2. Dados, modelos e protocolo (cerca de 1.300 palavras)
Função: mostrar que a comparação é justa e reprodutível.
- P1: CloudSEN12+ com p509 de alta qualidade (8.490 / 535 / 975); divisão por ROI auditada; correção do recorte `[AUTOR: DIVERGENCES D17]`.
- P2: KappaSet como teste externo e o mapeamento de classes (semitransparente para nuvem fina) `[FALTA]`.
- P3: modelos:
  - OCM (ensemble), regnety U-Net e Swin-T + UPerNet, todos com a mesma receita;
  - RegNetZ com Focal Tversky;
  - versões 1.0 a 4.0 da biblioteca como referência externa, sem controle de receita `[AUTOR]`.
- P4: protocolo único: fine-tune em 15 + 15 épocas, busca de LR, lote efetivo de 128, 5 seeds; LR e checkpoint escolhidos na validação `[AUTOR: configuracoes_de_treino.md]`.

### 3. Avaliação (cerca de 900 palavras)
Função: definir cada métrica e teste antes dos resultados.
- P1: BOA por patch e mediana (convenção CloudSEN12); precisão, revocação, F1 e IoU agregados e por patch; cauda e falhas completas; falsos alarmes `[AUTOR: código pronto]`.
- P2: testes pareados por ROI: bootstrap com 10.000 reamostragens, Wilcoxon e correção de Holm `[AUTOR]`.
- P3: probabilidade de inversão por seed e menor diferença detectável `[FALTA]`.
- P4: varredura do ponto de operação e regra de escolha na validação `[FALTA]`.

### 4. Resultados (cerca de 2.200 palavras)
Função: responder P1 a P4, cada pergunta com uma figura.
- P1 (seeds): quantas comparações mudam de vencedor com uma seed só `[FALTA]`.
- P2a (métricas): o quanto os rankings por BOA, F1, IoU e cauda concordam `[FALTA]`.
- P2b (ponto de operação):
  - o quanto o BOA de sombra varia sem retreino, e como os modelos se comparam no mesmo ponto de operação `[FALTA]`;
  - já sabemos que o ganho de BOA da RegNetZ vem com F1 empatado `[AUTOR]`.
- P2c (perda): o que a Focal Tversky muda depois de ajustado o ponto de operação `[FALTA]`.
- P3 (comparação controlada):
  - CNN contra transformer e R-G-NIR contra 13 bandas, com intervalos e testes `[AUTOR]`;
  - RGB `[FALTA]`.
- P4 (externo): as ordens e conclusões se repetem no KappaSet? `[FALTA]`

### 5. Discussão (cerca de 1.000 palavras)
- P1: recomendações de relato:
  - várias seeds;
  - testes pareados por região;
  - precisão e revocação por classe;
  - ponto de operação fixado na validação;
  - cauda junto com a mediana.
- P2: o que muda para quem escolhe um modelo, com o custo da tabela de custo como critério extra.
- P3: limites:
  - L1C;
  - dois conjuntos de dados;
  - modelos de tamanho pequeno a médio;
  - versões da biblioteca sem receita controlada.

### 6. Conclusão (cerca de 300 palavras)
- P1: a resposta curta a P1 a P4 e o protocolo de relato recomendado.

## Objeção mais forte
"Isso é crítica de métrica genérica; a literatura de métricas já diz isso."

Resposta: o artigo mede o tamanho do efeito em um benchmark de nuvem específico, contra as diferenças que os trabalhos publicados reportam. Ele também testa fora do domínio e entrega um protocolo e dados reutilizáveis. A comparação controlada entre CNN e transformer é um resultado de domínio, não de método. Isso entra na introdução (P3) e na discussão (P1).

Segunda objeção: "ajustar o limiar é trivial". Resposta: é trivial de fazer, mas ninguém fixa o ponto de operação ao comparar modelos de nuvem, então diferenças de BOA misturam qualidade do modelo com calibração. O artigo mede o tamanho dessa mistura.

## Verificações de IA
- **Contribuição principal:** comparação de modelos com foco em avaliação. Com isso, sabemos quanto das diferenças no CloudSEN12+ é sinal, e como relatar para que a próxima comparação seja confiável.
- **O que continua válido com novos modelos:** o protocolo, as medidas de variância e de ponto de operação, e os dados por patch publicados. Valem para qualquer modelo novo.
- **Riscos de evidência:**
  - separação de dados: OK (divisão por ROI auditada);
  - uso do teste: OK no treino; Pendente na varredura de P2b, porque o viés precisa ser escolhido só na validação;
  - comparação justa: OK no protocolo; a RegNetZ usa outra receita, e P2c resolve isso;
  - variação: OK (5 seeds);
  - causa do ganho: Pendente (P2c). A RegNetZ difere em arquitetura, receita (sem aumento de dados, Adam, lote 4) e perda, por isso a ablação usa o protocolo único;
  - generalização: Pendente (P4);
  - reprodução: OK, se o repositório e os dados por patch forem publicados.

## Condições de publicação

| Critério | Situação | O que fazer |
|---|---|---|
| Encaixe | Pendente | Escolher o veículo e ler escopo e normas |
| Contribuição | Pendente | Rodar P1, P2a e P2b, que não precisam de treino, antes de escrever |
| Evidência | Pendente | P2c, P4, RGB; tabelas exatas |
| Viabilidade | OK | De 15 a 20 treinos novos; o resto é inferência |
| Ética e direitos | Pendente | CloudSEN12+ CC BY; checar a licença do KappaSet e dos pesos V1 do OCM (não comercial) `[A VERIFICAR]` |
| Formato | Pendente | Depende do veículo |
| Uso de IA | Pendente | Ver a política do veículo |

Uso de IA a declarar: busca e triagem de literatura; desenho sugerido das análises; código de avaliação e treino escrito com assistência de IA (Claude), revisado e executado pelo autor; este roteiro.

## Antes de escrever (ordem sugerida)
1. P1 e P2a, sem treino: tabela de inversões por seed e concordância de métricas. Se nada mudar entre seeds, isso também é resultado e reforça P3.
2. P2b: salvar as probabilidades de teste e de validação dos modelos e da biblioteca, depois varrer o viés de sombra.
3. P2c: Focal Tversky no protocolo único, 13 bandas, 5 seeds, primeiro no Swin e no regnety, depois no convnextv2.
   - Mesmos α 0,3, β 0,7 e γ 0,75 da RegNetZ, mas com o preenchimento fora da perda, como na entropia cruzada (a RegNetZ incluía o preenchimento).
   - Busca de LR própria, porque a escala da perda muda o LR ótimo.
   - Checkpoint pela menor perda de validação, como no protocolo.
4. P4:
   - inferência em cena inteira (janela deslizante) dos nossos modelos no PixBox S2 e, para os R-G-NIR, no PixBox L8, com a pontuação pela pipeline da Fase 0;
   - depois o KappaSet: mapear as classes, checar a sobreposição e rodar a inferência.
5. RGB no regnety, 5 seeds.
6. Tolerância de borda e tabela de custo.
7. Escolher o veículo e ler as normas.
8. Ler na íntegra Maier-Hein 2024, Reinke 2024, Bouthillier 2021 e Abraham 2019.

## Plano da dissertação (fora deste artigo)
- **Estudo de bandas:** triagem de 10 a 15 combinações de três bandas, com motivo físico, usando o protocolo e o código deste artigo. As finalistas seguem com 5 seeds no OCM e no Swin. O RGB deste artigo já serve de ponto de partida.
- **Foundation model:** o DINOv3 de satélite foi pré-treinado em imagens RGB da Maxar a 0,6 m (página do modelo no Hugging Face, `facebook/dinov3-vitl16-pretrain-sat493m`; [Siméoni 2025](https://doi.org/10.48550/arXiv.2508.10104), preprint, não lido na íntegra). Isso traz duas incompatibilidades com o Sentinel-2: resolução (10 m) e bandas (sem NIR). A pergunta da dissertação seria se um modelo RGB grande compensa a falta do NIR. Vale testar junto o DINOv3 web, porque um preprint recente encontrou a variante de satélite atrás da web em classificação de cenas com o modelo congelado (arXiv 2611.13849, preprint, não lido na íntegra).
- **Artigos:** este artigo é o primeiro; o estudo de bandas, com ou sem foundation model, é o segundo.

## Fontes
- Maier-Hein, L. et al. (2024). Metrics reloaded: recommendations for image analysis validation. Nature Methods. https://doi.org/10.1038/s41592-023-02151-z (não lido na íntegra)
- Reinke, A. et al. (2024). Understanding metric-related pitfalls in image analysis validation. Nature Methods. https://doi.org/10.1038/s41592-023-02150-0 (não lido na íntegra)
- Bouthillier, X. et al. (2021). Accounting for variance in machine learning benchmarks. arXiv 2103.03098. https://doi.org/10.48550/arXiv.2103.03098 (preprint, não lido na íntegra)
- López-Puigdollers, D.; Mateo-García, G.; Gómez-Chova, L. (2021). Benchmarking deep learning models for cloud detection in Landsat-8 and Sentinel-2 images. Remote Sensing 13(5), 992. https://doi.org/10.3390/rs13050992
- Zou, X. et al. (2025). Adapting vision foundation models for robust cloud segmentation in remote sensing images. IEEE TGRS. https://doi.org/10.1109/TGRS.2025.3597410
- MSCloudCAM (2025). arXiv 2510.10802. https://doi.org/10.48550/arXiv.2510.10802 (preprint)
- CLIPSeg com poucos dados no CloudSEN12+ (2026). arXiv 2604.08956. https://doi.org/10.48550/arXiv.2604.08956 (preprint)
- Abraham, N.; Khan, N. M. (2019). A novel focal Tversky loss function with improved attention U-Net for lesion segmentation. ISBI 2019. https://doi.org/10.1109/ISBI.2019.8759329 (não lido na íntegra)
- Salehi, S. S. M. et al. (2017). Tversky loss function for image segmentation using 3D fully convolutional deep networks. MLMI 2017. https://doi.org/10.1007/978-3-319-67389-9_44 (não lido na íntegra)
- Domnich, M. et al. (2021). KappaMask: AI-based cloudmask processor for Sentinel-2. Remote Sensing 13(20), 4100. https://doi.org/10.3390/rs13204100 (não lido na íntegra)
- KappaSet: Sentinel-2 KappaZeta Cloud and Cloud Shadow Masks (2022). Zenodo. https://zenodo.org/records/7100327
- Wright, N. et al. (2025). Training sensor-agnostic deep learning models for remote sensing (OmniCloudMask). Remote Sensing of Environment, 114694. https://doi.org/10.1016/j.rse.2025.114694
- Skakun, S. et al. (2022). Cloud Mask Intercomparison eXercise (CMIX). Remote Sensing of Environment. https://doi.org/10.1016/j.rse.2022.112990 (não lido na íntegra)
- Aybar, C. et al. (2022). CloudSEN12. Scientific Data. https://doi.org/10.1038/s41597-022-01878-2; Aybar, C. et al. (2024). CloudSEN12+. Data in Brief. https://doi.org/10.1016/j.dib.2024.110852
- Siméoni, O. et al. (2025). DINOv3. arXiv 2508.10104. https://doi.org/10.48550/arXiv.2508.10104 (preprint, não lido na íntegra)
