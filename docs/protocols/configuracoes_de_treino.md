# Configuração de treino de todos os modelos

Este documento reúne a configuração de treino de cada modelo que aparece nos resultados da fase 2:

- os modelos treinados por este projeto:
  - OCM (regnety_004 + convnextv2_nano) e Swin-T + UPerNet, nos experimentos R-G-NIR e 13 bandas;
  - U-Net + RegNetZ-D8;
- as versões 1.0 a 4.0 do OmniCloudMask, isto é, os pesos que os autores distribuem pela biblioteca `omnicloudmask`,
  usadas como referência. Só o treino da 1.0 está descrito no artigo.

Conferido em 04/12/2026. Cada valor indica a sua fonte:

| Marca | Fonte |
|---|---|
| **[código]** | este repositório, no arquivo citado |
| **[manifest]** | arquivos gravados pelo treino na pasta `cloudband_treino/results/` do Drive (busca de LR, manifest de cada run, `settings.json`) |
| **[fastai]** | comportamento padrão do fastai 2.8, conferido no código-fonte da biblioteca |
| **[artigo]** | Wright et al. (2025), *Remote Sensing of Environment* 322, 114694. Frases entre aspas são citações literais. |
| **[OCM@commit]** | repositório `DPIRD-DMA/OmniCloudMask`, no commit indicado |
| **[cartão HF]** | cartão do dataset `NickWright/OmniCloudMask-Combined-Training-Dataset` no Hugging Face |

O que nenhuma fonte diz está marcado como **não documentado**. Nada foi preenchido por suposição.

---

## 1. Resumo

### Modelos treinados por este projeto

| | OCM, R-G-NIR | Swin, R-G-NIR | OCM, 13 bandas | Swin, 13 bandas | RegNetZ-D8 |
|---|---|---|---|---|---|
| Bandas | B04, B03, B8A | B04, B03, B8A | 13 do L1C | 13 do L1C | 13 do L1C |
| Níveis de treino | L1C + L2A | L1C + L2A | L1C | L1C | L1C |
| Amostras de treino / validação | 16.980 / 1.070 | 16.980 / 1.070 | 8.490 / 535 | 8.490 / 535 | 8.490 / 535 |
| Recorte do patch | 509, recorte antigo (L1) | 509, recorte antigo (L1) | 509, corrigido | 509, corrigido | canvas 512 com o preenchimento |
| Perda | entropia cruzada | entropia cruzada | entropia cruzada | entropia cruzada | Focal Tversky |
| Otimizador | Adam do fastai, wd 0,01 desacoplado | idem | idem | idem | Adam do PyTorch, wd 1e-4 (L2) |
| LR | regnety 0,003; convnext 0,0003 | 0,0003 | regnety 0,001; convnext 0,0003 | 0,0003 | 1e-4 |
| Agenda | `fine_tune` 15 + 15 épocas | idem | idem | idem | ReduceLROnPlateau, até 50 épocas |
| Lote efetivo (micro-lote) | 128 (4) | 128 (8) | 128 (8) | 128 (8) | 4 (4) |
| Aumento de dados | quatro do artigo do OCM + multirresolução 9–22 m | idem | idem | idem | nenhum |
| Normalização | Z-score dinâmico | idem | idem | idem | imagem ÷ 10.000 |
| Seeds | 0 a 4 | 0 a 4 | 0 a 4 | 0 a 4 | 42 a 46 |

### Versões do OmniCloudMask (biblioteca)

| | V1 (artigo) | V2 | V3 | V4 |
|---|---|---|---|---|
| Backbones | regnety_004, convnextv2_nano | regnety_004, edgenext_small | regnety_004, edgenext_small | regnety_004, edgenext_small |
| Framework | fastai + timm | fastai + timm | fastai + timm | smp + timm |
| Dados de treino | CloudSEN12 high, 16.980 | CloudSEN12 high | + Planetary Computer, SR, KappaSet, hard negatives | + Scribble, 2k, OCM Scribble; 100.528 |
| Épocas | 50 + 50 | 15 + 15 (caderno) | 15 + 15 (caderno) | não documentado |
| LR | 0,005 | 0,001 (caderno) | 0,001 (caderno) | não documentado |
| Lote | 4, acumulação "32" | 10, acumulação até 128 amostras (caderno) | idem | não documentado |
| Multirresolução | 9–50 m, bilinear | escala 0,07–1,11, interpolação sorteada (caderno) | idem | não documentado |
| Código de treino público | não | caderno de 17/06/2025 (versão próxima, não idêntica) | caderno de 28/08/2025 (ver 4.4) | não |

Os detalhes e as fontes de cada célula estão nas seções 2 a 4.

---

## 2. OCM e Swin-T + UPerNet treinados aqui (ADR-0023, revisão 2)

Os dois experimentos usam o mesmo protocolo e diferem só na entrada: bandas, níveis de processamento e recorte
**[código: `train/protocol.py`, `train/experiments.py`]**. Os ids de execução são:

- `ocm-rgn-cs12-shared-v2` e `swin-rgn-cs12-shared-v2` (R-G-NIR);
- `ocm-l1c13-cs12-shared-v2` e `swin-l1c13-cs12-shared-v2` (13 bandas).

A revisão 1 do protocolo (ids sem `-v2`) foi descartada. Ela declarava os aumentos sem aplicá-los e validava na
resolução sorteada (ADR-0023, Revision 2).

### 2.1 Dados

- **Fonte:** CloudSEN12+, subconjunto de rótulos de alta qualidade e patches p509 (8.490 treino, 535 validação, 975
  teste) **[código: `datasets/cloudsen12.py`, `EXPECTED_SPLIT_SIZES`]**. O teste não entra no treino nem na
  escolha de hiperparâmetros.
- **R-G-NIR:**
  - as tabelas de treino são as de L1C e L2A concatenadas, então cada época vê 16.980 amostras e a validação tem
    1.070 **[código: `Experiment.tables`]**;
  - bandas B04, B03, B8A.
- **13 bandas:**
  - só L1C, porque o L2A não tem B10: 8.490 amostras de treino e 535 de validação;
  - bandas B01 a B12, com B8A e B10, na ordem dos arquivos (DIVERGENCES D18).
- **Recorte:** janela de 509 × 509 do canvas de 512.
  - Os modelos R-G-NIR treinaram com o recorte antigo, do lado errado em um eixo (LIMITATIONS L1, DIVERGENCES
    D17).
  - Os de 13 bandas treinaram com o recorte corrigido (`CROP_REVISION = 2`).
  - O teste de todos é lido com o recorte corrigido.
- **Sem dado:** o valor 99 marca ausência de dado na imagem e no rótulo **[código: `NODATA_VALUE`]**. Ele fica de
  fora das estatísticas da normalização e da perda.

### 2.2 Arquiteturas e pesos iniciais

- **OCM:** uma U-Net dinâmica do fastai (`create_unet_model`) por backbone **[código: `models/ocm.py`]**.
  - **Backbones timm:** `regnety_004.pycls_in1k` e `convnextv2_nano.fcmae_ft_in1k`, pré-treinados no ImageNet-1k.
  - **Decoder:** ativação Mish; os demais parâmetros são os padrão do fastai (sem blur, sem self-attention,
    `last_cross=True`) **[fastai]**. O decoder começa aleatório.
  - **Ensemble:** só na inferência, pela média das probabilidades softmax das duas redes. Cada backbone treina
    sozinho.
  - Mesma construção do caderno de treino do OCM **[OCM@42f509e: `training/Train OCM models.ipynb`]**.
- **Swin-T + UPerNet:** `UperNetForSemanticSegmentation` do transformers **[código: `models/swin_upernet.py`]**.
  - **Encoder:** Swin-T com profundidades (2, 2, 6, 2) e janela 7, pesos ImageNet-1k de
    `microsoft/swin-tiny-patch4-window7-224`.
  - **Decoder:** UPerNet com `pool_scales` (1, 2, 3, 6), `hidden_size` 512 (padrão), sem cabeça auxiliar, 4
    classes. Começa aleatório.
- **Entrada com 13 bandas:** a primeira camada pré-treinada é adaptada pela regra do timm (`adapt_input_conv`),
  que repete os filtros RGB nos canais e multiplica por 3/13. No Swin a mesma regra é aplicada à patch embedding,
  para as duas arquiteturas partirem da mesma adaptação.
- **Saída:** 4 classes (céu limpo, nuvem espessa, nuvem fina, sombra).

### 2.3 Pré-processamento e aumentos

A ordem é a de `train/data.py` e `train/loop.py` **[código]**.

1. **Aumentos por amostra, nos valores brutos** (`augment_sample`), só no treino:
   - **Retângulo aleatório (p 0,6):**
     - cobre de 10% a 50% da área, com proporção de 0,3 a 3,3;
     - é preenchido com um valor de 0 a 10.000 em 1 a C canais escolhidos ao acaso (até 3 no R-G-NIR, até 13 nas
       13 bandas);
     - o rótulo não muda.
   - **Borda de cena (p 0,1):** tudo além de uma linha aleatória vira sem dado; o rótulo não muda.
2. **Z-score dinâmico por amostra e por canal**, ignorando os pixels sem dado, que depois recebem 0
   (`normalize.py`).
3. **Multirresolução por lote** (`MixedResolutionCallback`), só no treino:
   - sorteia uma GSD uniforme entre 9 e 22 m, que vira um lado de `int(5090 / GSD)` pixels, de 565 a 231 px;
   - a imagem é redimensionada por interpolação bilinear, sem antialiasing, e o rótulo pelo vizinho mais próximo;
   - a validação fica na resolução nativa de 10 m (509 px).
4. **Aumentos geométricos por lote** (`GeometricAugmentation`), depois da resolução, aplicados igualmente à imagem
   e ao rótulo:
   - **Rotação de 0, 90, 180 ou 270° (p 1,0)**, seguida de inversão horizontal e de inversão vertical, cada uma com
     p 0,5;
   - **Rasgo (p 0,1):** deslocamento de até 10 px além de uma linha aleatória.

As probabilidades vêm da seção 2.9 do artigo. Os parâmetros de forma vêm do código dos autores (DIVERGENCES D16).
Diferente do código atual dos autores, aqui ficam de fora: interpolação sorteada, faixa de escala 0,07–1,11,
recorte aleatório, nitidez ou desfoque e saturação de extremos (ADR-0023 rev. 2; `ocm_protocol.md`, "Our choice").

### 2.4 Otimização

- **Perda:** entropia cruzada (`CrossEntropyLossFlat`) sobre o eixo das classes, ignorando o rótulo 99
  **[código: `train/loss.py`]**.
- **Otimizador:** Adam padrão do `Learner` do fastai **[fastai]**:
  - `sqr_mom` 0,99 e `eps` 1e-5;
  - decaimento de peso 0,01 desacoplado (estilo AdamW), sem decaimento nos parâmetros de BatchNorm e nos vieses
    (`wd_bn_bias=False`).

  O decaimento 0,01 é passado em cada fase **[código: `fit_phase`]**.
- **Agenda: as duas fases do `Learner.fine_tune`**, reproduzidas fase a fase para permitir retomar depois de
  qualquer época **[código: `train/progress.py`, `phase_specs`]**:

  | Fase | Épocas | LR de pico | `pct_start` | `div` | `div_final` | Momento |
  |---|---|---|---|---|---|---|
  | 1 ("frozen") | 15 | LR da busca | 0,99 | 25 | 1e5 | 0,95 → 0,85 → 0,95 |
  | 2 ("unfrozen") | 15 | LR da busca ÷ 2 | 0,3 | 5 | 1e5 | 0,95 → 0,85 → 0,95 |

  O `Learner` não tem splitter, então os parâmetros formam um único grupo. Por isso `freeze()` não congela nada e as
  duas fases treinam a rede inteira **[fastai: `Optimizer.freeze_to`, `even_mults`]**. O caderno de treino do OCM
  tem a mesma configuração.
- **Lote:** efetivo de 128 amostras, por acumulação de gradiente (`GradientAccumulation(n_acc=128)`; o `n_acc` do
  fastai conta amostras, não passos) **[código, fastai]**. Os micro-lotes foram medidos na GPU e gravados
  **[manifest: `settings.json`]**:

  | Experimento | OCM (cada backbone) | Swin | GPU em que foi decidido |
  |---|---|---|---|
  | R-G-NIR | 4 (32 passos por atualização) | 8 (16 passos) | Tesla T4 |
  | 13 bandas | 8 (16 passos) | 8 (16 passos) | NVIDIA RTX PRO 6000 Blackwell |

  As camadas de BatchNorm calculam as estatísticas sobre o micro-lote, não sobre as 128 amostras. Elas estão no
  encoder regnety, no decoder U-Net do fastai (as duas redes do OCM) e no decoder UPerNet. Os encoders ConvNeXtV2 e
  Swin usam LayerNorm.
- **Precisão:** fp16 com escala de perda (`MixedPrecision` do fastai) quando há GPU **[código: `mixed_precision`]**.
- **Seeds:** 0 a 4, com `set_seed(seed, reproducible=True)` do fastai. O sorteio da resolução usa um gerador próprio
  com a mesma seed.

### 2.5 Busca da taxa de aprendizado

- **Grade:** seis pontos, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3 e 1e-2. A grade é a mesma para todas as redes, e cada
  backbone do OCM tem a sua própria busca (DIVERGENCES D15) **[código: `LR_SEARCH_GRID`]**.
- **Proxy:** 5 + 5 épocas, com a mesma agenda e os mesmos aumentos, na seed 0.
  - A nota de cada candidato é a menor perda de validação da segunda fase do proxy (ver 2.6).
  - Um candidato cuja perda vira NaN ou infinita recebe perda infinita e não pode vencer.
- **Regra da borda:** um vencedor numa ponta da grade obriga a estender a grade para todas as redes.

Perda de validação de cada candidato **[manifest: `*-lr-search.json`]**, com o vencedor em negrito e "div." para
candidatos que divergiram:

| Rede | 3e-5 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|---|---|
| regnety, R-G-NIR | 0,4894 | 0,3928 | 0,3385 | 0,2913 | **0,2857** | div. |
| convnext, R-G-NIR | 0,3157 | 0,2969 | **0,2889** | 0,3030 | 0,4858 | div. |
| Swin, R-G-NIR | 0,2946 | 0,2668 | **0,2625** | 0,2627 | 0,2763 | 0,3832 |
| regnety, 13 bandas | 0,4234 | 0,3675 | 0,3147 | **0,2964** | div. | div. |
| convnext, 13 bandas | 0,3142 | 0,2858 | **0,2852** | 0,3055 | 0,4576 | div. |
| Swin, 13 bandas | 0,3101 | 0,2772 | **0,2541** | 0,2567 | 0,2747 | 0,3368 |

Nenhum vencedor ficou numa ponta da grade. No Swin R-G-NIR, 3e-4 e 1e-3 ficaram a 0,0002 um do outro.

### 2.6 Escolha do checkpoint

- O `SaveModelCallback` do fastai monitora a perda de validação, que é a entropia cruzada a 10 m
  **[código: `loop.py`]**.
- Com o padrão `reset_on_fit=True`, o melhor valor recomeça a cada `fit`. Ao fim de cada fase, os melhores pesos
  daquela fase são recarregados **[fastai: `TrackerCallback`, `SaveModelCallback.after_fit`]**.
- Consequências:
  - a fase 2 começa dos melhores pesos da fase 1;
  - **o checkpoint final é a época de menor perda de validação da fase 2** (épocas 16 a 30), não das 30 épocas;
  - na busca de LR vale o mesmo, para as épocas 6 a 10 do proxy.
- O campo `best_epoch` do manifest é calculado sobre as 30 épocas. Se o mínimo global caísse na fase 1, ele não
  apontaria para o checkpoint gravado.

### 2.7 Versões dos pacotes

Cada manifest de treino grava as versões de torch, fastai, timm, transformers, scipy e numpy usadas naquela run
(`package_versions`) **[código: `train/manifest.py`]**. Elas não são repetidas aqui porque variam entre as contas
e sessões em que as runs rodaram.

---

### 2.8 Experimento de perda: Focal Tversky (13/12/2026)

O experimento `l1c13-ft` treina as mesmas três redes do experimento de 13 bandas (regnety, convnext e Swin) com a
perda Focal Tversky no lugar da entropia cruzada. Todo o resto é igual ao `l1c13` **[código: `train/experiments.py`,
`train/protocol.py`]**:

- **Perda:** α 0,3, β 0,7, γ 0,75, suavização 1e-5, somada no micro-lote e com média nas 4 classes; os pixels sem dado
  ficam fora de todas as somas **[código: `train/loss.py`, `FocalTverskyLossFlat`]**. São os valores da RegNetZ (seção 3),
  com uma diferença: lá o preenchimento entrava na perda.
- **LR:** nova busca na mesma grade, com ids novos (`ocm-l1c13-ft-cs12-shared-v2`, `swin-l1c13-ft-cs12-shared-v2`).
- **Checkpoint:** a época de menor Focal Tversky de validação na segunda fase.
- **Cache e micro-lote:** os do `l1c13`.

Motivo e limites: DIVERGENCES D21.

### 2.9 Experimento RGB com DINOv3 (13/12/2026)

O experimento `rgb` treina o OCM (regnety e convnext), o Swin e o DINOv3 + UPerNet com B04, B03 e B02, só em L1C,
recorte corrigido, o resto do protocolo igual **[código: `train/experiments.py`, `train/protocol.py`]**.

- **Encoder:** `vit_large_patch16_dinov3.sat493m` do timm (ViT-L/16 do DINOv3 pré-treinado em imagens RGB da Maxar,
  SAT-493M). Pesos de acesso restrito no Hugging Face. Normalização: o Z-score dinâmico do protocolo.
- **Decodificador:** o UPerNet do Swin, alimentado pelos blocos 6, 12, 18 e 24 transformados numa pirâmide 1/4 a 1/32
  **[código: `models/dinov3_upernet.py`]**.
- **LR por camada, tudo descongelado:** a busca escolhe o LR do decodificador na grade comum; o último bloco do encoder
  e a norma final recebem 0,1 × esse LR; cada bloco abaixo, 0,8 × o de cima; o patch embedding e os tokens, 0,8 × o do
  primeiro bloco. Nas duas fases do `fine_tune` todas as camadas treinam.
- **Segundo encoder DINOv3 (23/12/2026):** `convnext_large.dinov3_lvd1689m` do timm (ConvNeXt-L pré-treinado em imagens da
  web), também de acesso restrito. Os quatro estágios vão direto ao UPerNet, com uma LayerNorm nova em cada um. Mesma regra
  de LR, sobre os 12 grupos de camadas dos autores do ConvNeXt: o último recebe 0,1 × o LR do decodificador e cada um abaixo
  0,8 × o de cima.
- **Micro-lote:** sondado à parte para cada DINOv3 (candidatos 8, 4, 2 e 1).

Motivo e limites: DIVERGENCES D22.

## 3. U-Net + RegNetZ-D8 (receita do repositório anterior)

> **Removida do código em 13/12/2026.** O experimento de perda (seção 2.8) tomou o lugar dela na avaliação. A receita
> fica registrada aqui, o código no histórico do git e os resultados em `docs/results/fase2.md`.

É a reprodução da rede proposta em `github.com/ArthurrCr/Cloud-Segmentation`, com a receita daquele repositório como
estava em dezembro de 2025, e não com a ADR-0023 (DIVERGENCES D19). Todos os valores abaixo vêm de
**[código: `train/regnetz_recipe.py`]**. O manifest de cada seed grava a mesma receita
**[manifest: `unet-regnetz-d8-l1c13-ft-v1-seed{n}.json`]**.

| Item | Valor |
|---|---|
| Modelo | `smp.Unet`, encoder `tu-regnetz_d8` com pesos ImageNet, 13 canais de entrada (primeira camada adaptada pela regra do timm), 4 classes |
| Dados | L1C, 13 bandas: as mesmas tabelas e o mesmo cache das 13 bandas (8.490 treino, 535 validação) |
| Entrada | canvas de 512 × 512, com as 3 linhas e colunas de preenchimento (zeros na imagem, céu limpo no rótulo); imagem ÷ 10.000; sem outra normalização |
| Aumento de dados | nenhum |
| Perda | Focal Tversky, α 0,3, β 0,7, γ 0,75, suavização 1e-5, calculada sobre o lote e média das 4 classes; o preenchimento entra na perda |
| Otimizador | `torch.optim.Adam`, LR 1e-4, `weight_decay` 1e-4 (penalidade L2 acoplada, não desacoplada); betas e eps padrão do PyTorch |
| Agenda | `ReduceLROnPlateau` sobre a perda de validação, fator 0,1, paciência 3 |
| Épocas | até 50, com parada antecipada depois de 5 épocas sem melhora de pelo menos 1e-4 |
| Checkpoint | a época de menor perda de validação entre todas as épocas |
| Lote | 4, sem acumulação |
| Precisão | fp16 com `GradScaler` quando há GPU |
| Seeds | 42 (a da run original) a 46; cuDNN determinístico |
| Inferência | o patch de 509 volta ao canvas de 512, a rede roda nele, e a predição é cortada de volta a 509 (o preenchimento nunca é pontuado) |

O LR do modelo final com Focal Tversky não está registrado no repositório anterior. 1e-4 é o padrão de lá e o LR da
comparação de perdas.

Execução **[manifest]**:

| Seed | 42 | 43 | 44 | 45 | 46 |
|---|---|---|---|---|---|
| Épocas rodadas | 24 | 24 | 28 | 31 | 31 |
| Melhor época (contando de 1) | 19 | 19 | 23 | 26 | 26 |
| Menor perda de validação | 0,2973 | 0,2970 | 0,3016 | 0,2962 | 0,2938 |

Todas pararam antes das 50 épocas. Cada época levou cerca de 150 s.

---

## 4. Versões do OmniCloudMask (biblioteca)

### 4.1 Linha do tempo das fontes

Do histórico do repositório dos autores **[OCM, `git log`]**:

| Data | Commit | O que entrou |
|---|---|---|
| 11/06/2024 | `3d3a441` | pesos V1 (`PM_model_2.2.10_RG_NIR_509_*`) |
| 2025 (publicação) | — | artigo, que descreve a V1 |
| 17/06/2025 | `f9039ee` | pesos V2 (`PM_model_OCM_6.43_RG_NIR_*`) |
| 17/06/2025 | `8df79b6` | primeiro caderno de treino público, uma hora depois dos pesos V2 |
| 28/08/2025 | `d4bc5a4`, `8c9809c` | pesos V3 (`PM_model_OCM_7.43_R_G_NIR_*`); caderno "atualizado para v3.0" e `augs.py` |
| 11/10/2025 | `be56cf1` | `MODEL_CHANGELOG.md` |
| 16/12/2025 | `cae24c6` | pesos V4 (`PM_model_OCM_7.97_R_G_NIR_3_smp_*`); o caderno de treino não foi atualizado |
| 19/11/2026 | `42f509e` | estado conferido aqui |

Consequências:

- **V1:** não há código de treino público; a única fonte é o artigo.
- **V4:** não há código de treino público; só o changelog e o cartão do dataset.
- **V2 e V3:** cada uma tem um caderno publicado no mesmo dia dos pesos, com as ressalvas abaixo.

### 4.2 V1, a versão do artigo

| Item | Valor | Fonte |
|---|---|---|
| Dados | CloudSEN12 high: 8.490 treino nos níveis L1C e L2A, "resulting in a training dataset size of 16,980 patches"; validação de 1.070 patches (535 nos dois níveis), usada "to guide model development" | [artigo, 2.3] |
| Bandas | B04, B03, B8A | [artigo, 2.7], `ocm_protocol.md` |
| Arquitetura | duas U-Nets dinâmicas do fastai, `regnety_004` e `convnextv2_nano`, pesos ImageNet do timm; ensemble por média das confianças | [artigo]; backbones confirmados no `MODEL_CHANGELOG.md` e nos nomes dos pesos |
| Épocas e LR | "trained using the Fastai fine-tune method for 50 frozen epochs and 50 unfrozen epochs with an initial learning rate of 0.005" | [artigo] |
| Lote e perda | "the batch size was set to 4, gradient accumulation was set to 32 and the model was optimised for cross entropy loss" | [artigo] |
| Lote efetivo | **ambíguo**: no `GradientAccumulation` do fastai, `n_acc=32` conta amostras, o que daria lote efetivo 32; se "32" forem passos, dá 128 (4 × 32). Este projeto registrou 128 (`ocm_protocol.md`) | [artigo], [fastai] |
| Multirresolução | "randomly resampling the original inputs to new spatial resolutions from 9 m (565 × 565 pixels) to 50 m (102 × 102 pixels) using bilinear interpolation", aplicada a cada lote | [artigo] |
| Normalização | Z-score dinâmico por patch e por canal | [artigo] |
| Aumentos | retângulo aleatório "with a 60 % chance of being applied to each batch", em um, dois ou três canais, sem alterar o rótulo; borda de cena sem alterar o rótulo; rasgo; rotações e inversões em cada lote | [artigo, 2.9]; as probabilidades de rasgo (10%) e borda de cena (10%) estão em `ocm_protocol.md` e não foram relidas nesta conferência |
| Checkpoint | **não encontrado** nos trechos consultados. O artigo diz que "the final loss on the validation dataset was 0.29 for the RegnetY model and 0.26 for the ConvNextV2 model" | [artigo] |
| Otimizador, decaimento, precisão | não documentados | — |
| Hardware e tempo | "AMD Ryzen 5950X ... and NVIDIA 4090 ... was 25 h" no total | [artigo] |

### 4.3 V2

| Item | Valor | Fonte |
|---|---|---|
| Mudança declarada | "Introduced random interpolation for improved robustness"; segundo backbone trocado por `edgenext_small`; dados iguais aos da V1 | [OCM: `MODEL_CHANGELOG.md`] |
| Pesos | `regnety_004.pycls_in1k` e `edgenext_small.usi_in1k`, fastai | [OCM: `model_download_links.csv`] |
| Caderno mais próximo | commit `8df79b6`, do mesmo dia dos pesos. O nome interno no caderno é `OCM_6.45_RG_NIR`, e o dos pesos distribuídos é `OCM_6.43`: versão próxima, não comprovadamente a mesma | [OCM@8df79b6] |
| Dados (caderno) | CloudSEN12 high, treino em L1C + L2A; validação pelos arquivos "validation" | [OCM@8df79b6] |
| Épocas e LR (caderno) | `fine_tune(epochs=15, freeze_epochs=15, base_lr=0.001)` | [OCM@8df79b6] |
| Lote (caderno) | 10 por passo, `GradientAccumulation(128)`, que atualiza a cada 13 passos (130 amostras) | [OCM@8df79b6], [fastai] |
| Perda e precisão (caderno) | `CrossEntropyLossFlat(axis=1)`; `to_bf16()` | [OCM@8df79b6] |
| Checkpoint (caderno) | nenhum callback de checkpoint: ficam os pesos da última época | [OCM@8df79b6] |
| Modelo (caderno) | `create_unet_model(img_size=(509, 509), act_cls=Mish)` com `Learner` sem splitter, ou seja, um grupo só e nada congelado | [OCM@8df79b6], [fastai] |
| Aumentos (caderno) | `RandomRectangle(p=0.6, 10–50%)`, `BatchTear(0.1)`, `SceneEdge(0.1)` (sorteado por lote e depois por imagem, cerca de 1% das imagens), `BatchRot90`, Z-score dinâmico, `BatchResample(escala 0,07–1,111, platô 0,33–1,0)`, `RandomClipLargeImages(256–400 px)`, `BatchFlip`, `RandomSharpenBlur(0,5–1,5)`, `ClipHighAndLow(p=0.1, 5%)` | [OCM@8df79b6] |
| Interpolação sorteada | `BatchResample` sorteia, a cada lote, interpolação bilinear ou vizinho mais próximo para a imagem e, na bilinear, se usa antialiasing; o rótulo usa sempre vizinho mais próximo. A escala de 0,07 a 1,111 de 509 px vai de 565 px a 36 px, cerca de 9 m a 143 m | [OCM@8df79b6] |

### 4.4 V3

| Item | Valor | Fonte |
|---|---|---|
| Mudança declarada | dados adicionados: CloudSEN12 high do Planetary Computer, CloudSEN12 high SR (super-resolução 2×), KappaSet, OCM hard negatives | [OCM: `MODEL_CHANGELOG.md`, `docs/how-it-works.md`] |
| Pesos | `PM_model_OCM_7.43_R_G_NIR_*` (regnety_004, edgenext_small), fastai | [OCM: `model_download_links.csv`] |
| Caderno | commit `8c9809c` ("Updated training notebook and datasets to v3.0"), do mesmo dia dos pesos, com nome interno `OCM_7.43_R_G_NIR_test` | [OCM@8c9809c, igual em 42f509e] |
| **Inconsistência** | o caderno treina também com CloudSEN12 scribble e 2k (de treino, validação e teste), que o changelog só atribui à V4. Não dá para dizer qual lista de dados os pesos V3 da biblioteca usaram | [OCM@42f509e], [OCM: `MODEL_CHANGELOG.md`] |
| Épocas, LR, lote, precisão (caderno) | os mesmos do caderno V2: 15 + 15, `base_lr=0.001`, 10 por passo com acumulação até 128 amostras, bf16 | [OCM@42f509e] |
| Perda (caderno) | `CrossEntropyLossFlatImageTypeWeighted`: entropia cruzada com `ignore_index=99` e um peso por imagem conforme a origem (high 0,9; scribble 0,5; 2k 0,5; KappaSet 0,25; SR 0,25; Planetary Computer 0,9; hard negatives 0,9) | [OCM@42f509e: `training/utils.py`, caderno] |
| Leitura das imagens (caderno) | a B8A é lida na grade de 20 m e levada a 509 px por interpolação sorteada entre vizinho mais próximo e linear; as imagens 2k são reamostradas para 509 também com interpolação sorteada | [OCM@42f509e] |
| Aumentos (caderno) | a mesma lista do caderno V2, com pequenas diferenças de implementação em `DynamicZScoreNormalize` e `RandomClipLargeImages` | [OCM@42f509e: `training/augs.py`] |
| Checkpoint (caderno) | nenhum callback de checkpoint: ficam os pesos da última época | [OCM@42f509e] |
| Tempo (caderno) | "Each model takes about 6 hours to train on a 4090" | [OCM@42f509e] |

### 4.5 V4

| Item | Valor | Fonte |
|---|---|---|
| Mudança declarada | "Further expanded dataset coverage with smaller faster smp models"; dados adicionados: CloudSEN12 Scribble, CloudSEN12 2k, OCM Scribble | [OCM: `MODEL_CHANGELOG.md`] |
| Pesos | `PM_model_OCM_7.97_R_G_NIR_3_smp_*`, encoders `tu-regnety_004` e `tu-edgenext_small`, segmentation-models-pytorch | [OCM: `model_download_links.csv`] |
| Dados | 103.548 pares: 100.528 de treino, 1.070 de validação (CloudSEN12 validation) e 1.950 de teste (CloudSEN12 test). O scribble (20.000) e o 2k (1.694) entram no treino com os splits de treino, validação e teste | [cartão HF] |
| Pesos da perda por origem | high 1,0; scribble 1,0; 2k 0,8; SR tiles 1,1; SR raw 1,0; Planetary Computer 1,0; KappaSet 0,2; OCM hard negative 0,7; OCM scribble 1,1. São diferentes dos pesos do caderno V3 | [cartão HF] |
| Épocas, LR, lote, aumentos, resolução | não documentados: nem o cartão nem o changelog os trazem, e o caderno não foi atualizado para o smp | — |

### 4.6 O que não se sabe

- **Checkpoint da V1:** se o modelo escolhido foi o de menor perda de validação ou o da última época. Os cadernos
  V2 e V3 ficam com a última época.
- **Lote efetivo da V1:** 32 ou 128 (ver 4.2).
- **Otimizador, decaimento de peso e precisão da V1:** não documentados.
- **Configuração de treino da V4:** não documentada.
- **Dados da V3:** qual lista de dados os pesos V3 da biblioteca usaram (ver 4.4).
- **Sobreposição com o nosso teste:** se os patches scribble e 2k dos splits de validação e teste do CloudSEN12, que
  a V4 usa no treino, compartilham ROIs com o teste de alta qualidade usado aqui. O cartão diz que o
  CloudSEN12 test (os 975 patches de alta qualidade) nunca entra no treino. Uma auditoria independente
  (`syre-ai/cloudmask-acceptance-audit`) relata não ter achado sobreposição nos 960 patches que examinou. Conferido
  aqui em 26/12/2026: 5 dos 975 dividem lugar com o 2k e nenhum com o scribble (DIVERGENCES D20, item 5; E17).

---

## 5. Nosso OCM × a V1 do artigo

| Item | V1 (artigo) | Nosso OCM | Motivo |
|---|---|---|---|
| Épocas | 50 + 50 | 15 + 15 | o caderno público dos autores usa 15 + 15; a mesma conta para o Swin (ADR-0023 D5) |
| LR | 0,005, um só para os dois backbones | busca por rede: regnety 0,003 (R-G-NIR) ou 0,001 (13 bandas); convnext 0,0003 | a mesma busca para cada rede (ADR-0023 D2, DIVERGENCES D15) |
| Lote | 4 com acumulação "32" | 128 efetivo, micro-lote 4 ou 8 | leitura de "32" como passos (ver 4.2) |
| Multirresolução | 9–50 m | 9–22 m | o Swin precisa de pelo menos 224 px (ADR-0023 D1) |
| Validação | 1.070 patches, resolução não documentada | a 10 m, sem reamostragem | o teste é pontuado a 10 m (ADR-0023 rev. 2) |
| Aumentos | quatro do artigo | os mesmos quatro, com a borda de cena em 10% das amostras | DIVERGENCES D16 |
| Precisão | não documentada | fp16 | sistema; a mesma para o Swin |
| Checkpoint | não documentado | menor perda de validação da fase 2 | 2.6 |
| Dados | CloudSEN12 high L1C + L2A | o mesmo (R-G-NIR), ou só L1C (13 bandas) | DIVERGENCES D18 |

---

## Fontes

- Wright, N. J., Duncan, J. M. A., Callow, J. N., Thompson, S. E., George, R. J. (2025). Training sensor-agnostic
  deep learning models for remote sensing: achieving state-of-the-art cloud and cloud shadow identification with
  OmniCloudMask. *Remote Sensing of Environment* 322, 114694. https://doi.org/10.1016/j.rse.2025.114694.
  Lido no repositório da DPIRD (`library.dpird.wa.gov.au`, artigo 1104 da coleção `nrm_research`).
- Repositório `DPIRD-DMA/OmniCloudMask`, commits `3d3a441`, `f9039ee`, `8df79b6`, `d4bc5a4`, `8c9809c`, `be56cf1`,
  `cae24c6` e `42f509e`: `MODEL_CHANGELOG.md`, `docs/how-it-works.md`, `omnicloudmask/model_download_links.csv`,
  `training/Train OCM models.ipynb`, `training/augs.py`, `training/utils.py`.
- Cartão do dataset `NickWright/OmniCloudMask-Combined-Training-Dataset`, Hugging Face (lido em 04/12/2026).
- fastai 2.8: `Learner`, `Adam`, `fine_tune`, `GradientAccumulation`, `SaveModelCallback`, `Optimizer.freeze_to`.
- Este repositório: `src/cloudband/train/` (`protocol.py`, `experiments.py`, `loop.py`, `progress.py`, `loss.py`,
  `augment.py`, `normalize.py`, `data.py`, `regnetz_recipe.py`) e `src/cloudband/models/` (`ocm.py`,
  `swin_upernet.py`); `docs/adr/ADR-0023.md`; `docs/protocols/DIVERGENCES.md`; `docs/protocols/ocm_protocol.md`;
  `docs/LIMITATIONS.md`.
- Arquivos de treino no Drive (`cloudband_treino/results/`): `*-lr-search.json`, `settings.json`,
  `unet-regnetz-d8-l1c13-ft-v1-seed{42..46}.json`.
