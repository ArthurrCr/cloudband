# Notas Técnicas de Implementação
### Documento de apoio pessoal — NÃO faz parte da submissão ao PPGI
### Detecção de nuvens em Sentinel-2: separabilidade de bandas via classificador linear e DOFA

Este documento guarda o nível de detalhe que foi cortado da proposta oficial (2 páginas, fonte 12) para caber no limite do edital. É o seu guia de implementação caso seja aprovado(a) — cada decisão aqui tem o "porquê" registrado, não só o "o quê".

> **Revisão de 29/10/2026 — leia antes de usar este documento.**
> Estas notas foram escritas antes da implementação. Elas continuam sendo o plano geral (fases 1 a 4) e o
> único plano para as Fases 3 e 4, mas a Fase 2 foi detalhada e em parte alterada depois, no código e nos
> documentos do repositório. Em caso de conflito, vale esta ordem:
>
> 1. `docs/adr/ADR-0023.md` — protocolo da comparação OCM × Swin+UPerNet (Fase 2).
> 2. `docs/protocols/*.md` — o que cada artigo realmente diz, verificado na fonte, e `DIVERGENCES.md`.
> 3. Este documento.
>
> As seções corrigidas trazem um bloco **"Revisão 29/10/2026"**; o texto original foi mantido acima de cada
> bloco para registrar o raciocínio. O estado da execução e as pendências estão na seção 6, no fim.
> O texto como foi escrito originalmente está no histórico do git (primeiro commit deste arquivo).

---

## 1. Visão geral

**Pergunta central:** a tripla de bandas R-G-NIR, consolidada na literatura pelo OmniCloudMask (OCM), é de fato a combinação mais separável entre as 286 possíveis (3 de 13 bandas do Sentinel-2) — medida por um classificador linear validado por cross-validation, aplicado com o mesmo protocolo tanto à reflectância bruta quanto à representação aprendida de um foundation model (DOFA)? E essa conclusão se mantém entre arquiteturas (CNN vs. transformer)?

**Dois desfechos igualmente válidos** (não é "correr atrás do próprio rabo" se R-G-NIR for confirmado — ver seção 2.7):
- Se outra combinação vencer: retreino confirmatório, resultado de "descoberta".
- Se R-G-NIR for confirmado: primeira verificação exaustiva e independente (estatística + aprendida) de uma escolha que, até hoje, só foi validada por eliminação retroativa de uma única arquitetura.

---

## 2. Decisões de design e seus porquês

### 2.1 OmniCloudMask (OCM) — o que o artigo realmente diz

- **Não é uma arquitetura, é um ensemble de dois modelos U-Net** (RegNetY_004 e ConvNeXtV2-nano), combinados por soft voting. Sempre que for treinado/citado, usar "ensemble do OmniCloudMask", nunca "a arquitetura".
- **Seleção de bandas: eliminação retroativa, não busca exaustiva.** Partindo das 13 bandas do Sentinel-2, os autores removeram canais iterativamente sempre que a ausência não degradava o desempenho de validação de uma arquitetura fixa. Convergiu para R (B04), G (B03) e NIR — **especificamente B8A (20m, reamostrada para 10m), não B08**. Confirme isso no pipeline de dados antes de treinar — é fácil trocar por engano, já que B08 também é "NIR" em outras convenções.
- **Esse processo não garante o ótimo global** entre as C(13,3)=286 combinações — é sequencial, guloso, avaliado por uma única arquitetura. É essa lacuna que a Fase 3/4 do projeto preenche.
- **Métrica do paper: BOA (Balanced Overall Accuracy)**, não F1/IoU. Treino com cross-entropy loss. Se for comparar seu R-G-NIR retreinado contra o valor publicado por Wright et al. (2025), calcule BOA — comparar F1/IoU contra um número publicado em BOA não significa nada.
- **Dataset de treino do artigo original: CloudSEN12 sozinho** (L1C + L2A das mesmas 8.490 patches = 16.980 patches), mais augmentations sintéticos específicos de domínio (image tear, random rectangle, scene edge) para simular artefatos. **"Hard negatives" e "scribble" como datasets adicionais só entraram em versões posteriores do pacote open-source** — não fazem parte da metodologia do paper de 2025. Confirmado na fonte: o dataset combinado publicado (CloudSEN12 + KappaSet + OCM hard negative + OCM scribble, ~103.548 pares imagem-rótulo) é o que treinou os **pesos v4**, não os do artigo. Ou seja: reproduzir a metodologia do paper é inteiramente viável com o CloudSEN12+ que você já vai usar; não precisa de dados privados. **Implicação para a comparação de fidelidade (seção 2.9):** ao comparar seu R-G-NIR retreinado contra o BOA publicado, confirme contra qual versão dos pesos/dataset o número de referência foi reportado — comparar contra o BOA dos pesos v4 (treinados em ~6× mais dados) penalizaria injustamente sua reprodução, que usa só o CloudSEN12+.
- **Normalização: Z-score dinâmico + treino multirresolução** — pilares que permitem ao modelo generalizar entre sensores sem treino específico por sensor.

> **Revisão 29/10/2026.**
> - **Versões dos pesos, confirmadas no changelog do modelo:** V1 (o paper) usa regnety_004 + convnextv2_nano
>   treinados só no CloudSEN12 High. A troca para edgenext_small aconteceu na **V2, ainda sem dados novos**, e os
>   dados extras (KappaSet, hard negatives etc.) entram a partir da V3. A Fase 2 usa os backbones do paper,
>   não os do pacote atual (ADR-0023 D6). Detalhes em `docs/protocols/ocm_protocol.md`.
> - **Os pesos V1, que produziram os números do paper, não carregam mais** num PyTorch atual (DIVERGENCES D13).
>   Todo o projeto usa `omnicloudmask==1.7.0` com os pesos mais recentes, comparáveis entre si mas não com o paper.
> - **Hiperparâmetros de treino do OCM (resolvido em 04/12/2026).** Os dois conjuntos de números têm fonte e
>   descrevem versões diferentes. O artigo (V1) diz 50 + 50 épocas e LR inicial 0,005. O caderno público, publicado
>   com os pesos V2 e atualizado para a V3, usa 15 + 15 épocas e `base_lr = 1e-3`. O protocolo compartilhado usa
>   as épocas do caderno e busca o LR de cada rede (ADR-0023 D2 e D5, DIVERGENCES D15). A configuração de cada
>   modelo, com a fonte de cada valor, está em `docs/protocols/configuracoes_de_treino.md`.
> - **O "frozen" do `fine_tune` não congela nada aqui**, nem no notebook do OCM: o `Learner` é criado sem
>   splitter, então há um único grupo de parâmetros. Na prática são duas fases one-cycle sobre a rede inteira,
>   com LR `base_lr` na primeira e `base_lr/2` na segunda (`train/progress.py`).

### 2.2 Swin+UPerNet / STUPmask (Pang et al., 2026)

- Nome oficial dos autores: **STUPmask**. Na proposta usei "Swin+UPerNet" deliberadamente nas seções de metodologia, porque "STUPmask" é o modelo treinado com a configuração nativa deles — usar esse nome para a sua versão restrita a R-G-NIR seria impreciso, do mesmo jeito que "a arquitetura do OmniCloudMask" era impreciso para o ensemble.
- **Configuração nativa para Sentinel-2: 7 bandas, do azul ao SWIR** — especificamente B02, B03, B04, B08, B10 (Cirrus), B11, B12. Exclui as red-edge (B5, B6, B7, B8A) e vapor d'água (B9). Fonte: Seção 3.2 do artigo ("Model training and construction").
- **Por que restringir a R-G-NIR mesmo sabendo que o nativo é melhor:** treinar com 7 bandas introduziria DOIS confundidores na comparação CNN-vs-transformer (arquitetura E quantidade de banda), além de o OCM não aceitar 7 canais sem alterar a primeira camada (o que descaracterizaria "a arquitetura do OCM"). O Swin-R-G-NIR vai ter desempenho inferior ao STUPmask nativo — isso é esperado e correto, é o preço do experimento controlado. **Nunca reportar esse número como "o desempenho do STUPmask".**
- Citação completa: Remote Sensing of Environment, 2026, v. 334, artigo 115206. DOI: 10.1016/j.rse.2025.115206.

> **Revisão 29/10/2026.**
> - **A lista de 7 bandas não está literalmente na Seção 3.2.** O artigo só diz que as bandas vão do azul ao
>   SWIR, sem o termal. B02, B03, B04, B08, B10, B11, B12 é uma **inferência por analogia** com a lista do
>   Landsat 8, que a mesma seção enumera. A inferência é razoável, a atribuição como citação literal não é
>   (DIVERGENCES D4). Qual NIR também não está escrito; a Tabela 1 do artigo classifica B08 como NIR e B8A como
>   red edge, o que favorece B08 — registrar como decisão do projeto.
> - **O STUPmask é binário** (nuvem / não nuvem): não tem classe sombra em nenhum lugar do artigo. Na
>   configuração nativa ele só participa do experimento de nuvem (`docs/protocols/stupmask_protocol.md`).
> - **Código e pesos não são públicos.** O modelo precisa ser retreinado, com cerca de 70% dos hiperparâmetros
>   escolhidos pelo projeto (LR, batch, épocas, inicialização e augmentations não constam do artigo).
> - **Contradição interna sobre o treino em Sentinel-2:** a Seção 2.2 diz que o CloudSEN12 é treino; a 3.2 diz
>   que o modelo foi treinado em L8 Biome + CMC. Isso decide se o BOA de 93,64% no teste do CloudSEN12 vem de um
>   modelo que viu o CloudSEN12 (DIVERGENCES D1, em aberto até os autores responderem).

### 2.3 DOFA (Xiong et al., 2024) — por que ele, e como usar

- **Por que não DINOv3:** modelos pré-treinados em fotografia natural (DINOv3 incluído, mesmo a variante SAT-493M, que é treinada em RGB de satélite Maxar — ainda visível, não multiespectral) tratam qualquer entrada como 3 canais RGB. Isso penaliza artificialmente combinações de banda fora do espectro visível (~84–120 das 286 combinações têm zero banda visível, dependendo de contar B1 como visível ou não).
- **DOFA é multimodal**: pré-treinado simultaneamente em 5 sensores — Sentinel-1 (SAR), Sentinel-2 (multiespectral real), Gaofen-2, NAIP (RGB aéreo) e EnMAP (hiperespectral). A entrada é condicionada pelo **comprimento de onda central de cada banda em micrômetros** (não nanômetros — converter: B11 = 1610nm = 1,61µm), via uma hiper-rede que gera os pesos da camada de patch embedding dinamicamente. Isso elimina o viés RGB e também resolve sozinho a questão de "ordem dos canais" que discutimos antes (não importa a ordem, o modelo recebe o comprimento de onda explicitamente).
- **Aceita qualquer número de bandas simultaneamente** (2, 3, 4, 13, 202...) — é por isso que o LOBO (seção 2.6) é possível: rodar com as 13 bandas de uma vez e remover uma por vez.
- **Patch size 16, fixo**, independente do `patch_size` passado no construtor (há uma inconsistência conhecida na variante "huge/patch14" do wrapper torchgeo — evitar essa variante; usar "large" ou "base").
- **Números da arquitetura (DOFA-Large, confirmados nos docs do torchgeo):** `embed_dim=1024, depth=24, num_heads=16, patch_size=16, img_size=224`. **A dimensão do vetor que o DOFA produz é 1024** — é o tamanho de cada amostra que entra no classificador linear (2.4). (DOFA-Base seria 768; DOFA-Small, 384. Usar o Large.)
- **Geometria dos tokens — a chave do "bloco 16×16":** um recorte de 224×224 é fatiado pelo ViT numa grade de blocos de 16×16 px. Como 224÷16 = 14, isso dá **14×14 = 196 tokens** (+ 1 token CLS = 197). Cada token é um vetor de 1024-D que resume o seu bloco de 16×16. A relação a fixar na cabeça: **1 token ⟷ 1 bloco de 16×16 px ⟷ 1 vetor de 1024-D**. É por isso que a pureza (2.5) é avaliada por bloco de 16×16 — cada bloco corresponde a exatamente um token, e a pureza decide se aquele token vira amostra rotulada da classe.
- **⚠️ Nota de atenção — "14" é o lado, "196" é o total (erro fácil de repetir na dissertação/apresentação):** 224÷16 = 14 é o número de blocos **por lado**. Como a grade é 2D, o número de tokens é o lado ao quadrado: 14 × 14 = **196** (não 14). Uma fatia de 224×224 rende **196 vetores**, não 14. Consequência de escala: com 1 recorte por patch, os candidatos são ~8.490 × 196 ≈ 1,66M blocos (2.8) — se alguém contar "14 por fatia", subestima em ~14×.
- **Tamanho de imagem: pesos publicados são para 224×224.** Testei a arquitetura (sem pesos, só estrutura) e confirmei: `img_size` é parâmetro do construtor, então 512×512 instancia sem erro, mas o `pos_embed` salvo no checkpoint pré-treinado é do tamanho de 224 — carregar pesos pré-treinados com img_size=512 vai dar mismatch de shape no embedding posicional (silenciosamente ignorado com `strict=False`, ficando com posição aleatória, não a pré-treinada). **Decisão: usar recorte de 224×224 de cada cena (não redimensionar o patch 509×509 inteiro), preservando o GSD de 10m.**
- **Por que recortar e não redimensionar (motivo físico, não só técnico):** espremer 509→224 mudaria o GSD — cada pixel passaria a representar ~23m em vez dos 10m nativos, alterando a escala de textura que o DOFA espera do pré-treino. Recortar mantém os 10m. Já redimensionar mudaria a escala de tudo.
- **Cobertura e plano B:** um recorte de 224 cobre ~19% da área do patch de 509. Isso basta para *amostragem* (você precisa de tokens puros suficientes por classe, não de cobrir cada pixel). Se uma classe rara (nuvem fina, sombra) render poucos tokens puros, aí sim usar uma grade de recortes por patch (2×2 não sobreposto cobre ~448×448) ou recorrer ao tier p2000 (2.8). O recorte sempre sai da **região válida 509×509**, nunca do canvas 512 com padding (2.11).
- **Extrair da penúltima camada, não da última.** Confirmado direto no artigo (arxiv.org/html/2403.15356): a última camada está mais influenciada pelo objetivo de reconstrução do pré-treino (MAE); a penúltima captura características semânticas mais generalizáveis. Implementação: interceptar o forward pass ANTES do último bloco do transformer, não só antes do pooling.
- **Armadilha de implementação confirmada lendo o código-fonte real (torchgeo):** `forward_features()` SEMPRE retorna um vetor agregado (média dos patch tokens, ou só o token CLS) — nunca a sequência espacial de tokens. Para obter tokens por patch (essencial pra Fase 3, que precisa cruzar pureza espacial com a máscara), é necessário escrever uma variante do forward que intercepte a sequência completa antes da linha de pooling (`x[:, 1:, :].mean(dim=1)`), retornando `x[:, 1:, :]` diretamente — e fazer isso na saída da **penúltima** camada, não da última.

### 2.4 Métrica de separabilidade — classificador linear validado por cross-validation

- **Substitui a distância de Jeffries-Matusita (JM), removida do projeto.** A JM é um critério paramétrico (pressupõe distribuição Gaussiana multivariada por classe); no espaço de embeddings esse pressuposto é frágil, e qualquer métrica geométrica calculada após o UMAP herdaria o viés de "self-affirming clusters" (ver 2.13). A decisão foi medir separabilidade diretamente pela discriminabilidade das classes, sem pressuposto distribucional e sem redução de dimensionalidade no caminho do ranking.
- **Definição:** para cada uma das 286 combinações, treina-se um classificador linear simples (regressão logística ou SVM linear) sobre as amostras rotuladas, e a separabilidade da combinação é a métrica de classificação obtida por cross-validation — **F1-macro ou balanced accuracy**, nunca acurácia bruta (classes desbalanceadas: nuvem fina e sombra são raras; usar acurácia bruta enganaria, e alinha mal com a filosofia de BOA do resto do projeto). O ranking das 286 é a ordenação por essa métrica.
- **Por que substitui a JM sem perder o espírito dela:** na literatura clássica de seleção de bandas, a JM (e a Transformed Divergence) é valorizada justamente por correlacionar-se quase perfeitamente (~0,96–0,97) com a acurácia de um classificador real — muito acima de Bhattacharyya (~0,81). Ou seja, a JM sempre foi um *proxy* gaussiano da acurácia de classificação. O classificador linear cross-validado **é** essa acurácia, medida diretamente, sem o intermediário e sem o pressuposto.
- **Aplicado nos dois espaços com o MESMO protocolo** (mesmos folds, mesma métrica): (a) sobre o vetor de reflectância média das 3 bandas por patch, e (b) sobre o embedding do DOFA por patch. Isso isola a representação como única variável entre os dois rankings — exatamente o papel que a JM tinha na 2.7, agora sem pressuposto distribucional em nenhum dos dois lados.
- **Exemplo concreto do vetor "via reflectância" — o que difere do embedding do DOFA:** para o bloco 16×16 na posição (5,8) de uma cena, combinação R-G-NIR(B04,B03,B8A): tome a média dos 256 valores brutos de cada banda naquele bloco, multiplique pelo scale factor 0,0001 (2.17) para obter reflectância física em [0,1]. Se a média bruta de B04/B03/B8A for 1000/900/3600, o vetor é `(0,10; 0,09; 0,36)` — **3 números**, nada além disso. Um bloco de nuvem espessa, fisicamente brilhante e "achatado" nas três bandas, daria algo como `(0,75; 0,78; 0,80)` — três valores altos e parecidos entre si, contrastando com o padrão vegetação/solo (vermelho e verde baixos, NIR bem mais alto) do bloco claro. **Nenhuma rede neural participa desse cálculo** — é média aritmética sobre o dado bruto do satélite. Compare com o vetor "via DOFA" do mesmo bloco: sempre 1024 números, saídos de 24 camadas de transformer, não importa quantas bandas entrem. É essa ausência de qualquer rede no caminho da reflectância que garante que esse ranking não pode carregar nenhum viés aprendido pelo DOFA (ver 2.7, defesa contra "o embedding do DOFA não é o do modelo final").
- O rótulo de cada vetor de reflectância vem da MESMA máscara e do MESMO critério de pureza ≥70% usado para os tokens do DOFA (2.5) — não se recalcula nada; só o conteúdo do vetor daquele bloco muda entre os dois espaços (3 números vs. 1024).
- **Rodado sobre os embeddings BRUTOS do DOFA, sem UMAP.** A cross-validation regulariza contra o problema de "poucas amostras para muitas dimensões" (~1024-D no DOFA-Large) que originalmente motivou o UMAP — a regularização do classificador substitui a redução de dimensionalidade. Consequência direta: o UMAP sai do caminho do ranking e recua para visualização apenas (ver 2.13), dissolvendo a armadilha metodológica que dominava aquela seção.
- **Métrica primária: classificador linear** (mede se a informação de classe é *linearmente* acessível — o análogo direto do que a JM media). **Checagem de robustez: kNN** (separabilidade local/não-linear). Concordância do Top-N entre os dois valida o ranking; divergência é achado a reportar, não a esconder — é o papel que a antiga análise de sensibilidade do UMAP tinha, agora transferido para "linear vs. local".
- **Distância no kNN:** cosseno para os embeddings do DOFA (geometria de transformer, onde direção importa mais que magnitude), euclidiana para a reflectância bruta (grandeza física). O classificador linear primário não usa distância, então isso só afeta a checagem de robustez.
- **Custo:** treinar 286 classificadores × folds parece muito, mas regressão logística sobre alguns milhares de amostras × ~1024 dimensões custa segundos cada — ordens de grandeza abaixo dos forward passes do DOFA que já dominam a Fase 3 (2.14). Não é gargalo.

### 2.5 Granularidade do classificador linear vs. embeddings — como ficou resolvido

- DINOv3/DOFA tokenizam em patches de 16×16 — não existe "embedding por pixel". Para que o classificador linear rode na MESMA unidade amostral nos dois espaços, ele é calculado sobre o vetor de reflectância médio dos mesmos patches que geram os embeddings, não sobre pixels individuais isolados.
- **Não mascarar a imagem com preto** para isolar uma classe dentro de uma cena multi-classe — isso introduz uma região artificial fora da distribuição de pré-treino (bordas que o modelo nunca viu), que contamina os tokens legítimos via self-attention (mecanismo confirmado: ViT processa a imagem inteira, atenção é global). A alternativa correta — e a que está na proposta — é processar a cena ORIGINAL sem alteração, extrair todos os tokens nativos, e filtrar DEPOIS por pureza (≥70% de uma classe no bloco de 16×16 correspondente, usando a máscara de referência). Isso também é mais eficiente: 1 forward pass por cena gera amostras para todas as classes presentes, em vez de até 4 passes (um por classe) com mascaramento.
- **⚠️ Ordem correta (fácil de inverter por engano): o DOFA processa os 196 blocos SEMPRE, independente de pureza — a pureza filtra DEPOIS, nunca antes.** Não existe "processar só se já for puro": dentro do transformer cada bloco atende a todos os outros via self-attention (2.3), então o vetor de qualquer bloco só existe depois de UM forward pass sobre a fatia 224×224 inteira. O fluxo é: (1) 1 forward pass → 196 vetores, misturados e puros juntos; (2) SÓ ENTÃO, olhando a máscara, decide-se por bloco se ≥70% de uma classe → guarda o par (vetor, rótulo); senão, descarta o vetor. Inverter essa ordem (tentar "pular" blocos impuros antes do forward) não é possível na arquitetura e não deve aparecer na descrição do método.
- **Por que processar a cena inteira, sem mascarar preto, é também a garantia de comparação justa entre as 286 (argumento de imparcialidade):** como a fatia 224×224 e os rótulos de pureza por bloco dependem só da máscara — nunca das bandas — fixá-los UMA VEZ e reaproveitar nas 286 garante que toda combinação seja avaliada exatamente no mesmo conjunto de posições/amostras. Só o conteúdo do vetor muda entre combinações (porque as bandas mudam); o conjunto de amostras comparado, não. Se a fatia ou a pureza fossem recalculadas a cada combinação, uma combinação poderia "vencer" só por ter calhado de um conjunto de amostras mais fácil, não por ser de fato mais separável — a comparação deixaria de ser justa.
- O cálculo de pureza (passo 3 abaixo) **não depende da combinação de bandas** — só da máscara — então é feito uma vez por imagem e reaproveitado nas 286 combinações. Isso evita recalcular 286× a mesma coisa.
- **⚠️ Distinção conceitual (fácil de confundir): rotular ≠ classificar com o classificador linear.** São duas coisas separadas. (1) *Rotular* cada token — saber a classe dele — é **leitura da máscara de referência**, não predição: para o token em (i,j), conta-se a classe majoritária no bloco 16×16 correspondente da máscara; ≥70% define o rótulo, senão descarta. A máscara é a verdade anotada por especialistas; nenhum classificador é necessário para saber a classe. (2) O *classificador linear* (2.4) vem **depois** e faz outra coisa: dado o conjunto de vetores já rotulados, mede o quão bem eles se separam — a acurácia dele é a nota de separabilidade da combinação, não um meio de descobrir classes. Fluxo: 1 forward pass → 196 vetores → máscara **rotula** os puros → classificador linear **rankeia**.

### 2.6 LOBO — Leave-One-Band-Out (Chowdhury et al., 2026)

- Referência: Chowdhury, S. R. et al. "From Bands to Depth: Understanding Bathymetry Decisions on Sentinel-2." arXiv:2601.12636, 2026.
- Por que essa referência e não Zeiler & Fergus (2014): Zeiler & Fergus introduziram oclusão **espacial** (cobrir região da imagem) para classificação com CNN estilo AlexNet — uma analogia, não a mesma técnica. O Chowdhury et al. faz **leave-one-band-out** literalmente — remoção de canal espectral, não de região espacial — aplicado a Sentinel-2 com um modelo baseado em Swin Transformer, numa tarefa de regressão (profundidade batimétrica). É o mesmo eixo de operação (canal, não espaço) e o mesmo domínio (Sentinel-2). Citação muito mais precisa.
- **Importante: o Swin Transformer do Chowdhury et al. não tem relação metodológica com o seu Swin+UPerNet da Fase 2/4** — é coincidência de nome de arquitetura entre os dois trabalhos, não um "fio condutor" real. Não reivindicar essa conexão na redação.
- Implementação: rodar o DOFA com as 13 bandas simultaneamente (ele aceita qualquer número de canais), depois repetir removendo uma banda por vez (13 execuções extras), comparando a mudança no embedding/separabilidade. É inferência, não treino — barato computacionalmente.
- **⚠️ O DOFA nunca é treinado, aqui ou em qualquer lugar do projeto — pesos sempre congelados.** "Rodar de novo" é só inferência. O DOFA sozinho não produz um número comparável (só vetores de 1024-D); quem faz essa ponte é **o mesmo classificador linear da 2.4**, retreinado a cada rodada porque os embeddings de entrada mudaram. Retreinar o classificador linear é barato (regressão logística, segundos); o que fica congelado é o DOFA.
- **Mecanismo passo a passo, com a ponte do classificador linear explícita:** (1) DOFA roda com as **13 bandas reais** sobre os blocos puros → embeddings de 1024-D → classificador linear treinado (CV, F1-macro) → separabilidade "completa" (S-completo). (2) Escolhe-se uma banda, ex. B11: substituem-se os valores de pixel dessa banda pela média dela sobre os pixels válidos (`x_c^{(-b)} = x_c` se `c≠b`, `= média_b` se `c=b` — mesma equação do artigo original); as outras 12 bandas permanecem reais; o DOFA continua recebendo 13 canais e 13 comprimentos de onda (o formato não muda, só o conteúdo de um canal fica neutro). (3) Roda-se o DOFA de novo (inferência) sobre os mesmos blocos → novos embeddings → classificador linear retreinado → separabilidade "sem B11" (S-sem-B11). (4) Compara-se S-completo menos S-sem-B11: diferença grande = banda insubstituível; diferença pequena = banda redundante (a informação dela já estava coberta por outra banda correlacionada — daí "mapa de **redundância**", não só "importância"). (5) Repete-se (2)-(4) para cada uma das 13 bandas, sempre contra o mesmo S-completo do passo (1) — nunca a partir do trio vencedor das 286.
- **Exemplo do artigo original (batimetria, adaptar a intuição para separabilidade):** LOBO revelou que remover o Verde aumentava o erro em 0,818 m, remover o Azul em 0,531 m, remover o Vermelho em só 0,223 m — o Verde era, de longe, o mais insubstituível. A mesma lógica aplicada ao seu caso: se neutralizar o B8A prejudica muito a separação nuvem/claro mas neutralizar o B09 quase não muda nada, é porque B09 provavelmente tem informação redundante com bandas vizinhas.
- **Este é o LOBO "amplo" (13→12 bandas) — distinto e independente do experimento das 286 (3 bandas), nunca derivado dele.** Os dois são pipelines paralelos que nunca compartilham embeddings, cada um montando sua própria entrada a partir dos pixels brutos:

| | Nº de canais na entrada do DOFA | Nº de forward passes | Pergunta que responde |
|---|---|---|---|
| Experimento das 286 (2.4) | sempre 3 (variando QUAIS 3) | 286 | qual trio de bandas separa melhor as classes |
| LOBO (esta seção) | sempre 13 (variando QUAL está neutralizada) | 14 (1 completo + 13 variantes) | quais bandas, no espectro completo, são redundantes entre si |

  Não existe "separar 3 de dentro de um vetor de 13" — cada experimento monta sua entrada do zero, direto dos pixels do stack de 13 bandas em disco, com o número de canais que sua pergunta específica exige. O LOBO nunca parte do trio vencedor das 286; é por isso que o mapa de redundância é um entregável independente do resultado de banda (2.7).
- **Extensão possível (não é o LOBO documentado, é uma variante proposta):** repetir o mesmo mecanismo, mas partindo do TRIO VENCEDOR (3 bandas) em vez das 13 — neutralizando uma das 3 por vez, para auditar se as 3 bandas do trio final contribuem igualmente ou se uma é quase dispensável mesmo dentro do trio. Útil como checagem extra de robustez do resultado final, complementar à Fase 4, mas distinto do LOBO amplo acima.

### 2.7 Por que um resultado confirmatório (R-G-NIR vencer de novo) não é circular

- Antes deste projeto, "R-G-NIR é o melhor trio" era sustentado por **um único caminho**: eliminação retroativa de Wright et al., avaliada pelo desempenho de UMA arquitetura, a partir de UM ponto de partida nas 13 bandas.
- Este projeto testa isso por **duas representações independentes da arquitetura final** (reflectância bruta vs. embeddings do DOFA), sob o **mesmo classificador linear de separabilidade**, sobre **todas as 286 combinações**, não uma busca gulosa. A independência dos dois rankings vem das representações serem genuinamente diferentes (física crua vs. aprendida) com a métrica mantida fixa — isolando o efeito da representação, que é o único fator que varia. Confirmar R-G-NIR por esse caminho é validação convergente — só seria circular se o desenho do experimento garantisse a resposta de antemão, o que não é o caso (a busca poderia, em princípio, ter encontrado outra coisa).
- Mesmo no cenário confirmatório, o projeto entrega: (1) comparação CNN-vs-transformer com avaliação cross-domain (Objetivo 1, independente do resultado de banda); (2) resposta empírica rigorosa a uma pergunta nunca testada exaustivamente; (3) mapa de redundância espectral entre bandas (Opção 1 + LOBO), útil para qualquer adaptação futura a outro sensor ou região.
- **Defesa contra a crítica "o embedding do DOFA não é o embedding do OCM/Swin+UPerNet, logo o ranking não vale":** crítica legítima — o DOFA foi pré-treinado com objetivo próprio (reconstrução mascarada, transformer), não com a tarefa/arquitetura final. Por isso o ranking da Fase 3 é tratado como **triagem** (evita treinar as 286 combinações do zero, computacionalmente inviável em 24 meses), nunca como resposta final. A **Fase 4 retreina de verdade** a combinação vencedora com o mesmo protocolo de treino da Fase 2, medindo o BOA real — é aí que a hipótese da triagem é empiricamente testada. Se a Fase 4 não confirmar, isso não invalida o projeto: é, por si só, um achado sobre os limites de usar separabilidade de foundation model como proxy de arquitetura treinada (ver primeiro bullet desta seção — "resultado de descoberta"). Reforço adicional: o ranking via reflectância bruta (2.4) não passa por nenhuma rede neural — nenhum viés do DOFA pode estar presente nele — então a concordância entre os dois rankings (reflectância + DOFA) já é evidência de que a separação não é artefato específico da arquitetura do DOFA, antes mesmo de chegar à Fase 4.

### 2.8 O número "50.000 patches/classe" — removido da proposta; o que ficou no lugar

- **Decisão final: o número foi removido do texto da proposta.** Não havia origem real — estava no documento original antes da nossa conversa, nunca foi derivado por nenhum de nós, e a conta (seção abaixo) mostra que não é nem um piso estatístico nem algo verificável sem rodar o filtro de pureza nos dados reais. A proposta agora ancora a amostragem no número real e verificável do CloudSEN12+: **8.490 cenas de alta qualidade no split de treino** (Tabela 1 do artigo), sem inventar um teto numérico de patches por classe.
- A conta de candidatos abaixo continua útil **como guia de implementação** — só não vai mais para o texto da proposta como um número fixo defendível.

| Tier | Treino | Validação | Teste | Tamanho |
|---|---|---|---|---|
| p509 High | 8.490 | 535 | 975 | 509×509 |
| p509 Scribble | 8.785 | 560 | 655 | 509×509 |
| p509 Nolabel | 29.400 | — | — | 509×509 |
| p2000 High | 687 | 77 | 85 | 2000×2000 |

  Volume total High-quality: ~5,99 bilhões de pixels (confirmado: 10.000×509² + 849×2000² ≈ 5,99×10⁹, bate com a Figura 1 do artigo).

- **Cálculo de candidatos (treino, p509 High, janelas de 224×224 sem reamostragem):**
  - 1 recorte/imagem: 8.490 × 196 tokens ≈ 1,66 milhão de candidatos (4 classes somadas).
  - Grid 2×2 (4 recortes/imagem, não sobreposto): 8.490 × 4 × 196 ≈ 6,66 milhões.
  - **p2000 High como plano B**: cada patch de 2000×2000 cabe um grid 8×8 = 64 janelas de 224×224 → 687 × 64 × 196 ≈ 8,6 milhões de candidatos — mais que o p509 inteiro, com 12× menos patches de origem. Usar como fonte adicional se uma classe rara (nuvem fina, sombra) não atingir o teto no p509.
  - Combinando p509 + p2000 (treino, High): ~15,3 milhões de candidatos totais, antes do filtro de pureza.
- **O que falta**: a fração exata de pixels por classe no CloudSEN12+. O artigo reconhece desbalanceamento (nuvens opacas/ovais mais comuns que finas/alongadas) mas não publica (ou não achei) a proporção exata. **Primeiro teste empírico da Fase 3: rodar o filtro de pureza nos dados reais e contar quantos patches puros cada classe rende** — esse número, levantado empiricamente, é que deve definir o tamanho da amostra por classe, não um valor fixado de antemão.
- Resposta pronta pra arguição: *"O split de treino do CloudSEN12+ tem 8.490 cenas de alta qualidade; cada uma permite até 196 tokens candidatos de 16×16 via DOFA, dando uma população de até ~1,6 a 6,6 milhões de patches candidatos dependendo do número de recortes por imagem. O número exato de patches puros por classe é levantado empiricamente ao rodar o filtro de pureza nos dados reais; o tier p2000 High serve como fonte adicional se uma classe rara render poucos patches."*
- Nota lateral sem importância pro projeto: os intervalos de cobertura de nuvem por ROI que você levantou têm uma sobreposição aparente (low-cloudy 25–65% e mid-cloudy 45–65%) — provavelmente erro de transcrição da fonte original (possivelmente devia ser 25–45% para low-cloudy). Não usar sem checar o artigo direto.

---

### 2.9 Métricas da Fase 2 — BOA via protocolo CMIX, não só F1/IoU

- A proposta avalia por F1-score, IoU **e** BOA nos três experimentos binários do protocolo CMIX (Skakun et al., 2022): **cloud/no-cloud**, **sombra**, **válido/inválido**. Isso não é redundante com F1/IoU — são públicos diferentes: F1/IoU por classe (4 classes: claro, nuvem espessa, nuvem fina, sombra) dá a granularidade que o projeto precisa para a análise de separabilidade; BOA nos experimentos binários do CMIX é o que permite comparação direta com a literatura, porque é exatamente o protocolo que Wright et al. (2025) e Pang et al. (2026) usam.
- **Validação de fidelidade**: o experimento binário "cloud/no-cloud" do CMIX é especificamente o que se compara ao valor de BOA publicado por Wright et al. (2025) para o OmniCloudMask com R-G-NIR — é esse número, não o BOA dos outros dois experimentos (sombra, válido/inválido), que serve como checagem de fidelidade da reprodução.
- Fonte do protocolo: Skakun, S. et al. "Cloud Mask Intercomparison eXercise (CMIX): An evaluation of cloud masking algorithms for Landsat 8 and Sentinel-2." Remote Sensing of Environment, 274, 112990, 2022. Distinto do Paperin et al. (2021), que é sobre a coleção de pixels PixBox especificamente, usada *dentro* do framework CMIX como um dos datasets de referência.
- Detalhe do OCM: agrupa nuvem espessa + fina numa única classe "nuvem" para fins de comparação no experimento cloud/no-cloud — manter essa convenção ao calcular o BOA comparável.

> **Revisão 29/10/2026.**
> - **Os três experimentos implementados são clear, cloud e shadow**, cada um binário um-contra-o-resto, como no
>   OCM — não "nuvem, sombra, válido/inválido". O CMIX em si roda **um** experimento só (nuvem × não nuvem) e
>   exclui sombra explicitamente. O que o projeto chama de "protocolo CMIX" são as fórmulas de OA/BOA/PA/UA do
>   CMIX aplicadas aos três experimentos; dizer isso na metodologia (`docs/protocols/cmix_protocol.md`).
>   F1 e IoU não fazem parte do CMIX; são acréscimo do projeto.
> - **Não existe BOA publicado do OCM no teste do CloudSEN12+**: o CloudSEN12 é o conjunto de treino do OCM, e o
>   paper só reporta PixBox Sentinel-2, PixBox Landsat 8 e PlanetScope. A checagem de fidelidade foi feita no
>   **PixBox Sentinel-2** contra o notebook de referência do pacote 1.7.0: diferença de −0,07, +0,08 e +0,70 pp
>   em clear, cloud e shadow, dentro da faixa explicada pela cena ausente do arquivo Zenodo (DIVERGENCES D11).
>   O número no CloudSEN12+ (94,32 / 93,91 / 88,02) é desempenho in-domain, sem alvo publicado.
> - Comparar com os valores do paper exige os pesos V1, que não carregam mais (D13). Por isso o ADR-0023 D3
>   prevê a variante `ocm-rgn-cs12-native` (9–50 m, LR do paper), treinada pelo projeto, como checagem de
>   fidelidade do *treino*. Ela ainda não foi treinada.

### 2.10 Teste estatístico para comparar BOA — qual variante de Wilcoxon (decisão fechada: signed-rank pareado por cena)

- **Decisão fechada na proposta: Wilcoxon signed-rank pareado por cena de teste.** Isso corrige uma conclusão anterior destas notas, que assumia comparação por seed e apontava rank-sum/Mann-Whitney — a mudança vem de decidir *qual é a unidade amostral*, não de mudar de ideia sobre estatística.
- **Por que a normalidade não é o critério de escolha entre as variantes.** As duas variantes do Wilcoxon são não-paramétricas (nenhuma pressupõe normalidade) — por isso Wilcoxon em vez de teste t se justifica pela não-normalidade do BOA (métrica limitada em [0,1], sujeita a efeito teto). Mas o que decide *entre* signed-rank e rank-sum é o pareamento, não a normalidade:
  - **Wilcoxon signed-rank**: amostras **pareadas** (cada observação de um grupo corresponde a uma específica do outro).
  - **Wilcoxon rank-sum (= Mann-Whitney U)**: amostras **independentes**.
- **Por que pareado por cena é a escolha certa aqui.** Se as duas configurações (ex.: R-G-NIR vs. combinação alternativa; ou OCM vs. Swin+UPerNet na Fase 2) são avaliadas **no mesmo conjunto de teste, cena a cena**, então cada cena de teste gera um par (BOA da config A, BOA da config B) — dados legitimamente pareados. É um padrão reconhecido em ML: "diferentes algoritmos avaliados exatamente sobre os mesmos dados de teste" são amostras pareadas, e o signed-rank é a variante correta.
- **Vantagem de poder estatístico:** o pareamento por cena controla a dificuldade intrínseca de cada cena (algumas são intrinsecamente mais difíceis) e dá ~975 pares (as cenas do split de teste do CloudSEN12+), contra os poucos pontos que uma comparação por seed daria. Comparar distribuições de seeds (n=5 vs. n=5) com Mann-Whitney tem poder baixíssimo — é a opção mais fraca e foi por isso descartada.
- **Papel das múltiplas seeds neste desenho:** com o teste pareado por cena, as seeds deixam de ser a unidade do teste estatístico e passam a servir para estimar robustez/variabilidade do treino (reportar média ± desvio do BOA entre seeds). Uma forma limpa de combinar: fixar uma seed representativa (ou agregar as predições por voto/média entre seeds) para gerar o BOA por cena que entra no signed-rank, e reportar a dispersão entre seeds à parte.
- **O que NÃO é teste estatístico:** comparar contra o BOA *publicado* na literatura — do outro lado há só um número, não uma distribuição. Isso seria checagem de fidelidade, não Wilcoxon. Decisão do projeto: **não há comparação contra a literatura**; todos os modelos comparados são treinados internamente, gerando distribuições reais dos dois lados.
- Em Python: `scipy.stats.wilcoxon` (versão pareada/signed-rank) — **não** `scipy.stats.mannwhitneyu`/`ranksums`, dado que a comparação é pareada por cena. Atenção a empates de BOA idênticos entre cenas (o scipy usa aproximação normal e emite warning; para amostras menores, considerar o método exato via `pratt`/`zsplit` ou o pacote `coin` em R).
- Mesma lógica (signed-rank pareado por cena) se aplica à extensão condicional com o Swin+UPerNet.

> **Revisão 29/10/2026.**
> - **O que está implementado** (`train/comparison.py`): o BOA de cada patch de teste é calculado para cada seed,
>   tirada a média entre as seeds por patch, e só então roda o signed-rank pareado. É a opção "agregar entre
>   seeds" desta seção, mas agregando o BOA, não as predições.
> - **O número de pares não é 975.** O BOA fica indefinido num patch onde a classe (ou o seu negativo) não
>   aparece, porque a especificidade ou a sensibilidade fica sem denominador. Pares válidos: cerca de 705
>   (clear), 767 (cloud) e 655 (shadow) (`docs/protocols/ocm_protocol.md`).
> - **EM ABERTO — unidade de pareamento.** "Cena" no código é o patch. Os 975 patches de teste vêm de **195 ROIs,
>   5 patches por ROI** (mesmo local, datas diferentes), e cada ROI cai inteiro num único split. Patches do mesmo
>   ROI não são independentes, então o teste sobre 975 patches superestima a significância (pseudo-replicação).
>   Proposta, mantendo a decisão de signed-rank pareado: agregar por ROI (somar as matrizes de confusão dos 5
>   patches) e testar sobre os ~195 ROIs, ou usar bootstrap por ROI. O `roi_id` já é guardado no cache local.
> - **EM ABERTO — complementos ao p-valor.** Com centenas de pares, diferenças minúsculas dão p pequeno.
>   Reportar também: tamanho de efeito com intervalo de confiança (bootstrap hierárquico sobre ROIs e seeds),
>   BOA agregado por seed (média ± desvio por arquitetura) e correção de Holm para os três experimentos.
> - **Teste L2A como resultado secundário** (ADR-0023 D5): as mesmas 975 cenas em L2A, reportadas à parte, nunca
>   somadas ao resultado principal nem tratadas como evidência independente.
> - **Implementado em 11/11/2026** (`eval/phase2.py`; roda em `notebooks/00_baselines/score_ocm_cloudsen12.ipynb`): a inferência salva a
>   matriz de confusão de cada patch e experimento, por seed e nível, para regnety e convnext isolados, o ensemble
>   OCM e o Swin, numa passada só. Delas saem: o BOA do split inteiro por seed (média ± DP), e o Wilcoxon pareado
>   OCM × Swin **por ROI** (matrizes dos 5 patches somadas) e por patch, ambos com diferença média, intervalo de
>   95% por bootstrap que reamostra ROIs, mediana, fração de unidades em que o OCM é melhor e p ajustado por Holm
>   nos três experimentos; e, por ROI, cada backbone do OCM sozinha × Swin, para separar o efeito do ensemble.
>   O BOA por patch do caminho novo coincide com o do pipeline anterior (testado, e conferido no notebook contra
>   os CSVs antigos).
>   O mesmo notebook avalia as quatro versões do OmniCloudMask distribuídas pela biblioteca (pacote 1.7.0, modelos
>   1.0 a 4.0; nenhum número vem do artigo, que só descreve o treino da 1.0) nos
>   mesmos patches do cache, em L1C e L2A, e elas entram nas tabelas e nos gráficos como referência: OCM e Swin
>   treinados contra cada versão, por ROI. Não fazem parte da comparação controlada, porque foram treinadas com
>   outros dados e outra receita. O BOA por patch lido do cache é conferido contra o da avaliação anterior, lida do
>   arquivo remoto.
>   O notebook só chama `pipelines/phase2_eval.py`. Cada gráfico tem a sua célula, sob um título, e a mesma
>   sequência se repete para L1C e L2A: onde cada modelo fica (as quatro versões da biblioteca e as seeds dos
>   treinados); BOA por faixa da porcentagem de pixels da classe do experimento no patch (0–10%, 10–30%, 30–60%,
>   60–100%; em cloud, nuvem espessa + fina; em shadow, que ocupa menos do patch, 0–5%, 5–15%, 15–40%, 40–100%), um
>   gráfico de barras por experimento; e as tabelas dos testes
>   (OCM − Swin e cada backbone − Swin; OCM e Swin − cada versão da biblioteca). Tabelas e figuras ficam em
>   `cloudband_treino/results`.
>   Os gráficos e as tabelas descritivas seguem a convenção do CloudSEN12 (Aybar et al. 2022, Tabela 6): o BOA de
>   cada patch, e a mediana sobre os patches em que ele existe (com a classe e o complemento); o n de cada faixa
>   conta esses patches. Nos modelos treinados, a mediana é tirada por seed, e se reporta a média ± desvio entre as
>   seeds. Os testes pareados continuam por ROI, com as matrizes dos 5 patches somadas (2.10).
>   **Recorte corrigido em 15/11/2026 (DIVERGENCES D17):** o preenchimento de 509 para 512 fica à direita e embaixo,
>   não à esquerda como diz o README. O recorte antigo mantinha 3 colunas de preenchimento rotuladas como clear e
>   perdia 3 colunas reais. A avaliação é refeita com o recorte novo (arquivos `...-crop2-...`). Os modelos **não são
>   retreinados** (decisão de 15/11/2026): treino e validação usaram o recorte antigo, igual para as duas arquiteturas,
>   e isso deve ser declarado como limitação ao reportar. Detalhes e justificativa no D17.
>   Treinos futuros já usam o recorte certo; o cache local registra a revisão do recorte e copia de novo o que foi
>   copiado com outra. Para retreinar estas mesmas redes, é preciso uma nova PROTOCOL_REVISION (D17).

### 2.11 Pré-processamento (Fase 1) — o que precisa estar fechado antes de treinar

- **Reamostragem ao GSD de 10m é obrigatória e não é trivial.** O CloudSEN12+ entrega as 13 bandas, mas elas têm resoluções nativas diferentes: B2/B3/B4/B8 a 10m; B5/B6/B7/B8A/B11/B12 a 20m; B1/B9/B10 a 60m. Para alimentar tanto o DOFA (que espera um stack coerente) quanto qualquer combinação das 286, todas precisam estar no mesmo grid de 10m. **Decisão: reamostrar por vizinho mais próximo, não bilinear/cúbico.** O motivo é específico do projeto: interpolação suave inventa valores intermediários de reflectância que não existiam, o que distorceria tanto a separabilidade medida pelo classificador linear (que depende dos valores reais de reflectância da classe) quanto a pureza do bloco 16×16. Vizinho mais próximo preserva os valores medidos, ao custo de "blocos" visíveis nas bandas de 60m — aceitável, porque a unidade de análise é o token de 16×16, não o pixel individual.
- **Conferir se o CloudSEN12+ já vem reamostrado.** Algumas distribuições do dataset (ex.: a versão `.mls` no HuggingFace) já entregam tudo empilhado a 10m em 512×512; a versão GeoTIFF do ScienceDataBank pode preservar resoluções nativas. **Primeira tarefa concreta da Fase 1: abrir um patch e verificar o shape real de cada banda** antes de assumir qualquer coisa. Se já vier a 10m, a reamostragem é um não-problema; se não, é um passo de pipeline a versionar.
- **Padding: as imagens vêm de 509×509 preenchidas para 512×512 com zeros nas bordas inferior e esquerda.** Isso interage diretamente com o recorte de 224×224 da Fase 3 (seção 2.3): um recorte que caia sobre a faixa de padding alimentaria o DOFA com zeros, que viram tokens espúrios. **Regra: derivar a janela de recorte da região válida 509×509, nunca do canvas 512×512 cheio.**
- **Dois níveis de normalização, não confundir.** (1) Para o **treino das arquiteturas** (Fase 2), seguir o Z-score dinâmico do OCM — é parte da metodologia que se quer reproduzir. (2) Para a **extração de embeddings do DOFA** (Fase 3), a normalização é a esperada pelo DOFA (reflectância / 10000, clip [0,1]), porque o checkpoint pré-treinado foi calibrado nessa escala — aplicar Z-score dinâmico aqui colocaria a entrada fora da distribuição de pré-treino. São pipelines de normalização distintos para etapas distintas; documentar separadamente.

> **Revisão 29/10/2026.**
> - **Feito na Fase 2:** recorte da janela válida 509×509 (linhas 0–508, colunas 3–511 do canvas de 512) em
>   `datasets/cloudsen12.py`; Z-score dinâmico por patch e por canal, ignorando no-data, em `train/normalize.py`;
>   índices R-G-NIR fixados em `pipelines/phase0.py` (B04 = 3, B03 = 2, B8A = 8, base 0), conferidos contra a
>   tabela do cartão do dataset. O carregamento atual é via `tacoreader` (`tacofoundation:cloudsen12-l1c/-l2a`),
>   com uma cópia local das 3 bandas por sessão (`train/cache.py`).
> - **Ainda a verificar para a Fase 3:** a resolução real de cada uma das 13 bandas no arquivo. O cache atual só
>   guarda R-G-NIR; a Fase 3 precisa de outro cache com as 13 bandas em L1C.
> - **No-data nas imagens:** o cartão do dataset define 99 como no-data também para as bandas ópticas, e o código
>   segue isso. Um pixel real com valor exatamente 99 (reflectância 0,0099, possível em água escura no NIR) é
>   tratado como no-data; efeito esperado pequeno, mas vale citar como limitação.

### 2.12 Setup de treino da Fase 2 — o que fixar e o que herdar

- **Herdar do OCM o que é metodologia, fixar empiricamente o que é ajuste.** O que vem do paper e não se mexe: cross-entropy loss, Z-score dinâmico, treino multirresolução, augmentations sintéticos de domínio (image tear, random rectangle, scene edge). Isso é o que define "reproduzir o OCM"; alterar descaracteriza a comparação.
- **O que o paper não fixa publicamente (otimizador exato, LR, schedule, nº de épocas, batch) precisa ser declarado como decisão sua e mantido idêntico entre as arquiteturas comparadas.** O ponto crítico do experimento CNN-vs-transformer não é usar os "melhores" hiperparâmetros de cada um — é usar o **mesmo protocolo** para os dois, senão o resultado confunde "arquitetura melhor" com "hiperparâmetro mais bem ajustado". Default razoável e defensável para segmentação com backbone pré-treinado: AdamW, LR base na ordem de 1e-4 a 1e-3 com schedule cosseno e warmup curto, batch limitado pela VRAM (ver 2.14), early stopping por BOA de validação. **Registrar esses valores no texto da dissertação como escolha controlada, não como ótimo.**
- **Seeds múltiplas continuam importantes, mas o papel delas mudou com a decisão de 2.10.** Com o Wilcoxon signed-rank pareado por *cena* (não por seed), o teste estatístico não depende mais de ter muitas seeds — os ~975 pares vêm das cenas de teste. As seeds passam a servir para estimar a robustez/variabilidade do treino (média ± desvio do BOA) e para gerar um BOA por cena estável (via seed representativa ou agregação entre seeds — ver 2.10). Mínimo prático mantido: ~5 seeds por configuração, agora justificadas por robustez, não por poder do teste.
- **Fixar a seed também do split e do augmentation, não só da inicialização de pesos.** Reprodutibilidade real exige que a ordem dos dados e os augmentations aleatórios sejam determinísticos dado a seed; do contrário "5 seeds" varia em coisas que você não controla.

> **Revisão 29/10/2026 — esta seção foi substituída pelo `docs/adr/ADR-0023.md`.** O resumo do que vale:
>
> | Item | Decisão em vigor | Onde |
> |---|---|---|
> | Arquiteturas | Ensemble OCM (regnety_004 + convnextv2_nano, U-Net dinâmica do fastai) × Swin-T + UPerNet (HF transformers), 3 bandas R-G-NIR, saída em 4 classes | `models/` |
> | Inicialização | Pesos ImageNet nos encoders dos dois; decoders aleatórios | ADR D4 |
> | Multirresolução | 9–22 m para os dois (não 9–50 m): abaixo de 224 px o estágio 4 do Swin-T fica menor que a janela 7×7 | ADR D1 |
> | Otimizador e schedule | `fine_tune` do fastai, Adam com weight decay desacoplado 0,01, one-cycle (sobe e desce, já com warmup) — igual para os dois | ADR D2, D5 |
> | Épocas | 15 + 15 (notebook do OCM); proxy de busca 5 + 5 | `train/protocol.py` |
> | Batch | Efetivo 128 por acumulação de gradiente; micro-batch decidido uma vez num T4 (OCM 4, Swin 8) | `settings.json` na pasta de treino |
> | Learning rate | **O único hiperparâmetro que difere**: buscado para cada rede (cada backbone do OCM e o Swin) na mesma grade {3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2}, mesma seed, mesmo orçamento, mesmo critério, com regra de borda | ADR D2 |
> | Checkpoint | Menor cross-entropy na validação (não BOA) | ADR D2 |
> | Seeds | 0 a 4; a busca de LR usa só a seed 0 | `train/protocol.py` |
> | Precisão | fp16 com loss scaling, igual para os dois | `train/protocol.py` |
>
> A frase original "usar o **mesmo protocolo** para os dois" continua valendo, com uma exceção deliberada: um LR
> único penalizaria sistematicamente o transformer, e liberar a busca sem simetria de orçamento penalizaria o
> baseline. Por isso o LR é buscado por rede com orçamento idêntico (ADR-0023, "Rejected alternatives").
>
> **⚠️ Pendências encontradas na revisão de 29/10/2026 — decidir antes de treinar o Swin:**
>
> 1. **As augmentations não estão implementadas.** Image tear, random rectangle, scene edge e rotações/flips
>    estão declarados em `AugmentationConfig` e gravados em cada manifest, mas nenhum código os aplica
>    (`train/data.py` não transforma nada). Pelo critério desta própria seção ("herdar do OCM o que é
>    metodologia"), sem elas não se reproduz o OCM. No paper, sem augmentation o OCM perde cerca de 2 pp em clear
>    e 2,5 pp em cloud. A comparação continua simétrica (falta nos dois), mas o manifest descreve algo que não
>    aconteceu.
> 2. **Overfitting visível nas runs completas.** Nas três runs do OCM terminadas, o melhor checkpoint é sempre a
>    época 16 de 30 (a primeira da segunda fase) e a perda de validação só sobe depois: regnety s0 0,291 → 0,337,
>    regnety s1 0,287 → 0,327, convnext s0 0,304 → 0,375. As épocas 17–30 (~47% do custo) não entram no modelo
>    final. A falta de augmentation é a explicação mais provável. A célula de convergência do notebook só detecta
>    o caso oposto (melhor época no fim) e não sinaliza isso.
> 3. **A validação roda em resolução aleatória.** O callback de multirresolução também redimensiona os batches de
>    validação (o manifest confirma: 4.513 resoluções sorteadas por época = 4.245 batches de treino + 268 de
>    validação). O LR e o checkpoint são escolhidos por uma perda medida em 9–22 m, enquanto o teste é a 10 m.
>    Correção: não redimensionar quando `self.training` é falso.
>
> Corrigir 1 e 3 muda o protocolo: exige refazer as buscas de LR e as seeds do OCM (a do Swin ainda não começou).
> A alternativa é manter e declarar como limitação, corrigindo o manifest e o ADR. Qualquer que seja a escolha, a
> Fase 4 herda o mesmo protocolo (2.16).
>
> **Decidido em 31/10/2026: corrigir e recomeçar do zero** (ADR-0023, "Revision 2"). As quatro augmentations do
> paper do OCM passam a ser aplicadas nos dois modelos, e a validação roda a 10 m; o treino continua
> multirresolução. Os `run_id` ganharam o sufixo `-v2`, então nada da revisão 1 é relido como resultado; as
> buscas de LR e as seeds recomeçam para as três redes. A pendência 2 (overfitting) deve ser reavaliada nas
> runs novas.
>
> **Também a registrar na dissertação:**
> - O ensemble do OCM tem 2 redes e o Swin, 1. Parte da diferença pode vir do ensemble e não da arquitetura (no
>   paper, o ensemble supera cada backbone sozinha). Sem custo de GPU: comparar também cada backbone isolada com o
>   Swin, um "ensemble" de 2 seeds do Swin com o OCM, e reportar parâmetros e FLOPs de cada modelo.
> - O micro-batch difere (OCM 4, Swin 8); o UPerNet usa BatchNorm no decoder, então as estatísticas de BN são
>   estimadas com lotes de tamanhos diferentes.

### 2.13 UMAP — rebaixado para visualização apenas

- **Com a métrica de separabilidade passando a ser o classificador linear sobre embeddings brutos (2.4), o UMAP sai do caminho do ranking.** Isso elimina de vez a armadilha que dominava esta seção na versão anterior: quando a métrica era calculada *depois* do UMAP, um `min_dist` baixo podia inflar artificialmente a separabilidade das combinações ("self-affirming clusters" — UMAP empacota pontos em clusters visualmente separados mesmo quando a separação no espaço original é fraca) e, pior, de forma desigual entre combinações, corrompendo o ranking. Sem UMAP no cálculo, esse risco não existe.
- **O UMAP permanece útil só para visualização 2D** (figuras de projeção dos vetores de características/embeddings na dissertação, para ilustrar qualitativamente clusters de classe). Como não alimenta mais nenhum número do ranking, a escolha de `min_dist`/`n_neighbors` volta a ser cosmética — nenhuma decisão quantitativa depende dela.
- **Se alguma redução de dimensionalidade for necessária para o kNN** (curse of dimensionality em ~1024-D), usar **PCA, não UMAP**: PCA é linear e não fabrica clusters, então não reintroduz o viés acima. O classificador linear primário (2.4) não precisa de redução nenhuma.

### 2.14 Custo computacional — estimativa honesta e gargalos reais

- **A Fase 3 é dominada por inferência, não por treino — e ainda assim é o maior consumo de GPU do projeto.** Conta de ordem de grandeza: ~8.490 patches × (1 a 4 recortes) × 286 combinações de forward pass no DOFA-Large. Mesmo no cenário de 1 recorte/patch, são ~8.490 × 286 ≈ 2,4 milhões de forward passes do DOFA-Large (~330M parâmetros). Não é treino (sem backward, sem gradiente), mas é volume.
- **A otimização que corta isso pela metade já está no desenho (2.5):** a pureza é calculada **uma vez por patch** (depende só da máscara, não das bandas) e reaproveitada nas 286 combinações. O que se repete 286× é só o forward pass do DOFA e a extração de tokens — não o cálculo de pureza, não o I/O da máscara.
- **Gargalo provável: I/O e reamostragem, não a GPU.** Reabrir e reamostrar o mesmo patch 286× seria desperdício. **Decisão de engenharia: pré-computar e cachear os patches reamostrados a 10m em disco (formato eficiente, ex.: memmap/zarr/npy), e dentro do loop só selecionar as 3 bandas da combinação.** Isso transforma 286 reamostragens em 286 fatiamentos de array — barato.
- **VRAM como limite de batch.** DOFA-Large em 224×224 cabe folgado em GPUs de 16–24GB para inferência; o batch de inferência pode ser generoso (dezenas de patches) porque não há estado de gradiente. Já o **treino** da Fase 2 (especialmente o Swin+UPerNet) é mais pesado — é lá que o batch fica limitado e onde acumular gradiente pode ser necessário se a VRAM for modesta.
- **Recomendação prática:** estimar o tempo real rodando **uma combinação completa** (as 8.490 patches por uma única tripla de bandas) e multiplicar por 286. Esse benchmark empírico de uma combinação é o número honesto a levar para a discussão de viabilidade com o orientador — qualquer estimativa a priori de "X horas" sem esse benchmark é chute.
- **LOBO é barato (2.6):** 13 forward passes extras por patch (uma remoção de banda por vez), também inferência. Ordem de grandeza menor que a varredura das 286; não é gargalo.
- **Ordem de grandeza do tempo (para a arguição):** cada amostra é um vetor de 1024-D; um recorte de 224 rende 196 tokens, dos quais (após o filtro de pureza) sobram tipicamente algo como ~100–130 amostras distribuídas pelas classes presentes. A varredura completa é ~8.490 × 286 ≈ **2,4M forward passes**, mas é inferência (sem backward), sobre imagens minúsculas de 224, batchável e paralela. Em GPU mediana (centenas de img/s), isso é da ordem de **~1,5 a 7 horas para a varredura inteira, rodada uma vez** (×4 se usar grade de 4 recortes; ainda < 1 dia). O classificador linear em si (286 regressões logísticas) custa segundos. **Não levar estimativa a priori: cronometrar uma combinação completa e multiplicar por 286** é o número honesto.

> **Revisão 29/10/2026 — custo medido na Fase 2 (Colab, Tesla T4).**
> - ConvNeXtV2-nano: cerca de 28–30 min por época (estimado pelo intervalo entre os salvamentos de progresso),
>   ou seja, ~14 h por run completa de 30 épocas e ~5 h por candidato da busca de LR (10 épocas).
> - Orçamento da Fase 2 como desenhado: 18 runs de busca (6 por rede × 3 redes) + 15 runs completas
>   (5 seeds × 3 redes), mais a variante `ocm-rgn-cs12-native` do ADR-0023 D3.
> - O treino roda em várias contas do Colab, compartilhando uma pasta do Drive (`cloudband_treino`), com
>   travas por run e retomada a cada época (`train/store.py`, `train/progress.py`).
> - **Armazenamento:** cada estado de progresso tem ~520 MB, e o Drive montado guarda a versão antiga como outro
>   arquivo a cada salvamento. A pasta `progress/` acumula dezenas dessas cópias. A célula de limpeza do notebook
>   (`DRIVE_TIDY = "trash"`) precisa ser rodada em cada conta, porque cada uma só apaga o que é dela.

### 2.15 Reprodutibilidade e versionamento

- **Versionar três coisas separadamente:** (1) código (git), (2) os dados pré-processados/reamostrados (hash do dataset + script de geração, já que reamostragem é uma decisão que afeta resultados — ver 2.11), (3) os pesos pré-treinados exatos do DOFA e do OCM (com a versão/checkpoint, dado que pesos v4 ≠ pesos do paper — ver 2.1).
- **Congelar versões de biblioteca que afetam numéricos:** `scikit-learn` (de onde saem o classificador linear e o kNN — muda comportamento de solver/regularização entre versões, e é o que agora produz o ranking), `torchgeo` (de onde sai o wrapper do DOFA, com a inconsistência de patch size já documentada em 2.3), `scipy` (variante de Wilcoxon — 2.10). `umap-learn` também, mas agora só afeta figuras de visualização (2.13), não o ranking. Um `requirements.txt`/`environment.yml` com versões fixas evita "funcionava mês passado".
- **Registrar a seed de cada execução junto com o BOA resultante**, não só no código — num CSV de resultados. É isso que torna o teste de Wilcoxon auditável depois.

> **Revisão 29/10/2026.**
> - **Feito:** cada run completa grava um manifest com commit do git, configuração, seed, histórico da perda de
>   validação, resoluções sorteadas e versões dos pacotes; o BOA por patch é salvo em CSV por seed
>   (`results/*_per_scene_boa_seed{N}.csv` na pasta de treino).
> - **EM ABERTO — versões não fixadas.** O repositório não tem `requirements.txt` nem `pyproject.toml`, e o
>   notebook instala `fastai timm transformers` sem versão. Os manifests já mostram deriva dentro da mesma
>   comparação: `transformers` 5.18.0 nas runs do regnety e 5.20.2 na do convnext. Fixar as versões antes das
>   próximas runs, principalmente antes do Swin, que depende do `transformers`.

### 2.16 Ordem de dependência entre as fases — o que pode (e não pode) ser paralelizado

- **A Fase 3 (embeddings/ranking) não depende da Fase 2 (treino das arquiteturas).** O ranking de separabilidade via DOFA usa só os dados rotulados e os pesos pré-treinados — não precisa de nenhum modelo treinado por você. **Consequência de cronograma:** Fase 2 e a extração da Fase 3 podem rodar em paralelo se houver GPU, e a Fase 3 pode até começar antes se a Fase 2 atrasar. Isso é uma folga real no cronograma de 24 meses, útil de mencionar na arguição se questionarem o prazo.
- **O que é genuinamente sequencial:** Fase 4 (retreino confirmatório com a combinação vencedora) depende do ranking da Fase 3 estar fechado **e** do pipeline de treino da Fase 2 estar validado — ela reusa exatamente o mesmo protocolo de treino, só trocando as bandas de entrada. Não dá para fechar a Fase 4 antes dessas duas.
- **Risco de cronograma concentrado na Fase 3:** é a fase com mais incógnitas empíricas (contagem real de patches puros por classe, custo real do DOFA, estabilidade do ranking entre o classificador linear e o kNN). É a candidata natural a estourar prazo. Mitigação: o benchmark de "uma combinação completa" (2.14) e a contagem de pureza (checklist seção 4) devem ser feitos **no início** da Fase 3, não no meio — são eles que revelam cedo se o plano precisa de ajuste (ex.: recorrer ao p2000 como fonte adicional).

> **Revisão 29/10/2026.** A Fase 3 ainda não começou: os pacotes `features/`, `tokens/`, `ranking/` e `lobo/`
> existem mas estão vazios. O **ramo da reflectância** (classificador linear sobre a média das 3 bandas por bloco,
> 2.4) não usa GPU nenhuma e pode rodar agora, em paralelo com o treino da Fase 2. O primeiro passo é um cache
> com as 13 bandas em L1C, seguido da contagem de blocos puros por classe (checklist da seção 4).

### 2.17 Condicionamento por comprimento de onda — a tabela de referência

- **O que "montar os comprimentos de onda" significa.** O DOFA não recebe só os pixels das 3 bandas; recebe também uma lista com o **comprimento de onda central de cada banda, na mesma ordem em que as bandas foram empilhadas**. É essa lista que a hiper-rede usa para gerar a camada de patch embedding sob medida para aquele trio. Por combinação, é uma linha de código: além de recortar os pixels das 3 bandas, montar `[λ1, λ2, λ3]` em µm.
- **O dataset NÃO fornece (nem precisa) o comprimento de onda.** Ele é propriedade fixa do sensor MSI do Sentinel-2 — B02 é sempre ~497nm, B11 sempre ~1614nm, em qualquer imagem de qualquer dataset. O que o CloudSEN12+ fornece é a peça que varia: os pixels, numa **ordem de banda conhecida** (B01…B12). O comprimento de onda é uma tabela de referência constante que você monta uma vez no código e consulta pela identidade da banda.
- **Por que isso viabiliza a varredura das 286:** cada combinação é um trio diferente → uma lista de µm diferente → o DOFA gera uma camada de entrada diferente, apropriada àquelas 3 bandas. É exatamente o mecanismo que permite representar as 286 sem retreino. E resolve a "ordem dos canais": desde que os µm acompanhem a ordem dos pixels, não importa se você empilha `[B04,B03,B8A]` ou `[B8A,B03,B04]`.
- **Tabela de referência (valores oficiais do cartão do CloudSEN12+ no HuggingFace; índices confirmados):**

| Índice mlstac (base 0) | Índice tacoreader (base 1) | Banda | Papel | Central (nm) | Central (µm) | Scale factor |
|---|---|---|---|---|---|---|
| 0 | 1 | B01 | Coastal aerosol | 443.5 | 0.4435 | 0.0001 |
| 1 | 2 | B02 | Azul | 496.5 | 0.4965 | 0.0001 |
| 2 | 3 | B03 | Verde | 560.0 | 0.5600 | 0.0001 |
| 3 | 4 | B04 | Vermelho | 664.5 | 0.6645 | 0.0001 |
| 4 | 5 | B05 | Red-edge 1 | 704.5 | 0.7045 | 0.0001 |
| 5 | 6 | B06 | Red-edge 2 | 740.5 | 0.7405 | 0.0001 |
| 6 | 7 | B07 | Red-edge 3 | 783.0 | 0.7830 | 0.0001 |
| 7 | 8 | B08 | NIR largo | 840.0 | 0.8400 | 0.0001 |
| 8 | 9 | B8A | NIR estreito (red-edge 4) | 864.5 | 0.8645 | 0.0001 |
| 9 | 10 | B09 | Vapor d'água | 945.0 | 0.9450 | 0.0001 |
| 10 | 11 | B10 | Cirrus | 1375.5 | 1.3755 | **N/A** |
| 11 | 12 | B11 | SWIR 1 | 1613.5 | 1.6135 | 0.0001 |
| 12 | 13 | B12 | SWIR 2 | 2199.5 | 2.1995 | 0.0001 |

- **A tabela confirma a armadilha B8A vs. B08:** B08 (NIR largo) está no índice 7 (mlstac) / 8 (tacoreader); **B8A (o que o OCM usa) está no 8 / 9**. No tacoreader o B08 fica no índice 8 — o "8" que parece ser "B8" — mas a banda certa é a do índice 9. Sempre declarar a convenção de índice no código e nunca misturar.
- **µm, não nm.** As tabelas listam em nm; o DOFA espera µm. Dividir por 1000 (B11 = 1613.5nm → 1.6135µm). Passar em nm sem converter alimenta a hiper-rede com valores ~1000× fora da distribuição de pré-treino — sem erro, só embedding ruim silencioso.
- **Scale factor 0.0001 = a normalização do DOFA, ancorada na fonte.** Multiplicar o inteiro armazenado por 0.0001 é exatamente reflectância ÷ 10000 → [0,1], que é a escala que o checkpoint do DOFA espera (2.11). Confirma que aqui **não** se usa Z-score dinâmico (isso é da Fase 2).
- **Cuidado com o B10 (Cirrus): scale factor N/A.** O B10 não segue a escala 0.0001 dos demais. Várias das 286 combinações incluem o B10 — tratar a normalização dele à parte no pipeline, ou o embedding daquelas combinações fica distorcido. Item de verificação empírica.

### 2.18 L1C vs. L2A — decisão por fase (Fase 3 fechada: L1C)

- **Não é a mesma resposta para as duas fases.** L1C é reflectância de topo de atmosfera (TOA, inclui o efeito atmosférico); L2A é reflectância de superfície (BOA, já com correção atmosférica via Sen2Cor). Para detecção de *nuvem*, o L1C é discutivelmente mais informativo — a nuvem é fenômeno atmosférico, e a correção do L2A tenta justamente remover sinal atmosférico, operando fora do seu domínio de validade sobre nuvem.
- **Fase 2 (treino CNN vs. transformer): L1C + L2A, como o OCM.** O paper treina com os dois níveis das mesmas 8.490 patches (16.980 no total — ver 2.1), e a consistência L1C↔L2A é uma força demonstrada do OCM. Reproduzir a metodologia exige o mesmo regime. **Fidelidade reportada em L1C:** o experimento binário cloud/no-cloud do CMIX que se compara ao BOA publicado de Wright et al. (2025) é em L1C (2.9).

> **Revisão 29/10/2026 (ADR-0023 D5).** Treino e validação usam L1C + L2A (16.980 e 1.070 patches). O **teste
> principal é só L1C** (975 patches): o L2A são as mesmas cenas após correção atmosférica, então somar os dois
> dobraria a contagem sem acrescentar cenas independentes e inflaria o teste pareado. As mesmas cenas em L2A
> formam um resultado secundário, reportado à parte. A fidelidade não usa o CloudSEN12 (ver revisão da 2.9).
>
> **Medido em 31/10/2026** (`datasets/split_audit.py`, `eval/level_similarity.py`, célula após o cache):
> - Splits: treino 1.698 ROIs, validação 107, teste 195; nenhum ROI em dois splits; todo patch existe nos
>   dois níveis (8.490 / 535 / 975 em cada). O uso de L1C + L2A não vaza informação entre splits.
> - Semelhança entre o L1C e o L2A do mesmo patch, 200 patches de treino (mediana [quartis]):
>
>   | Banda | Diferença bruta relativa | Correlação | Diferença após o Z-score (`z_rmse`) |
>   |---|---|---|---|
>   | B04 | 0,164 [0,105–0,224] | 0,996 [0,987–0,999] | 0,088 [0,042–0,162] |
>   | B03 | 0,230 [0,160–0,297] | 0,990 [0,968–0,998] | 0,141 [0,068–0,251] |
>   | B8A | 0,051 [0,031–0,077] | 0,998 [0,987–0,999] | 0,068 [0,039–0,160] |
>
>   `z_rmse` vai de 0 (mesma imagem após a normalização) a ~1,41 (imagens sem relação). Antes da normalização as
>   versões diferem de 5% a 23% em média; depois dela, sobra cerca de 0,07–0,14 desvio-padrão por pixel. Na
>   prática, a versão L2A de um patch é quase uma cópia da L1C com uma perturbação pequena: cada época mostra
>   8.490 cenas duas vezes, não 16.980 imagens diferentes. A ordem das bandas (verde > vermelho > NIR) é a
>   esperada fisicamente, porque o espalhamento atmosférico e a sua correção são maiores em comprimentos de onda
>   menores. Consequência: descrever o treino como 8.490 cenas em dois níveis, e mais um motivo para implementar
>   as augmentations (pendência 1 da revisão da 2.12).

- **Fase 3 (embeddings/ranking das 286): L1C — decisão fechada.** Três razões convergem:
  1. **O DOFA viu Sentinel-2 em L1C no pré-treino.** A fonte de S2 do DOFA é o **SatlasPretrain** (ver disponibilidade de dados no artigo do DOFA — não SSL4EO-S12, como uma versão anterior desta nota supunha), e o SatlasPretrain usa explicitamente cenas Sentinel-2 **L1C** (os próprios IDs dos produtos são `S2A_MSIL1C_...`/`S2B_MSIL1C_...`). Rodar a Fase 3 em L1C mantém a entrada in-distribution para o DOFA — dissolve a preocupação de OOD que estava aberta aqui.
  2. **O B10 (Cirrus) só existe de fato em L1C.** O B10 é entregue no L1C (TOA), mas NÃO é gerado como banda de reflectância de superfície no L2A. Como várias das 286 combinações incluem o B10, usar L2A tornaria essas combinações degeneradas — e o cirrus é diretamente relevante para detecção de nuvem (perdê-lo é perder sinal útil). Ver também o cuidado com o scale factor N/A do B10 em 2.17.
  3. **Nível único evita confundidor** — misturar L1C e L2A adicionaria "nível de processamento" como variável, e o desenho já isola representação como única variável entre reflectância e embedding (2.4/2.7).
- **Nuance honesta (para a banca):** o subconjunto de S2 do SatlasPretrain tem ~9 bandas (RGB, NIR, red-edge, SWIR), não as 13 — então B01, B09 e B10 o DOFA não viu *pela via do Sentinel-2*. Mas o DOFA condiciona por comprimento de onda, e seu pré-treino em EnMAP (hiperespectral, ~0,42–2,45 µm) cobre essa faixa espectral inteira, cirrus (1,375 µm) incluído. A hipernetwork gera pesos para essas bandas por interpolação em espaço de comprimento de onda — que é literalmente o mecanismo de design do DOFA. Não é problema; é bom saber que ali ele interpola, não recita.

### 2.19 DOFA não é SOTA absoluto — status atual e viés de interpolação por banda (declarar como limitação, não esconder)

- **DOFA não é hoje (2026) o estado da arte inequívoco para Sentinel-2/Landsat 8.** O GeoCrossBench (2025) reporta explicitamente: *"mesmo os melhores foundation models de sensoriamento remoto (DOFA, TerraFM) não superam modelos de propósito geral como o DINOv3 no cenário in-distribution."* O DINOv3 (Meta) — modelo de visão geral, não específico de EO — usando só RGB e backbone congelado, sem ajuste fino, supera DOFA e Prithvi-v2 em 12 de 15 tarefas do GEO-Bench envolvendo Sentinel-2/Landsat.
- **Por que "mais dados, mais qualidade → melhor extração" não se sustenta aqui:** (1) generalista vs. especialista — o DOFA precisa servir 5 modalidades heterogêneas (SAR, óptico, hiperespectral) ao mesmo tempo, o que dilui a especialização por sensor; (2) escala de pré-treino do DINOv3 (imagens web + satelitais, ordens de grandeza maior) supera diversidade de sensores como fator de qualidade de feature genérica.
- **O campo tem uma crise reconhecida de confiabilidade de benchmark.** Artigo "No One Knows the State of the Art in Geospatial Foundation Models" (2026), citando a talk "Bad Tables: Why you shouldn't trust results tables in remote-sensing foundation model papers" (ICLR 2026 workshop) — reforça, com peso de literatura (não só cautela própria), por que o ranking do DOFA na Fase 3/4 deve ser tratado como triagem, nunca como veredito (2.7).
- **Isso NÃO invalida a escolha do DOFA no projeto.** O motivo de usá-lo nunca foi "mais preciso" — é a propriedade arquitetural específica (hipernetwork condicionada por λ, aceita qualquer subconjunto de bandas sem retreino), rara entre os modelos disponíveis (Panopticon é outro exemplo, com mecanismo diferente — cross-attention entre canais, em vez de hipernetwork).
- **Viés de interpolação por banda — não é limite rígido, mas é real e já documentado por terceiros.** A hipernetwork gera pesos como função contínua de λ — não recusa nenhuma das 13 bandas — mas a qualidade dessa interpolação é desigual. GeoCrossBench: desempenho cai 5–25% quando o modelo recebe bandas de teste diferentes das vistas no treino. "Any-Optical-Model" (dez/2025), citando o DOFA nominalmente: *"quando certas bandas estão indisponíveis, modelos como o DOFA têm dificuldade de extrair características efetivas das bandas restantes, resultando em desempenho degradado."*
- **Bandas do S2 mais em risco no seu pipeline: B01, B09 e B10** — fora do subconjunto de ~9 bandas do SatlasPretrain (2.18). O pré-treino em EnMAP dá suporte de interpolação para essa faixa, mas o **B10 é caso à parte**: fica numa banda de forte absorção atmosférica de vapor d'água, região onde sensores hiperespectrais costumam ter sinal ruidoso ou descartado no pré-processamento — possível suporte de interpolação mais fraco ali (inferência física razoável, não confirmada por citação direta — marcar como tal se usada na dissertação).
- **Implicação para a Fase 3/4:** combinações das 286 que incluem B01/B09/B10 (principalmente B10) carregam incerteza extra na separabilidade medida via DOFA — não porque falte informação física, mas porque a "lente" do DOFA pode representá-las com menos nitidez que bandas centrais ao seu pré-treino. Reforça, não enfraquece, o argumento de que o ranking é triagem e a Fase 4 (retreino real) é o teste empírico que resolve a dúvida (2.7).

## 3. Pseudocódigo de referência — Fase 3 (extração de embeddings)



```python
# Passo 0+3: feito UMA VEZ por imagem, reaproveitado nas 286 combinações de banda
mask_window = load_mask_window(cena, crop=(224, 224))  # mesma janela, sem reamostrar
purity_grid = []  # 14x14 (224/16), guarda (classe, é_puro) por posição
for i in range(14):
    for j in range(14):
        bloco = mask_window[i*16:(i+1)*16, j*16:(j+1)*16]
        classe, prop = classe_majoritaria(bloco)
        purity_grid.append((i, j, classe, prop >= 0.70))

# Passos 1+2+4: repetido para cada uma das 286 combinações
img_window = load_window(cena, bandas=combinacao, crop=(224, 224))  # 224x224x3, reflectância/10000
wavelengths_um = [banda_para_micrometros(b) for b in combinacao]   # ex.: B11 -> 1.61

# ATENÇÃO: forward_features() padrão do DOFA (torchgeo) retorna vetor agregado.
# Usar variante customizada que intercepta ANTES do pooling e ANTES do último bloco:
tokens = dofa_penultimate_layer_tokens(img_window, wavelengths_um)  # (14, 14, dim)

for (i, j, classe, puro) in purity_grid:
    if puro:
        amostras_embedding[classe].append(tokens[i, j])
        amostras_espectrais[classe].append(media_reflectancia(img_window, i, j))
        # Definir tamanho da amostra por classe empiricamente (contar puros disponíveis), não por um valor fixo

# Passo 5 (downstream, por combinação): treinar o classificador linear (2.4) sobre as amostras coletadas,
# nos DOIS espaços com o mesmo protocolo (mesmos folds, F1-macro/balanced accuracy):
#   score_embedding[combinacao] = cross_val_probe(amostras_embedding,  classes)  # linear + kNN
#   score_espectral[combinacao] = cross_val_probe(amostras_espectrais, classes)  # linear + kNN
# O ranking das 286 é a ordenação por score. Sem UMAP no caminho (só PCA opcional p/ kNN).
```

---

## 4. Checklist de validação empírica para o início da Fase 3

- [ ] Confirmar shape de saída da extração de tokens (deve ser `(14, 14, dim)`, não um vetor único) antes de rodar em escala.
- [ ] Confirmar que a extração usa a **penúltima** camada do DOFA, não a última.
- [x] Confirmar banda B8A (não B08) em qualquer lugar do pipeline que tente reproduzir a configuração do OCM. **Feito para a Fase 2** (índice 8, base 0, em `pipelines/phase0.py`); repetir no pipeline das 13 bandas.
- [ ] **Confirmar a ordem física das bandas no arquivo (B01…B12) e montar a tabela `LAMBDA_UM` em µm** (2.17) — um `print` do stack de um patch valida os índices antes de comprometer as 286 combinações.
- [ ] **Confirmar o scale factor 0.0001 (= reflectância/10000) e tratar o B10/Cirrus à parte** (scale factor N/A — 2.17).
- [x] ~~Confirmar em qual nível (L1C vs. L2A) o DOFA viu o Sentinel-2 no pré-treino~~ **RESOLVIDO: L1C (via SatlasPretrain). Fase 3 fechada em L1C (2.18).**
- [ ] Contar patches puros reais por classe (rodar o filtro de pureza nos dados antes de comprometer o teto de 50k em qualquer relatório).
- [ ] Testar se `img_size=512` no DOFA é viável com interpolação de `pos_embed`, ou confirmar definitivamente o uso de 224×224.
- [ ] Verificar se vale usar o tier p2000 High como fonte adicional já no desenho inicial, não só como plano B reativo.
- [ ] **Abrir um patch e verificar o shape real de cada banda** — confirmar se o dataset já vem reamostrado a 10m ou se a reamostragem (vizinho mais próximo) é um passo de pipeline a versionar (2.11).
- [ ] **Benchmark de uma combinação completa**: rodar as 8.490 patches para uma única tripla de bandas e cronometrar — multiplicar por 286 dá a estimativa honesta de custo da Fase 3 (2.14).
- [x] ~~**Confirmar a versão dos pesos/dataset de referência do BOA publicado** antes de usá-lo como alvo de fidelidade (pesos v4 ≠ pesos do paper — 2.1, 2.9).~~ **RESOLVIDO:** paper = pesos V1, que não carregam mais; o projeto usa o pacote 1.7.0 com os pesos atuais e valida contra o notebook de referência desse pacote (DIVERGENCES D9, D13, D14).
- [ ] **Concordância classificador linear vs. kNN**: rodar o ranking com o classificador linear e com o kNN e verificar se o Top-N de combinações é estável entre os dois (2.4).
- [ ] **Validar o pipeline de cache** dos patches reamostrados (memmap/zarr) antes do loop das 286 — garantir que o fatiamento de bandas retorna a combinação correta (2.14).
- [ ] Congelar versões de `scikit-learn` (ranking), `torchgeo`, `scipy` e `umap-learn` (só visualização) num arquivo de ambiente (2.15).
- [ ] **Declarar explicitamente na dissertação a limitação de viés de interpolação por banda do DOFA** (B01/B09/B10, principalmente B10) e o status de "não-SOTA absoluto" — não esconder, usar como reforço do argumento de triagem (2.19).

---

## 5. Referências completas (incluindo as que não couberam na proposta)

- AYBAR, C. et al. CloudSEN12+: The largest dataset of expert-labeled pixels for cloud and cloud shadow detection in Sentinel-2. Data in Brief, 56, 110852, 2024.
- CHOWDHURY, S. R.; RADHAKRISHNAN, A.; HSU, H. J.; SUBRAMONI, H.; MOORTGAT, J. From Bands to Depth: Understanding Bathymetry Decisions on Sentinel-2. arXiv:2601.12636, 2026.
- PAPERIN, M.; WEVERS, J.; STELZER, K.; BROCKMANN, C. PixBox Sentinel-2 pixel collection for CMIX. Zenodo, 2021.
- PANG, S. et al. Enhancing cloud detection across multiple satellite sensors using a combined Swin Transformer and UPerNet deep learning model (STUPmask). Remote Sensing of Environment, 334, 115206, 2026. DOI: 10.1016/j.rse.2025.115206.
- WRIGHT, N.; DUNCAN, J. M. A.; CALLOW, J. N.; THOMPSON, S. E.; GEORGE, R. J. Training sensor-agnostic deep learning models for remote sensing: achieving state-of-the-art cloud and cloud shadow identification with OmniCloudMask. Remote Sensing of Environment, 322, 114694, 2025.
- XIONG, Z. et al. Neural Plasticity-Inspired Foundation Model for Observing the Earth Crossing Modalities (DOFA). arXiv:2403.15356, 2024.
- Referência de apoio sobre arquitetura do OCM (ensemble RegNetY_004 + ConvNeXtV2-nano, bandas B8A, augmentations sintéticos): documentação oficial do pacote `omnicloudmask` (PyPI/GitHub) e Seção 2.7 ("Channel selection") do artigo Wright et al., 2025.
- Referência de apoio sobre o dataset combinado dos pesos v4 (CloudSEN12 + KappaSet + OCM hard negative + OCM scribble, ~103.548 pares imagem-rótulo; distinto do CloudSEN12 usado no paper de 2025): `NickWright/OmniCloudMask-Combined-Training-Dataset` (HuggingFace).
- Referência de apoio sobre parâmetros do DOFA-Large (`embed_dim=1024, depth=24, num_heads=16, patch_size=16, img_size=224`; ~330M parâmetros; pré-treino multissensor incluindo Sentinel-2): Xiong et al., 2024 (arXiv:2403.15356), documentação do `torchgeo` (classe `torchgeo.models.DOFA`) e cartão do modelo. Checkpoint: `dofa_large_patch16_224`.
- Referência de apoio sobre comprimentos de onda centrais, ordem das bandas e scale factor (0.0001; B10 = N/A): cartão do dataset CloudSEN12+ no HuggingFace (`isp-uv-es/CloudSEN12Plus`) e especificação das bandas do Sentinel-2 MSI (ESA/Sentinel Hub). Carregador atual recomendado: `tacoreader` (`tacofoundation:cloudsen12-l1c` / `-l2a`).
- Referência de apoio sobre DOFA não ser SOTA absoluto e sobre viés de interpolação por banda (2.19): "GeoCrossBench: Cross-Band Generalization for Remote Sensing", arXiv:2511.02831, 2025 (achado: DOFA/TerraFM não superam DINOv3 in-distribution; queda de 5–25% de desempenho com bandas de teste diferentes das de treino). "Neural Plasticity-Inspired... " comparação com DINOv3: arXiv:2508.10104 (DINOv3 paper, Meta, seção 8.3). "No One Knows the State of the Art in Geospatial Foundation Models", arXiv:2605.12678, 2026 (crise de confiabilidade de benchmark no campo). "Any-Optical-Model: A Universal Foundation Model for Optical Remote Sensing", arXiv:2512.17224, 2025 (crítica nomeada ao DOFA sobre degradação com bandas ausentes/incomuns).

---

## 6. Estado da execução e pendências (atualizado em 29/10/2026)

### Fase 0 — baselines com os pesos publicados do OCM (concluída)

Pacote `omnicloudmask==1.7.0`, pesos mais recentes, notebooks em `notebooks/00_baselines/`.

| Coleção | Pixels | clear | cloud | shadow |
| --- | --- | --- | --- | --- |
| PixBox Sentinel-2, 28 cenas | 16.801 | 92,35 | 91,60 | 82,07 |
| PixBox Landsat 8, 11 cenas | 18.830 | 96,47 | 96,35 | 83,64 |
| CloudSEN12+ teste, 975 patches | 252.603.975 | 94,32 | 93,91 | 88,02 |

O PixBox Sentinel-2 bate com o notebook de referência do pacote dentro de 0,07 / 0,08 / 0,70 pp
(`docs/protocols/ocm_protocol.md`).

### Fase 2 — OCM × Swin+UPerNet (em andamento)

| Rede | Busca de LR | LR escolhido | Seeds completas |
| --- | --- | --- | --- |
| OCM regnety_004 | completa | 3e-3 (1e-2 divergiu) | 0, 1 |
| OCM convnextv2_nano | completa | 3e-4 (1e-3 praticamente empatado) | 0; a 1 em andamento |
| Swin-T + UPerNet | **não iniciada** | — | — |
| `ocm-rgn-cs12-native` (ADR D3) | não se aplica (LR do paper) | — | não iniciada |

As runs do convnext treinadas a 3e-3 antes da busca própria dele são descartadas (ADR-0023 D2).

### Fase 2b — OCM × Swin+UPerNet com as 13 bandas do L1C (20/11/2026)

Mesma comparação, mesmo protocolo (ADR-0023 rev. 2), com todas as 13 bandas do L1C (B01 a B12, com B8A e B10) e
treino só em L1C, porque o L2A não tem B10. Primeira camada das duas redes adaptada pela regra do timm, nova busca
de LR, 5 seeds. Notebook: `notebooks/05_l1c13_training/train_l1c13_molab.py`. O cache local das 13 bandas ocupa
cerca de 7 MB por patch (cerca de 63 GB para treino e validação); se o disco não comportar, o notebook grava os
arquivos comprimidos, que são mais lentos de ler. Detalhes em DIVERGENCES D18 e LIMITATIONS L2.

Avaliação: `notebooks/05_l1c13_training/evaluate_l1c13_molab.py` (molab) ou `evaluate_l1c13_colab.ipynb` (Colab, quando houver GPU), com a lógica em
`src/cloudband/pipelines/l1c13_eval.py`. Pontua os modelos de 13 bandas no teste L1C (contagens
`phase2-v2-crop2-counts-test-l1c13-seed{n}.csv`) e lê as contagens dos modelos R-G-NIR e das versões da biblioteca OmniCloudMask
que a avaliação da fase 2 já salvou. A comparação do experimento é OCM × Swin, os dois com 13 bandas; a comparação
13 bandas × R-G-NIR de cada arquitetura é só informativa (LIMITATIONS L2).

### U-Net + RegNetZ-D8 (Focal Tversky), reprodução do repositório anterior (28/11/2026)

> **13/12/2026:** removida do código e da avaliação. A Focal Tversky passou a ser testada nas redes da comparação,
> com o protocolo único (experimento `l1c13-ft`, DIVERGENCES D21). O DINOv3 entrou no experimento `rgb` (D22).

Rede proposta no repositório Cloud-Segmentation, treinada de novo com a receita de lá, 5 seeds (42 a 46), 13 bandas,
L1C: Focal Tversky, Adam 1e-4, ReduceLROnPlateau, até 50 épocas com early stopping, batch 4, imagem ÷ 10.000, canvas
512, sem aumento de dados. Código em `src/cloudband/train/regnetz_recipe.py`, notebook do molab em
`notebooks/06_regnetz/train_regnetz_ft_molab.py`. Retomada por época como nos outros treinos. Não é comparação
controlada com OCM e Swin (DIVERGENCES D19).

### Resultados

Os números de teste das fases 2 e 2b e da RegNetZ, com a fonte de cada um, estão em `docs/results/fase2.md`.

### Fases 3 e 4 (não iniciadas)

Pacotes vazios no repositório: `features/`, `tokens/`, `ranking/`, `lobo/`, `sensors/`.

### Pendências, por prioridade

1. ~~**Decidir o protocolo antes de treinar o Swin**~~ **Feito (31/10/2026):** revisão 2 do protocolo, com
   augmentations e validação a 10 m; todas as runs recomeçam com os ids `-v2` (revisão da 2.12).
2. **Fixar as versões dos pacotes** (revisão da 2.15).
3. **Avaliação agregada por ROI, tamanho de efeito e correção de Holm** (revisão da 2.10). Não exige retreino.
4. **Linhas extras sem custo de GPU:** cada backbone do OCM isolada × Swin, ensemble de 2 seeds do Swin × OCM,
   parâmetros e FLOPs (revisão da 2.12).
5. **Alinhar os documentos:** épocas e LR do OCM em `ocm_protocol.md` × `train/protocol.py` (revisão da 2.1);
   proxy "10+10, um quinto" no ADR-0023 D2 × 5+5, um terço, no código; `README.md`, `docs/LIMITATIONS.md`,
   `docs/OPEN_ISSUES.md` e `docs/AUDIT.md` estão vazios, embora o ADR e os protocolos mandem registrar coisas neles.
6. **Começar o ramo da reflectância da Fase 3** (revisão da 2.16): cache das 13 bandas em L1C e contagem de
   blocos puros por classe.
7. **Limpar as cópias antigas de progresso no Drive** em cada conta (revisão da 2.14).
