# O que já foi publicado perto do artigo 1

Busca de 25/12/2026 em OpenAlex, SciSpace, Lacuna e web; leituras completas de 28/12/2026. Pergunta: alguém já mostrou que as diferenças de sombra entre modelos de
nuvem são diferenças de ponto de operação, e que o BOA premia isso? **Não encontrei.** Isso não prova ineditismo. As peças
separadas já existem, e o artigo precisa citá-las.

## O que já é conhecido

| Trabalho | O que já mostrou | O que não fez |
|---|---|---|
| [Choi et al., ML4H 2026](https://openreview.net/forum?id=0Rtj4OqLxf) ([lido na íntegra](fichas/choi-2026-perdas-com-limiar-ajustado.md)) | Em raio X de tórax, a maior vantagem de F1 de 10 perdas para desbalanceamento sobre a entropia cruzada cai de 9,11 para 1,21 ponto com o limiar ajustado na validação. 3 seeds, bootstrap por paciente, e uma comparação com revocação igualada | Classificação de imagem, uma rede; não trata de acurácia balanceada |
| [Nordström et al., CVPR 2025](https://doi.org/10.1109/CVPR52734.2025.01939) ([lido na íntegra](fichas/nordstrom-2025-ruido-e-limiar.md); [preprint de 2023](fichas/nordstrom-2023-limiar-marginal.md)) | A entropia cruzada com o limiar certo recupera a solução da soft-Dice; as duas se afastam com o ruído no rótulo | Imagem médica; não compara redes nem trata da métrica do benchmark |
| [Bice et al., 2021](https://doi.org/10.1002/acm2.13331) ([lido na íntegra](fichas/bice-2021-sensibilidade-ao-limiar.md)) | O limiar ótimo em Dice cresce com a frequência da estrutura no treino (r = 0,92 em 10 estruturas); com 0,5, o Dice cai 13,5% na mediana | Imagem médica, Dice; não relata precisão e revocação, nem tem classe de controle |
| [Menon et al., 2021](https://arxiv.org/abs/2007.07314) (lidas as seções 2 a 4) | O ótimo do erro balanceado é a saída do modelo menos o log da frequência da classe, isto é, um viés constante | Teoria e classificação de cauda longa |
| [Reinke et al., 2024](https://doi.org/10.1038/s41592-023-02150-0) (texto principal lido no preprint) | A acurácia balanceada pode ser alta com muitos falsos positivos quando a classe é rara (Figura 5a) | Exemplo ilustrativo; não mede o tamanho disso num benchmark |
| [Mohajerani e Saeedi, 2021](https://doi.org/10.1109/JSTARS.2021.3070786) ([lido na íntegra](fichas/mohajerani-2021-jaccard-filtrada.md)) | No JSTARS: uma perda especial sobe a revocação de sombra em 7,9 pontos e baixa a precisão em 4,0, em Landsat 8 | Um treino por perda, limiar fixo, sem BOA |
| [Cal e Tiscornia, 2026](https://doi.org/10.1080/01431161.2026.2747320) ([lido na íntegra](fichas/cal-2026-limiares-cloud-score.md), versão aberta) | Limiares ótimos de Cloud Probability e Cloud Score+ no CloudSEN12, pelo IoU mediano, para nuvem e para nuvem com sombra | Produtos prontos; não avalia sombra sozinha, não compara redes nem perdas, não discute o que o BOA premia |
| [Cal, 2026, CLOSDI](https://doi.org/10.1016/j.rsase.2026.101990) ([lido na íntegra](fichas/cal-2026-closdi.md)) | Índice espectral com limiar para sombra sozinha no CloudSEN12, escolhido pelo IoU mediano; ordena métodos de sombra pelo BOA mediano | Um índice contra a SCL, em campos e savanas e só com 5% ou mais de sombra; não discute raridade nem o que o BOA premia |
| [Fugihara et al., workshop da ICLR 2026](https://openreview.net/forum?id=0X7yZncUk6) (lido em trechos) | O limiar que maximiza a métrica de pixel não é o melhor para a tarefa seguinte, no CloudSEN12+ | s2cloudless e Cloud Score+, que não detectam sombra |
| [Garg et al., 2023](https://arxiv.org/abs/2302.08180) (lida a seção 5.2) | Em inundação, a Tversky focal dá IoU maior, mas satura as probabilidades | Não ajusta o limiar da entropia cruzada antes de comparar |
| [Farhadpour et al., 2024](https://doi.org/10.3390/rs16030533) | Guia de métricas e perdas para classes desbalanceadas em sensoriamento remoto | Não trata de limiar nem de várias seeds |
| [Simumba et al., 2025, GEO-Bench-2](fichas/simumba-2025-geo-bench-2.md) (lido na íntegra) | Protocolo com 5 seeds que inclui o CloudSEN12+ | Um Jaccard só; não informa a perda nem separa sombra |

## Por que o assunto importa na área

- O artigo do CloudSEN12 ([Aybar 2022](https://doi.org/10.1038/s41597-022-01878-2)) resume cada modelo pelo BOA mediano por imagem e
  justifica a métrica como um equilíbrio entre falsos positivos e falsos negativos. Ele também publica faixas de PA e UA.
- Uma revisão de 2024 ([Anzalone et al.](https://doi.org/10.3390/app14072887), seção 4.3) indica BOA ou mIoU quando as classes são desbalanceadas.
- O CloudS2Mask ([Wright 2024](https://doi.org/10.1016/j.rse.2024.114122)) anuncia +2,8% de BOA em sombra sobre o UNetMobV2, treina a
  etapa final com perda Dice e escolhe a taxa de aprendizado pelo BOA. Na tabela A.1 dele, a fração de imagens com PA acima de 0,9 sobe de 24,0% para 35,5%, e a de UA
  acima de 0,9 cai de 45,4% para 40,1%. As faixas baixas melhoram nas duas. Portanto há ganho real **e** sinal de mudança de
  ponto de operação; sem os escores não dá para separar os dois. Números conferidos na tabela em 28/12/2026.

## Conclusão para o artigo

- **Não pode ser vendido como novo:** limiar × perda; comparar perdas com o limiar ajustado ou a revocação igualada (Choi 2026); limiar
  ótimo que depende da raridade da classe (Bice 2021); acurácia balanceada enganosa com classe rara; ajuste de limiar em máscara de
  nuvem; várias seeds no CloudSEN12+.
- **O que sobra e é nosso:** medir quanto a métrica-padrão do CloudSEN12 paga por prever sombra demais, testar por que
  (com nuvem como controle), e mostrar que ela também não vê diferenças de precisão na mesma revocação, nas nossas redes e em quatro
  versões publicadas (E16).
- **Cal e Tiscornia 2026, lido em 28/12/2026, não toma a contribuição:** o limiar é escolhido pelo IoU mediano, para nuvem e para nuvem com
  sombra juntas. A sombra sozinha não aparece, e o BOA é só uma métrica relatada.
- **CLOSDI (Cal, 2026), lido em 28/12/2026, também não:** ajusta limiar para sombra sozinha, mas pelo IoU, e não mede o que o BOA paga. Serve de
  exemplo do uso que questionamos, porque ordena métodos de sombra pelo BOA mediano.

## Busca de 30/12/2026: nota de sombra contra nota da máscara final

**Pergunta:** alguém já mostrou que a mesma mudança sobe a nota de sombra e derruba a da máscara com nuvem e sombra juntas? **Não encontrei.** Isso não prova ineditismo.

**Onde procurei:** OpenAlex (17 formulações por palavra-chave e 2 por sentido), SciSpace (3 perguntas), Lacuna, web (5 buscas) e a lista de quem cita o CloudSEN12, o CloudSEN12+, o CloudS2Mask, o OmniCloudMask e
Tarrio 2020 (até 50 mais recentes de cada). De quase todos esses só vi título ou resumo. Não procurei em japonês, chinês nem em teses fechadas.

| Trabalho | O que já mostrou | O que sobra para nós |
|---|---|---|
| [Tarrio et al., 2020](https://doi.org/10.1016/j.srs.2020.100010) (texto completo, por resumo automático) | **Um paralelo, com modelos diferentes.** Na Tabela 3, o conjunto condicional acha mais sombra que a floresta aleatória (71,9% contra 62,4%) e fica atrás em limpo contra não limpo (90,3% contra 91,9%), porque perde mais pixel limpo (8,3 contra 5,2 pontos). Diz que perder pixel limpo pode ser preferível a deixar contaminação. O Tmask (78,7% da sombra, 73,1% em limpo contra não limpo) **não** serve de exemplo: o erro dele é contaminação que escapa (20,6 pontos), não pixel limpo perdido (6,4) | Compara algoritmos diferentes, pela revocação de sombra. Não mostra a mesma nota subindo e descendo, nem isola uma mudança só, nem fala da métrica |
| [Smits, 2010](https://doi.org/10.1186/1471-2288-10-89) (lido na íntegra) | O índice de Youden, que ordena limiares como a acurácia balanceada, equivale a escolher por custo com um preço que depende da frequência da classe; em outra população, o preço muda | Teoria em testes médicos. **O princípio dos "dois preços" é dele e tem de ser citado.** Nosso é medir os dois preços na mesma tabela de um benchmark |
| [Drummond e Holte, 2006](https://doi.org/10.1007/s10994-006-8199-5) (não lido na íntegra) | A curva de custo, para comparar classificadores ao longo do preço dos erros | É o método da Figura 4 |
| [Hughes e Hayes, 2014](https://doi.org/10.3390/rs6064907) (lido em trecho) | Alargar a máscara captura mais contaminação e perde céu limpo vizinho | Dilatação, não métrica |
| [Aybar et al., 2022](https://doi.org/10.1038/s41597-022-01878-2) (texto completo, por resumo automático) | Publica as três colunas, com faixas de acurácia do produtor e do usuário ao lado, e explica por que a de válido/inválido se afasta da de nuvem. Não a confronta com a de sombra | É a tabela que usamos |
| [Wright et al., 2024, CloudS2Mask](https://doi.org/10.1016/j.rse.2024.114122) (resumo e trechos) | Relata as três colunas no resumo e mede a validação pelo BOA de válido/inválido | **Contraexemplo honesto:** nem todo mundo resume o avanço só pela sombra. O texto da introdução foi corrigido por isso |
| [Xia et al., 2026, "Make more pixels usable"](https://doi.org/10.1016/j.isprsjprs.2026.04.039) (só o resumo) | Um índice contínuo de contaminação, com limiar que o usuário ajusta, para aproveitar mais pixels | Propõe um modelo; pelo resumo, não trata de métrica. **Texto fechado, não obtido:** citar só pelo que o resumo diz |
| [Luo et al., 2025](https://doi.org/10.1016/j.srs.2025.100278) (lido na íntegra; [ficha](fichas/luo-2025-swin-unet.md)) | O CloudS2Mask publicado tem F1 de sombra maior que o Swin-Unet deles (0,743 contra 0,691) e F1 de céu limpo menor (0,913 contra 0,935). Retreinado nos dados deles, o CloudS2Mask perde essa vantagem (0,676). Pela Tabela 3, por conta nossa, o CloudS2Mask publicado tem nota de sombra 4,5 maior que a versão retreinada e nota da máscara junta 1,3 menor. A série temporal dele também é menos suave que a do Swin-Unet | **O mais próximo, mas não limpo.** A discordância aparece na tabela e no uso, mas eles a explicam por dados de teste vistos no treino e por erro de rótulo, não pela métrica. Não isola a causa, não relata a máscara junta nem mexe no ponto de operação |
| [Baetens et al., 2019](https://doi.org/10.3390/rs11040433) (texto completo, por resumo automático) | Valida a máscara de nuvem e sombra de três processadores juntando tudo em válido e inválido | Dá base para tratar a máscara conjunta como o que o usuário aplica. Não olha a sombra à parte |
| [Aybar et al., 2024, CloudSEN12+](https://doi.org/10.1016/j.dib.2024.110852) (lido no PubMed Central) | Os anotadores otimizaram a F2, que pesa mais o que se deixa passar | Existe uma preferência declarada, mas na anotação, não nas colunas do benchmark. **"Nenhuma diz qual" precisa dessa ressalva** |
| [Pasquarella et al., 2023, Cloud Score+](https://doi.org/10.1109/cvprw59228.2023.00206) (só o resumo) | Uma nota contínua de qualidade, que vira máscara quando o usuário escolhe o limiar | Prática que o artigo apoia; não trata do que a métrica premia |
| [Vickers e Elkin, 2006](https://doi.org/10.1177/0272989x06295361) (só o resumo) | A curva de decisão: o benefício do modelo para cada peso entre os dois erros | Outro nome, na medicina, para a ideia da Figura 4. Citar junto de Drummond e Holte |
| [Zekoll et al., 2021](https://doi.org/10.3390/rs13010137) (só o resumo) | Três máscaras de Sentinel-2 podem divergir também porque usam margens de dilatação diferentes | Base para comparar a constante com a dilatação (E27) |
| [Xia e Xia, 2026](https://doi.org/10.1080/01431161.2026.2753684) (só o resumo) | Em Landsat-8, com cinco seeds, nenhum ajuste do decodificador dá ganho sustentado dentro do conjunto | Apoia o uso de várias seeds. Não trata de sombra nem de métrica |
| [Tang et al., 2024](https://doi.org/10.1109/tgrs.2024.3446950) (lido na íntegra; [ficha](fichas/tang-2024-eficacia.md)) | A frequência da classe distorce as notas de segmentação em sensoriamento remoto; propõe a eficácia, que a desconta, e lista a acurácia balanceada como geralmente insensível ao desbalanceamento | Não move a decisão, não trata de nuvem nem confronta duas colunas. Insensível à proporção do teste não quer dizer neutra quanto à decisão: com os mesmos pixels, a nossa constante sobe a acurácia balanceada de sombra e baixa a eficácia (E30) |
| [Xiao et al., 2024](https://doi.org/10.1016/j.jag.2024.104256) (lido na íntegra; [ficha](fichas/xiao-2024-proporcao-do-teste.md)) | Com o mapa fixo, a proporção de classes do teste infla a acurácia do usuário e o F1; reavalia 42 mapas | É o desenho inverso do nosso: aqui o teste é fixo e muda a decisão. Não usa acurácia balanceada nem trata de sombra. Apoia o limite de que os nossos preços são os desta amostra |
| [Golgiyaz, 2026](https://doi.org/10.1088/2632-2153/aeb9a4) (só o resumo) | O ótimo da acurácia balanceada fica num limiar igual à frequência da classe; o limiar ótimo por custo depende da razão entre os erros | Princípio, sem imagem de satélite. Citar com Smits e Menon |
| [Juraska e Chien, 2026](https://doi.org/10.1109/jstars.2026.3683421) (só o resumo) | No JSTARS, a Focal Tversky melhora o F1 em deslizamentos | O resumo só relata ganhos |

**Conclusão:** a contribuição se mantém. O preço embutido na acurácia balanceada entra como resultado conhecido (Smits 2010). O precedente mais próximo é Luo 2025, lido na íntegra em 31/12/2026: tem a discordância na tabela, mas não a aponta nem a atribui à métrica. Tarrio 2020 fica como um paralelo entre algoritmos (corrigido em 30/12/2026).
