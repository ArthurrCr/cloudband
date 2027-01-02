# Artigo 1: a nota de sombra contra a nota da máscara

Revisão de 02/01/2027, com outras famílias de modelos (E34); de 31/12/2026, com a comparação com a dilatação (E27), a escolha do limite no KappaSet (E28), o teste de uso (E29) e a [avaliação da revista](avaliacao-revista-artigo-1.md), e de 30/12/2026, depois do parecer de quatro agentes de IA. O centro continua o mesmo, mas a história mudou em três pontos: a troca é mostrada ao longo da constante, e não só no extremo; a explicação usa o preço de cada
patch; e a Focal Tversky volta como exemplo real (E26). `[SUGESTÃO DE IA, aprovada pelo autor em 30/12/2026; falta o orientador]`. Comparação com a literatura: [o que já foi publicado](../literatura/novidade-artigo-1.md).

**Veredito:** rascunho escrito em 31/12/2026, em [artigo-1/](artigo-1/README.md). Falta a revisão dos autores e do orientador. A escolha do limite (E28) e o teste de uso (E29) foram feitos em 31/12. Luo 2025, Tang 2024 e Xiao 2024 foram lidos inteiros em 31/12; "Make more pixels usable" é fechado e não foi obtido.

**Segunda versão, 31/12/2026, depois das notas de quatro agentes.** Notas de 0 a 5, média: novidade 2,8; solidez 3,4; relevância 3,3; clareza 3,1; reprodutibilidade 3,4. Os quatro pediram revisão grande. O que mudou no rascunho:
- o artigo separa o que já decorre da métrica (duas notas com limiares ótimos diferentes têm de se separar) do que foi medido: o tamanho, de quais patches vem, o que vale para quem usa a máscara e quanto dá para guardar;
- saiu a frase "as redes confiam demais no céu limpo". Ela supunha que somar ln(preço) só à sombra é a regra ótima, e não é;
- "a constante equivale à dilatação" virou "não detectamos vantagem", com os limites dos intervalos: −0,22 a +0,33 com 20 m, −0,53 a +0,37 com 60 m;
- o artigo diz que nenhum ranking publicado se inverteu, e que o efeito continua com 60 épocas (E33);
- o teste de uso está em reflectância (0,0007 a 0,0013), com o aviso de que depende de poucas regiões e da referência;
- raridade, eficácia e revocação igualada foram para o complementar. São 6 figuras no artigo e 6 no complementar.

**Terceira versão, 02/01/2027, com a constante em toda a máscara (E32).** Somar a constante à nuvem e à sombra juntas deixa menos contaminação que somá-la só à sombra, pelo mesmo céu limpo perdido: 0,09 a 0,59 ponto a menos no CloudSEN12+ (7 de 8 intervalos sem o 0) e 0,29 a 0,68 no KappaSet (6 de 6). Com preço 3, custa 3% a 20% menos que a dilatação. A constante só na sombra e a dilatação são equivalentes dentro de ±0,5 ponto nos dois conjuntos. Ainda assim, a soma também baixa a nota da máscara. O artigo passa a recomendá-la a quem só usa a máscara. Onde este plano diz que o KappaSet não foi medido com a dilatação, ou recomenda dilatar, vale o que está aqui.

**Quarta versão, 02/01/2027, com outras famílias de modelos (E34) e a segunda avaliação dos agentes.** Notas antes desta versão: novidade 2,6; solidez 3,5; relevância 3,3; clareza 2,9; reprodutibilidade 3,0. O que mudou:
- **doze modelos em vez de oito.** A UNetMobV2 V1 e V2, a DTACSNet e o CloudS2Mask repetem o efeito: sombra +2,8 a +5,6, máscara −0,7 a −1,9, previsto e publicado antes de rodar;
- **a consequência para um ranking.** Entre 13 modelos publicados, como distribuídos, nenhum dos 78 pares tem vencedores opostos nas duas notas. Com a constante, sete de oito redes iriam ao primeiro lugar em sombra e cairiam para 7º a 9º na máscara; 36 de 96 comparações ficam opostas (exploratório). É a figura 2;
- **a causa foi testada.** Sem a constante nos patches com até 50% de céu limpo, a nota da máscara sobe 0,2 a 0,5 nos doze;
- **a constante em toda a máscara** ganha da constante na sombra em 18 de 18 comparações, mas em 5 delas a diferença cabe em ±0,5. Na imagem sem nuvem ela também não melhora o resultado, e contra a dilatação o lado depende da referência;
- os resultados contrários apontados na avaliação entraram no texto.

**Quinta versão, 02/01/2027, depois da terceira avaliação, por quatro agentes novos.** Notas da versão anterior: novidade 3,0; solidez 3,6; relevância 3,5; clareza 2,9; reprodutibilidade 3,8. Os quatro pediram revisão grande, quase toda de texto e de contas com os dados salvos. O que mudou (E35):
- **mensagem única:** uma nota de sombra maior pode vir só do ponto de operação e não garante uma máscara melhor. Título novo: "A Higher Cloud-Shadow Score Need Not Mean a Better Cloud Mask: The Operating Point in Sentinel-2 Benchmarks";
- **ranking refeito com todas as redes ajustadas:** a diferença típica entre duas redes cai de 1,1 para 0,6 em sombra e sobe de 0,7 para 1,6 na máscara. A comparação de uma rede ajustada contra as outras sem ajuste fica como ilustração, com o aviso de que favorece a ajustada;
- **corrigido:** 8 dos 78 pares publicados têm vencedores diferentes nas duas notas; nenhum com as duas diferenças sustentadas;
- **decomposição em vez de teste da causa;**
- **uma seção só** para margem, constante conjunta e imagem sem nuvem. São 5 figuras e 4 tabelas no artigo, e 8 figuras no complementar.

Onde este plano fala em oito modelos, ou diz que só o OmniCloudMask cobre modelos de terceiros, vale o que está aqui.

**O que ainda falta:** montar o repositório aberto, e a revisão dos autores e do orientador.

**Contribuição, em uma frase:** no CloudSEN12+, medimos quanto a nota de sombra pode subir antes de a nota da máscara final cair, mostramos que a queda vem dos patches com pouco céu limpo, que o ganho em sombra dá à
máscara o mesmo que alargá-la em poucos pixels, e que uma imagem sem nuvem feita com ela fica mais longe da referência. Damos também uma receita, sem treinar nada, para ficar do lado barato dessa troca.

**Os quatro resultados que a sustentam:**
1. **As duas notas se separam a partir de um ponto.** Uma constante somada ao escore de sombra move o modelo ao longo da troca. Com a perda da máscara limitada a 0,5 ponto na validação, a sombra sobe 1,7 a 2,7 pontos no teste e a mediana da máscara não muda de
   forma distinguível, nos 8 modelos. Pela média dos patches, ela cai 0,3 a 0,7; com os pixels somados, fica igual. Com a constante de maior nota de sombra, a sombra sobe 3,5 a 4,5 e a máscara cai 1,0 a 2,7. A Focal Tversky, um jeito comum de achar mais classe rara, faz a mesma troca com 30 épocas: sombra +1,7 a +2,7, máscara
   −0,6 a −1,2 (E18, E22, E26).
2. **A máscara perde onde há pouco céu limpo.** Num patch, a nota da máscara cai quando a constante gasta mais pixel limpo por contaminado do que a razão entre os dois naquele patch. Ela gasta 1,3 a 1,9, e 62% a 72% dos patches têm razão menor. Onde o céu
   limpo ocupa até 10% do patch, a queda mediana é de 5 a 9 pontos; acima de 75%, a nota sobe perto de 1. Com os pixels somados, a queda total é de só 0,2 a 0,7. Números do CloudSEN12+; no KappaSet a ordem das faixas falha na primeira (E26).
3. **Para a máscara, o ganho em sombra vale o que uma borda fixa já daria.** Com o mesmo céu limpo perdido, a constante e uma dilatação de 20 m deixam passar quase a mesma contaminação: a diferença é de no máximo 0,2% dela, nos 8 modelos. A constante de maior nota de sombra equivale a alargar a máscara em 23 a 30 m (E27).
   Se compensa, depende do preço de um pixel contaminado. No CloudSEN12+, a constante de maior nota de sombra ganha de não somar nada a partir de 1,3 a 1,9 pixel limpo por contaminado, e é a melhor entre 2,1 e 3,5. No KappaSet, a partir de 0,9 a 1,2, e é a melhor
   entre 1,2 e 1,7 (E23).
4. **Ao compor uma imagem sem nuvem, a coluna da máscara é que acerta.** Com 5 datas de cada uma das 195 regiões do teste, fizemos a imagem sem nuvem (mediana das datas limpas) com cada máscara. A constante de maior nota de sombra afasta a imagem da feita com a máscara do anotador
   nos 8 modelos, com diferença sustentada: +0,07 a +0,13 ponto de reflectância, 8% a 15% da distância. A limitada não muda de forma sustentada. Visto depois, sem previsão: a constante ajuda onde o pixel só tem uma data limpa e atrapalha onde tem três ou mais (E29).

**No KappaSet,** a queda da máscara se repete e é maior (2,5 a 3,4). O limite de 0,5 não se transfere: com ele, a máscara ainda cai 0,5 a 1,0. Escolhido em metade do próprio KappaSet, ele vale na outra metade: máscara −0,44 a −0,46 em média, com sombra +0,7 a +1,1. Mas isso pede centenas de lugares anotados (E28). E o ganho em sombra com a constante maior depende de como se contam os patches sem sombra (E20, E22, E26).

**O que muda para o leitor:** quem propõe um modelo relata a coluna da máscara (válido/inválido) junto da de sombra e diz como escolheu o ponto de operação. Quem usa um modelo escolhe a constante na validação com um limite para a perda da máscara, ou
pelo preço que aceita pagar, com centenas de lugares anotados dos próprios dados: com 25 a 100, a perda média fica perto de 0,6, e 13% a 21% das escolhas perdem mais de 1 ponto (E28). Quem só usa a máscara pode trocar a constante por uma dilatação de mesmo custo; a constante serve a quem precisa da classe sombra. Quem compõe imagens com três ou mais datas limpas não ganha nada com ela.

**O que o artigo não diz:**
- que a constante é ruim. Até certo ponto ela custa pouco, e depois depende do preço;
- que a constante limitada é de graça. Ela não muda a mediana de forma distinguível, mas baixa a média dos patches em 0,3 a 0,7;
- que a máscara fica pior em qualquer critério. O F1 dela cai pouco no CloudSEN12+ (0,16 a 0,64) e fica igual ou sobe até 0,26 no KappaSet;
- que o limite é uma garantia. Ele vale em média; mesmo com cerca de 470 lugares, um terço ou mais das escolhas passa de 0,5, mas só 1% a 2% passam de 1 ponto (E28);
- que o BOA está errado;
- que a Focal Tversky sempre faz essa troca. Com 60 épocas e uma seed, os sinais se repetem, mas a queda da máscara só se sustenta em uma rede;
- que a constante é melhor que dilatar a máscara, ou pior. No CloudSEN12+ elas empatam; no KappaSet não medimos;
- que a raridade é a única causa;
- que a constante piora qualquer uso. O teste é de composição com 5 datas; perder data limpa conta como erro porque o lugar mudou entre elas, e numa série densa deve custar menos;
- que a nota da máscara prevê o uso em geral. Ela e a distância têm uma premissa em comum: as duas punem céu limpo perdido.

**Tipo, leitor e veículo:** comparação de modelos com foco em avaliação; leitores de sensoriamento remoto. **Veículo: IEEE JSTARS**
(justificativa na seção 6).

**Extensão:** cerca de 7.000 palavras, formato de duas colunas do IEEE, resumo de 150 a 250 palavras.

**Suposições:**
- artigo em inglês. No texto, "balanced accuracy" por extenso: para quem usa Sentinel-2, BOA é a reflectância na base da atmosfera;
- "constant" no texto e nos eixos, nunca "bias";
- resultado principal nas 13 bandas em L1C, que treinaram com o recorte corrigido. "Sentinel-2 Level-1C" aparece no resumo;
- R-G-NIR como material complementar, com a limitação L1 declarada.

Título do rascunho: "Raising the cloud-shadow score can lower the cloud-mask score: implicit error prices in Sentinel-2 benchmarks"

Títulos alternativos:
- "One constant, two verdicts: why a better cloud-shadow score can mean a worse-scoring cloud mask" (o anterior)
- "How much cloud shadow can a mask afford? Error prices in Sentinel-2 cloud benchmarks"

---

## 1. O que já temos e o que falta

### Já temos

| Resultado | Números | Onde |
|---|---|---|
| Comparação controlada com entropia cruzada, 13 bandas | OCM − Swin por ROI: sombra +0,78 [0,42; 1,15], só com regiões; com seeds, [0,20; 1,40]; clear +0,25; cloud +0,32 | E07 |
| A mesma comparação em R-G-NIR (complementar) | OCM − Swin em sombra +1,73 por ROI | E06 (recorte antigo, L1) |
| Ablação da perda nas 4 redes | Focal Tversky − entropia cruzada em sombra: +0,93 (OCM) a +2,83 (Swin) por ROI; clear e cloud perto de −0,5, menos no Swin (−0,14 e −0,25) | E11 |
| A troca precisão × revocação | Sombra: revocação +2 a +6,5; precisão −5 a −7; F1 igual (Swin, 79,13 → 79,00) ou menor (OCM, 79,58 → 78,12) | E11, `class-metrics-l1c13-ce-vs-ft.csv` |
| O ranking muda com a perda | Com Focal Tversky, OCM − Swin em sombra = −1,12 [−1,60; −0,68], p 0,004; diferença mediana −0,10; OCM vence em 48% das ROIs. Só com 30 épocas: não se repete com 60 (E19) | E11 |
| Cauda e falhas completas | O Swin com Focal Tversky tem a melhor cauda de sombra e 0,30% de falhas completas, contra 0,80% com entropia cruzada | E09, E11 |
| Referência externa ao protocolo | OmniCloudMask 1.0 a 4.0 no mesmo teste | E06 |
| **Perda × arquitetura, testada diretamente** | A Focal Tversky muda OCM − Swin em sombra em −1,90 ponto de BOA por ROI, IC com ROIs e seeds [−2,64; −1,15]; em F1 agregado, −1,33 [−2,32; −0,39]. Com 60 épocas, seed 0: +0,45 [−0,17; 1,03] de BOA por ROI | E12, E19 |
| **Inversão por seed** | Com uma seed por modelo, o vencedor OCM × Swin em sombra muda em 32% das escolhas (entropia cruzada) e 4% (Focal Tversky) | E12 |
| **Concordância entre métricas** | Em sombra, τ entre BOA mediano e F1 = −0,21 nas 8 redes; o 1º em BOA (Swin, Focal Tversky) é o 3º em F1, e o 1º em F1 (OCM, entropia cruzada) é o 5º em BOA | E12 |
| **Tabelas exatas** | Precisão, revocação, F1 e IoU dos 16 modelos | E12, `class-metrics-all-models-l1c-test.csv` |
| **Focal Tversky no mesmo ponto de operação** | Na mesma revocação, a precisão da Focal Tversky é menor no OCM (−2,54 [−3,73; −1,30]) e no convnext (−1,96), e inconclusiva na regnety e no Swin. Vale para 30 épocas (E19) | E13 |
| **OCM − Swin no mesmo ponto de operação** | Com entropia cruzada, +0,78 vira 0,00 [−0,49; 0,48] a 80% de revocação | E13 |
| **O BOA mediano premia excesso de sombra** | Um viés constante leva o OCM de 89,8 a 93,5 de BOA mediano, com a precisão indo de 82% a 65% e o F1 de 79,6 a 75,7 | E13 |
| **Validação externa, KappaSet** (9.237 sub-tiles, 1.077 produtos) | O viés do CloudSEN12+ sobe o BOA mediano do OCM de 90,6 para 92,1 e derruba o F1 de 66,0 para 56,9; OCM − Swin com entropia cruzada = +0,29 [−0,14; 0,73]; a Focal Tversky perde ~2 pontos de F1 nas quatro redes e não separa melhor em nenhuma; τ entre BOA mediano e F1 = −0,36 | E14 |
| **O preço embutido no BOA** | No patch mediano com sombra (12,3% dos pixels), 1 pixel perdido pesa como 7,2 falsos (9,4 com os pixels somados); 304 dos 975 patches não têm sombra e ficam fora do BOA de sombra, com 13% dos falsos positivos do OCM | E15 |
| **Nuvem como controle** | O viés escolhido rende −0,06 a +0,07 de BOA mediano em nuvem, contra +3,7 a +4,2 em sombra | E16 |
| **Viés por raridade** | O melhor viés cai da classe rara para a comum nos três casos; em nuvem vai de +1,5 a +2,2 no grupo mais raro a −1,4 a −1,6 no mais comum; em sombra varia menos que o previsto. A queda tem intervalo acima de 0 em todas as redes, menos na regnety no KappaSet | E16, E18, `vies-previsto-e-melhor.png` |
| **OmniCloudMask 1.0 a 4.0** | A constante rende +3,5 a +4,5 de BOA e tira 17 a 23 de precisão. As diferenças entre versões na mesma revocação valem as de E22, abaixo | E16 |
| **KappaSet sem áreas repetidas** | Conclusões de E14 mantidas; OCM − Swin na mesma revocação passa a +0,48 [0,01; 0,93] de BOA por produto, com precisão inconclusiva | E16 |
| **Intervalos e testes** | Os três resultados centrais se sustentam com reamostragem de regiões e seeds e correção de Holm. Ganho em sombra menos ganho em nuvem, no OCM: +3,72 [3,14; 4,35] de BOA mediano | E18 |
| **Dobro de épocas**, seed 0 | OCM com entropia cruzada: a constante rende +3,50 de BOA mediano (30 épocas: +3,74) e tira 15,94 de precisão. OCM − Swin na mesma revocação: −0,30 [−0,70; 0,15] de BOA por ROI. Focal Tversky − entropia cruzada no OCM: precisão −0,93 [−1,88; 0,08], contra −3,03 [−3,99; −2,08] com 30 épocas; F1 empatado em 80,08 | E19 |
| **Patches sem sombra** | O ganho com a constante se sustenta no CloudSEN12+ nas quatro formas de contar (menor limite inferior 1,23); no KappaSet só na nossa, que é a do código do CloudSEN12. O BOA do mesmo modelo muda 9,3 a 10,4 pontos com a forma; entre os 8 modelos, na nossa, a diferença é de 1,4 | E20 |
| **Máscara final**, 29/12/2026 | A constante de sombra derruba o BOA mediano de nuvem + sombra: OCM −1,03 [−1,80; −0,37], OmniCloudMask 1.0 −2,72 [−3,63; −1,50]; KappaSet, −2,50 a −3,41. Sustentada nos 12 casos e nas quatro formas de contar | E22, `final-mask.csv` |
| **Pixel limpo retirado** | CloudSEN12+: de 4,5–6,7% para 7,0–10,0%. KappaSet: de 9,2–14,2% para 12,3–18,1% | E22, `clear-pixel-cost.csv` |
| **Ganho sem custo** | Constante de maior F1 na validação: +0,55 a +1,59 de BOA mediano em sombra, F1 igual ou maior | E22, `shadow-gain-split.csv` |
| **Revocação exata, 70% a 90%** | 3.0 − 2.0 a 80%: precisão +3,32 [1,60; 5,28], BOA de todos os pixels +0,22 [0,10; 0,36], BOA mediano +0,04 [−0,66; 0,59]. 4.0 − 3.0: +0,82 [−0,20; 1,83] e −0,09; 2.0 − 1.0: +0,32 [−1,06; 1,62] e −0,16, em precisão e BOA mediano. Corrige os valores de E16 (na constante da validação, 3.0 − 2.0 era +3,01) | E22, `exact-recall.csv` |
| **Curva de custo**, 30/12/2026 | A constante da nota de sombra ganha de não somar nada acima de 1,3 a 1,9 pixel limpo por pixel contaminado (KappaSet, 0,9 a 1,2) e é a melhor entre 2,1 e 3,5 (KappaSet, 1,2 a 1,7). As três previsões registradas falharam, no todo ou em parte | E23, `cost-curve-prices.csv` |
| **Cenas reais**, 30/12/2026 | Três cenas escolhidas por regra escrita antes. Na mais comum (56% dos patches), sombra 91,7 → 94,0 e máscara 94,0 → 91,6 no OCM | E24, `fig3.pdf`, `figs2.pdf` |
| **Sem as bordas do rótulo**, 30/12/2026 | Sem 20 m de cada lado, a contradição se sustenta nos 8 modelos: sombra +1,87 a +2,36 (era +3,45 a +4,50), máscara −0,91 a −2,65 (era −1,00 a −2,65), nos patches que ainda têm nota sem as bordas. Também com 10 e 50 m. No teste inteiro, 56% a 63% do pixel limpo perdido está a mais de 50 m de qualquer borda | E25, `label-edges-scores.csv`, `figs3.pdf` |
| **A troca ao longo da constante**, 30/12/2026 | Perda da máscara limitada a 0,5 na validação: sombra +1,66 a +2,74, máscara −0,31 a +0,02, nenhuma distinguível de 0 pela mediana; pela média dos patches, −0,29 a −0,67, as oito com intervalo abaixo de 0. KappaSet: sombra +0,98 a +1,27, máscara −0,54 a −0,96, sustentadas | E26, `trade-off-changes.csv`, `fig2.pdf` |
| **O preço de cada patch** | Mudança da máscara por céu limpo: −5,2 a −9,4 até 10%; +0,9 a +1,2 acima de 75%. Sobe de faixa em faixa nos 8 modelos; no KappaSet, não na primeira | E26, `trade-off-by-clear.csv` |
| **Quatro formas de somar a máscara** | CloudSEN12+: mediana −1,0 a −2,7; média dos patches −1,9 a −3,5; média das regiões e todos os pixels −0,2 a −0,7, com o OCM tocando o 0. Com a constante limitada: média dos patches −0,3 a −0,7; pixels somados 0,0 a +0,1 | E26, `trade-off-ways.csv` |
| **Focal Tversky nas duas notas** | 30 épocas: sombra +1,71 a +2,71, máscara −0,56 a −1,23, as oito sustentadas. Com a mesma nota de sombra, perde 0,8 a 1,1 de máscara a mais que uma constante em três redes (exploratório) | E26, `trade-off-loss.csv`, `trade-off-same-shadow.csv` |
| **A constante contra a dilatação**, 31/12/2026 | Com o céu limpo que 20 m de dilatação tiram, a constante deixa −0,05 a +0,18 da contaminação a mais. Custo sem diferença sustentada com preço 2 e 3. As duas juntas custam 1,0% a 3,4% menos que só dilatar, com preço 2 e 3. Na máscara já dilatada a constante ainda baixa a nota: −2,4 a −3,7 com 20 m | E27, `dilation-same-clear.csv`, `dilation-cost.csv`, `fig5.pdf` |
| **O limite escolhido no KappaSet**, 31/12/2026 | Escolhido em uma metade e lido na outra, 1.000 divisões: máscara −0,44 a −0,46 e sombra +0,68 a +1,08, nas 4 redes; as cinco previsões se confirmaram. Com 25 a 100 lugares, 13% a 21% das escolhas perdem mais de 1 ponto; com 470, 1% a 2% | E28, `local-limit-changes.csv`, `local-limit-squares.csv` |
| **Teste de uso: a imagem sem nuvem**, 31/12/2026 | Distância até a imagem do anotador: constante maior +0,07 a +0,13 ponto de reflectância, sustentada nos 8; limitada +0,01 a +0,03, nenhuma. Contra a dilatação, empate. Por datas limpas: −0,23 a −0,31 com uma, +0,16 a +0,31 com três ou mais (exploratório). A nota da máscara vai para o mesmo lado que a imagem em 81% a 87% das regiões; a de sombra, em 26% a 39% (exploratório) | E29, `composite-recipes.csv`, `composite-views.csv`, `composite-regions.csv`, `fig6.pdf` |
| **Outra métrica para classe rara: a eficácia de Tang 2024**, 31/12/2026 | Com os pixels somados, a constante de maior nota de sombra sobe o BOA de sombra em 4,9 a 6,2 e baixa a eficácia em 2,0 a 3,3, nos 8 modelos. Escolhida pela eficácia, a constante fica em 0,1 a 0,3, contra 1,3 a 1,9 (exploratório) | E30, `trade-off-efficacy.csv` |
| Protocolo auditado | Divisão por ROI sem vazamento; LR e checkpoint escolhidos na validação; defeito do recorte corrigido | E02, E03, E05 |

### Falta, em ordem (nada obrigatório)

| # | O quê | Que crítica responde | Custo |
|---|---|---|---|
| 0 | **A constante em toda a máscara e o KappaSet (E32):** contra a constante só na sombra e a dilatação | "Por que não mexer direto no limite do céu limpo?" | **Feito em 01/01/2027** |
| 1 | **Onde cai a sombra falsa:** água, solo escuro, relevo. A maior parte do pixel limpo perdido está longe das bordas do rótulo (E25) | "Que superfícies confundem?" | Inferência e um mapa de cobertura; opcional |
| 2 | **A dilatação no KappaSet** | "O empate vale fora do CloudSEN12+?" | Só inferência; opcional |
| 3 | **Varredura de nuvem nas versões publicadas**; uma segunda perda; PixBox S2 | Críticas que perderam peso | Opcional; não recomendado agora |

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
| O melhor viés cai da classe mais rara para a mais comum, em sombra e em nuvem, e fica negativo onde a nuvem cobre quase tudo | Confirmada na direção. Em sombra a queda é bem menor que a prevista. Dois grupos saem da ordem: um no Swin, no CloudSEN12+, por 0,30, e um no OCM, no KappaSet, por 0,04 |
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
  - **as notas podem discordar entre modelos:** em [Luo 2025](https://doi.org/10.1016/j.srs.2025.100278) ([ficha](../literatura/fichas/luo-2025-swin-unet.md)), o CloudS2Mask publicado ganha da mesma rede retreinada em F1 de sombra (0,743 contra 0,676) e
    perde em céu limpo (0,913 contra 0,933). Refizemos da Tabela 3 as notas que faltam: sombra perto de +4,5, máscara −1,3. É o precedente mais próximo, mas não é limpo: os treinos são diferentes e, segundo eles, o publicado viu parte do teste. Eles não ligam isso à métrica. Em [Tarrio 2020](https://doi.org/10.1016/j.srs.2020.100010), o conjunto condicional acha mais sombra que a floresta aleatória (71,9% contra 62,4%) e fica atrás em limpo contra não limpo (90,3% contra 91,9%). Nenhum
    dos dois isola uma mudança só;
  - **a curva de custo tem um par na medicina,** a curva de decisão: [Vickers e Elkin 2006](https://doi.org/10.1177/0272989x06295361);
  - **alargar a máscara é prática comum,** e máscaras divergem também pela margem usada: [Zekoll 2021](https://doi.org/10.3390/rs13010137), [Hughes e Hayes 2014](https://doi.org/10.3390/rs6064907);
  - **quem usa a imagem recebe a máscara junta:** [Baetens 2019](https://doi.org/10.3390/rs11040433) valida nuvem e sombra como uma classe só, e o [Cloud Score+](https://doi.org/10.1109/cvprw59228.2023.00206) entrega uma nota contínua com
    limiar do usuário;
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
- **Raridade da classe e notas em sensoriamento remoto, a separar do nosso:** [Tang 2024](https://doi.org/10.1109/tgrs.2024.3446950) ([ficha](../literatura/fichas/tang-2024-eficacia.md)) propõe a eficácia, que desconta a frequência da classe, e lista a acurácia balanceada como geralmente insensível ao desbalanceamento;
  [Xiao 2024](https://doi.org/10.1016/j.jag.2024.104256) ([ficha](../literatura/fichas/xiao-2024-proporcao-do-teste.md)) fixa o mapa e varia a proporção de classes do teste. Aqui o teste e os pesos ficam fixos e o que muda é a decisão. O ponto a dizer: não depender da proporção do teste não impede a métrica de premiar sombra a mais (E30). [Golgiyaz 2026](https://doi.org/10.1088/2632-2153/aeb9a4) liga o ótimo da acurácia balanceada à frequência da classe: citar com Smits e Menon (só o resumo lido).
- **O que não encontrei** (OpenAlex, SciSpace, Lacuna e web, 25, 29 e 30/12/2026; não prova ineditismo): quanto o BOA do CloudSEN12 paga por
  prever sombra demais, e uma mesma mudança que suba a nota de sombra e derrube a da máscara final, medida ao longo do caminho. A segunda parte teve busca própria em 30/12, quase toda por título e resumo.
- **Fechado, não obtido:** "Make more pixels usable", ISPRS Journal 2026 (https://doi.org/10.1016/j.isprsjprs.2026.04.039). O resumo fala de um índice com limiar ajustável pelo usuário, não de métrica. Será citado só por isso, sem afirmar nada do texto. Se aparecer (portal da CAPES ou autores), ler antes de submeter.
- **Rótulos imperfeitos:** [Foody 2023](https://doi.org/10.1371/journal.pone.0291908), lido inteiro por um agente, mostra em simulação que o erro do rótulo distorce revocação e especificidade conforme a raridade.
  [Aybar 2023](https://doi.org/10.1109/IGARSS52108.2023.10282381), só o resumo, julga imprecisos mais de 44% dos rótulos do KappaSet e de outro catálogo e atribui isso a protocolos diferentes. Nenhum tira a contribuição; os dois entram como limite.
- **O BOA já era usado em nuvem:** o CMIX ([Skakun 2022](https://doi.org/10.1016/j.rse.2022.112990)) o usa porque os conjuntos tinham nuvem e céu limpo
  desbalanceados. Mas a primeira edição do CMIX só avalia nuvem e deixa a sombra de fora (a segunda a avalia, segundo um agente: conferir). O CloudSEN12 usa a mesma métrica também em sombra, que é bem mais rara.
- **A preferência que existe está na anotação:** no CloudSEN12+ ([Aybar 2024](https://doi.org/10.1016/j.dib.2024.110852)), os anotadores otimizaram a F2, que pesa mais o que se deixa passar. As colunas do benchmark usam o BOA e não trazem essa escolha.
- **Por que importa:** o CloudSEN12 ([Aybar 2022](https://doi.org/10.1038/s41597-022-01878-2)) justifica o BOA como equilíbrio entre os dois
  erros, uma revisão recente indica BOA ou mIoU para classes desbalanceadas ([Anzalone 2024](https://doi.org/10.3390/app14072887)), e o avanço
  publicado em sombra é dado em BOA: +2,8% no CloudS2Mask ([Wright 2024](https://doi.org/10.1016/j.rse.2024.114122)), menos que o que
  uma constante rende aqui. São rótulos e modelos diferentes, então a comparação dá a escala; não diz que aquele ganho é falso.
- **Várias seeds em nuvem:** [Xia e Xia 2026](https://doi.org/10.1080/01431161.2026.2753684), em Landsat-8, não acham ganho sustentado de nenhum ajuste do decodificador dentro do conjunto (só o resumo lido).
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

### 1. Introdução (cerca de 850 palavras)
Função: o leitor entende que uma nota maior em sombra pode vir com uma máscara pior avaliada, e que isso tem um ponto de virada.

- P1: quem usa Sentinel-2 aplica nuvem e sombra como uma máscara só `[FONTE: Baetens 2019]`. A sombra é a parte difícil: tem 9,6% dos pixels do teste, contra 37,6% de nuvem `[AUTOR: E21]`, e os algoritmos avaliados
  no CloudSEN12 deixam muita dela de fora `[FONTE: Aybar 2022]`.
- P2: por isso o avanço em sombra é medido à parte, em BOA mediano, a métrica do benchmark `[FONTE: Aybar 2022; Wright 2024]`. O CloudSEN12 e o CloudS2Mask publicam também a coluna válido/inválido. As duas podem discordar: em Luo 2025, o
  CloudS2Mask publicado supera em sombra a mesma rede retreinada e fica atrás em céu limpo, e a série temporal dele é menos suave que a do modelo com nota de sombra menor `[FONTE: Luo 2025]`. Mas os treinos ali são diferentes, então não se sabe quanto vem da métrica.
- P3: dar o mesmo peso a uma classe rara e ao resto equivale a pôr um preço nos erros, que muda com a frequência da classe `[FONTE: Smits 2010; Tian 2020]`, e o ótimo passa a ser prever a rara a mais `[FONTE: Menon 2021; Reinke 2024]`.
  Métodos feitos para achar mais da classe rara seguem esse caminho `[FONTE: Salehi 2017; Chan 2019]`, e a área os usa: Luo 2025 pesa a perda pela raridade da sombra `[FONTE: Luo 2025]`.
- P4: portanto, isolamos uma mudança só, uma constante no escore de sombra, e medimos as duas notas ao longo dela. Não encontramos quem fizesse isso. Contribuição: a troca e a receita, a explicação pelo preço de cada patch, o preço a partir do
  qual compensa, e as contagens por patch abertas.

### 2. Dados e protocolo (cerca de 900 palavras)
Função: mostrar que a comparação é justa e reprodutível. **Tabela 1:** os dois conjuntos, com patches, regiões, fração de nuvem, sombra e céu limpo, e as versões do OmniCloudMask.

- P1: CloudSEN12+ p509 de alta qualidade (8.490 / 535 / 975 patches; 195 ROIs no teste). Divisão por ROI auditada, sem vazamento. Recorte de 509 corrigido `[AUTOR: E02, E05]`. É onde o efeito foi achado, então vale como exploratório.
- P2: KappaSet como conjunto externo: 9.237 blocos, 1.077 produtos, sem os 2 produtos repetidos `[AUTOR: E14]`. Serve de confirmação só para a queda da máscara, prevista antes de rodar `[AUTOR: E22]`.
- P3: modelos publicados: OmniCloudMask 1.0 a 4.0, comparados entre si e nunca com os nossos `[AUTOR: E06, E16, D20]`.
- P4: redes treinadas aqui: regnety_004 e convnextv2_nano em U-Net, o ensemble das duas (OCM) e Swin-T + UPerNet; 13 bandas L1C; 30 épocas, LR buscado por rede na validação, 5 seeds; entropia cruzada e, como segundo treino, Focal Tversky
  com peso 0,7 no falso negativo, 0,3 no falso positivo e expoente 0,75 `[AUTOR: E03, E04, E07, E11]` `[FONTE: Abraham 2019; Salehi 2017]`. O resto do protocolo vai para o material complementar.

### 3. Avaliação (cerca de 1.000 palavras)
Função: definir cada medida e teste antes dos resultados.

- P1: BOA por patch e a mediana, nas colunas do CloudSEN12: nuvem, sombra e válido/inválido. Patches sem a classe ficam de fora, como no código do CloudSEN12 `[FONTE: github.com/cloudsen12/figures]`; outras três formas no material
  complementar `[AUTOR: E20]`.
- P2: a constante e as duas regras para escolhê-la, sempre na validação: (a) maior nota de sombra; (b) maior nota de sombra com a máscara perdendo no máximo 0,5 ponto. O que se mede com elas: as duas colunas, precisão, F1, pixel limpo
  retirado, contaminação deixada e área prevista sobre a anotada `[AUTOR: E13, E22, E26]`.
- P3: o preço de um patch. A mudança do BOA da máscara num patch é 50 × (contaminado recuperado ÷ contaminado − limpo perdido ÷ limpo). Portanto ela cai quando o limpo perdido por contaminado recuperado passa da razão entre limpo e contaminado do
  patch. A mesma conta com os pixels somados dá o preço da coluna inteira `[FONTE: Smits 2010]` `[AUTOR: E26]`.
- P4: o custo da máscara: pixel limpo retirado mais k vezes a contaminação deixada, com k declarado `[FONTE: Drummond e Holte 2006; Vickers e Elkin 2006]` `[AUTOR: E23]`.
- P5: incerteza: bootstrap de ROIs e seeds; teste por troca dentro da ROI, com Holm em cada tabela. Há diferença quando o intervalo exclui 0 e o p corrigido fica abaixo de 0,05. Para a constante limitada, um segundo intervalo refaz também a
  escolha na validação `[AUTOR: E12, E18, E26]`.

### 4. Resultados (cerca de 2.200 palavras)
Função: mostrar a troca, explicar de onde vem e dizer quando compensa. **Tabela 2:** 12 linhas (8 modelos e as 4 redes no KappaSet), com as duas notas, precisão e F1 de sombra, pixel limpo retirado e contaminação deixada, sem constante e com as duas.

- P1: a mesma constante pode subir uma coluna e derrubar a outra. Com a de maior nota de sombra, no OCM a sombra vai de 89,8 para 93,5 e a máscara de 91,5 para 90,5. Nos oito modelos, sombra +3,5 a +4,5 e máscara −1,0 a −2,7; no KappaSet, +0,9 a +1,7
  e −2,5 a −3,4 `[AUTOR: E18, E22]`. Figura 1: [`fig1.pdf`](figuras/fig1.pdf). Precisão e F1 ao longo da constante no complementar ([`figs1.pdf`](figuras/figs1.pdf)).
- P2: mas a troca não é igual no caminho todo. Com a perda limitada a 0,5 na validação, a sombra ganha 1,7 a 2,7 no teste, de 39% a 65% do ganho máximo, e a mediana da máscara muda de −0,31 a +0,02, sem diferença distinguível. A média dos patches cai 0,3 a 0,7 e os pixels somados não perdem: dizer as três. O resto do ganho custa quase
  toda a queda. No KappaSet o limite não se transfere: a máscara ainda cai 0,5 a 1,0. Escolhido lá mesmo, em uma metade, ele vale na outra: −0,44 a −0,46, com sombra +0,7 a +1,1 `[AUTOR: E26, E28]`. Figura 2a e b: [`fig2.pdf`](figuras/fig2.pdf).
- P3: e isso não é artifício da constante. A Focal Tversky, treinada para achar mais da classe rara, sobe a sombra em 1,7 a 2,7 e baixa a máscara em 0,6 a 1,2 nas quatro redes, com 30 épocas. Para a mesma nota de sombra, ela perde 0,8 a 1,1 de máscara a mais
  que uma constante em três redes; no Swin a diferença não se distingue de 0. Essa segunda leitura é exploratória. Com 60 épocas e uma seed, os sinais se repetem com intervalos mais largos `[AUTOR: E11, E19, E26]`. Figura 2a.
- P4: a máscara perde onde há pouco céu limpo, porque ali um pixel limpo vale mais. A constante gasta 1,3 a 1,9 pixel limpo por contaminado; 62% a 72% dos patches têm razão menor que essa. A mudança mediana vai de −5 a −9 pontos nos patches com até 10% de céu limpo a
  cerca de +1 acima de 75%, e sobe de faixa em faixa nos oito modelos. Com os pixels somados a queda é de só 0,2 a 0,7, e no OCM ela não se distingue de 0. Tudo isso é no CloudSEN12+; no KappaSet a faixa de até 10% cai menos que a seguinte, fora da ordem `[AUTOR: E26]`. Figura 2c.
- P5: em cenas reais, as notas se separam em 56% dos 608 patches que têm as duas (média dos oito modelos), sobem juntas em 32% e caem juntas em 12,5% `[AUTOR: E24]`. Figura 3: [`fig3.pdf`](figuras/fig3.pdf); as mesmas cenas com o OmniCloudMask 4.0 no
  complementar ([`figs2.pdf`](figuras/figs2.pdf)). A discordância não vem só das bordas do rótulo: sem 20 m de cada lado ela continua nos oito modelos `[AUTOR: E25]` ([`figs3.pdf`](figuras/figs3.pdf), complementar).
- P6: se compensa, depende do preço. No CloudSEN12+, a constante de maior nota de sombra ganha de não somar nada a partir de 1,3 a 1,9 pixel limpo por contaminado e é a melhor entre 2,1 e 3,5; no KappaSet, a partir de 0,9 a 1,2 e entre 1,2 e 1,7. A máscara
  passa a retirar de 4,5% a 6,7% para 7,0% a 10,0% do que é limpo, e deixa passar 1,6 a 2,3 pontos a menos de contaminação `[AUTOR: E22, E23]`. Figura 4: [`fig4.pdf`](figuras/fig4.pdf). O preço tracejado é o dos pixels somados.
- P7: e por que a nota de sombra empurra para tão longe? Porque ela cobra pouco pela sombra falsa, tanto menos quanto mais rara a sombra. A melhor constante cai da classe rara para a comum, em sombra e em nuvem; a exceção é a regnety no KappaSet, cujo intervalo inclui 0. A
  raridade dá a direção, não o tamanho `[AUTOR: E16, E18, E22]`. Figura S6: [`figs6.pdf`](figuras/figs6.pdf). Mais da metade dos pixels que viram sombra (51% a 55%, no CloudSEN12+) já tinha saído como nuvem, e na máscara não muda nada `[AUTOR: E23]`.
- P8: e o que a máscara ganha com isso? O mesmo que ganharia sendo alargada. Com o céu limpo que 20 m de dilatação tiram, a constante deixa a mesma contaminação, com diferenças de −0,05 a +0,18; só na convnext o intervalo exclui 0, a favor da dilatação. A constante de
  maior nota de sombra corresponde a 23 a 30 m de dilatação (leitura feita depois, sem previsão). As duas juntas custam um pouco menos que só dilatar, 1,0% a 2,2% com preço 2 e 1,8% a 3,4% com preço 3. E numa máscara já dilatada a constante ainda baixa a nota, mais do que antes `[AUTOR: E27]`.
  Figura 5: [`fig5.pdf`](figuras/fig5.pdf).
- P9: por fim, qual coluna acerta quando a máscara é usada? Numa imagem sem nuvem feita com 5 datas, a constante de maior nota de sombra afasta o resultado da referência nos oito modelos, +0,07 a +0,13 ponto de reflectância, porque o que se perde de data limpa (+0,18 a +0,25) pesa mais que a contaminação evitada
  (−0,10 a −0,14). A limitada não muda de forma sustentada `[AUTOR: E29]`. Figura 6a: [`fig6.pdf`](figuras/fig6.pdf).
- P10: mas isso depende de quantas datas limpas há, e aqui a leitura é exploratória. Onde o pixel tem uma só, a constante aproxima a imagem da referência; com três ou mais, a mediana já descarta a contaminação, e a constante só tira data boa. Por região, a nota da máscara vai para o mesmo lado que a imagem
  em 81% a 87% dos casos, e a de sombra em 26% a 39% `[AUTOR: E29]`. Figura 6b e c.
- Material complementar: modelos na mesma revocação, com a vantagem do OCM sobre o Swin sumindo ([`figs4.pdf`](figuras/figs4.pdf)); quanto um ganho de precisão vale em cada forma de somar o BOA ([`figs5.pdf`](figuras/figs5.pdf)): 3,3 pontos de precisão valem 0,22 no BOA de
  todos os pixels e +0,04 [−0,66; 0,59] no mediano; parte legítima do ganho (E22); limites de 0,25 e 1,0 (E26); a eficácia de Tang 2024 com as mesmas constantes (E30); perda da máscara pelo número de lugares que escolhem (E28); dobro de épocas (E19); formas de contar (E20); custo das redes (E21); inversão por seed, cauda e R-G-NIR (E06, E09, E12, E14).
  Legendas em [`legendas.md`](figuras/legendas.md).

### 5. Discussão (cerca de 1.100 palavras)
- P1: a receita para quem usa: somar uma constante escolhida na validação com um limite para a perda da máscara. No CloudSEN12+ ela não mudou a mediana da máscara de forma distinguível e custou 0,3 a 0,7 na média dos patches. O limite precisa ser escolhido nos dados de quem usa, porque não se transferiu
  para o KappaSet, mas valeu quando escolhido lá. O preço disso são centenas de lugares anotados; com 25 a 100, não é melhor em média que a constante trazida em duas das quatro redes `[AUTOR: E26, E28]`. Quem sabe o seu preço escolhe a de menor custo; ln k não é a regra ótima para uma constante só na sombra `[AUTOR: E23, E32]`.
  Quem só usa a máscara junta pode dilatá-la com o mesmo resultado, e somar as duas a partir de k = 2 dá um ganho pequeno `[AUTOR: E27]`.
- P2: o que relatar, em um quadro `[SUGESTÃO DE IA]`: as três colunas; precisão e revocação de sombra; área prevista sobre a anotada; como o ponto de operação foi escolhido; a forma de contar patches sem a classe; seeds.
- P3: quando ir além do limite: no CloudSEN12+, com k = 2 a constante de maior nota de sombra custa no máximo 2,6% mais que o possível, e não somar nada, 4% a 8%. No KappaSet, 0,6% a 3,7% com k = 2 e 5,7% a 11,9% com k = 3 `[AUTOR: E23]`. Preferir perder observação limpa a deixar
  contaminação é comum `[FONTE: Tarrio 2020]`, e os anotadores do CloudSEN12+ também pesaram mais a omissão, com a F2 `[FONTE: Aybar 2024]`. As colunas do benchmark não trazem essa escolha.
- P4: limites que pesam:
  - um conjunto de treino e um externo, com rótulos de protocolos diferentes; o KappaSet tem 7% de sombra e cerca de 62% de pixels contaminados;
  - os preços são os desta amostra. Os patches do CloudSEN12+ foram escolhidos por cobertura de nuvem, então 1,1 não é a prevalência de uso. Em nuvem a proporção real nem é fixa `[FONTE: Xiao 2024]`;
  - a queda depende de dar o mesmo peso a cada patch. É assim que o benchmark lê a coluna, mas quem soma pixels vê uma queda pequena;
  - a máscara é julgada pela mesma métrica que o artigo discute, por isso relatamos também pixel limpo e contaminação;
  - um preço por pixel ignora a revisita: um pixel limpo perdido custa pouco na seca e muito em região sempre nublada. Medimos o efeito numa composição de 5 datas (E29), não numa série temporal;
  - na composição, a referência decide parte do resultado: com a máscara do anotador alargada em 20 m, a constante maior ainda sobe a distância nos oito, mas o intervalo só exclui 0 em dois. E poucas regiões pesam muito: sem as 10 que mais mudam, a alta cai para 0,02 a 0,07 `[AUTOR: E29]`;
  - a borda do rótulo é ambígua: metade dos pontos que a nota de sombra ganha está a até 20 m dela, em parte porque sem as bordas a nota já começa mais alta `[AUTOR: E25]`;
  - a comparação com a Focal Tversky usa um ajuste dela e 30 épocas;
  - os oito modelos não são independentes: três redes, a junção de duas delas e quatro versões de uma família;
  - o empate com a dilatação é no total de pixels, não no lugar deles;
  - a dilatação só foi medida no CloudSEN12+, com um disco e a máscara inteira; produtos em uso dilatam nuvem e sombra com margens diferentes.
- Os demais limites vão para o material complementar: 5 seeds com divisão e busca de LR fixas (Bouthillier 2021), sobreposição com dados sem índice público (E17), nuvem fina e espessa somadas, revocação exata lida com os rótulos do teste.

### 6. Conclusão (cerca de 300 palavras)
- P1: a contribuição em uma frase, a receita, os números que a sustentam e o quadro do que relatar.

---

## 4. Objeções mais fortes

**"Isso já se sabe: limiar troca precisão por revocação, e acurácia balanceada engana com classe rara."**

Resposta: o princípio, sim, e o artigo cita quem mostrou (Menon 2021, Tian 2020, Chan 2019, Bice 2021, Reinke 2024, Choi 2026). O que não encontramos é a medida: quanto a nota de sombra sobe antes de a da máscara cair, em que patches ela cai e
a que preço compensa, em modelos publicados e em outro conjunto.

**"Ninguém escolheria a constante do extremo."** O extremo é o ponto que a coluna de sombra premia, por isso ele é mostrado. Mas o centro é o caminho até ele, e uma perda usada na área já anda nesse caminho.

**"A queda é um efeito da mediana dos patches."** É, em boa parte, e o artigo mostra as quatro formas de somar. A mediana é a leitura do próprio benchmark. Com os pixels somados a queda é de 0,2 a 0,7, e no OCM não se distingue de 0.

**"Por que não só dilatar a máscara?"** Para a máscara junta, a constante só na sombra equivale à dilatação, e o artigo diz (E27, E32). Melhor que as duas é a constante em nuvem e sombra juntas, com preço 3 nos dois conjuntos e com preço 2 no KappaSet (E32). Isso reforça o ponto: 3,5 a 4,5 pontos a mais na coluna de sombra dão à máscara o que uma borda de 23 a 30 m já daria. A constante continua útil para quem precisa da classe sombra.

**"Vocês usam a mesma métrica que criticam."** De propósito. O argumento é que duas colunas da mesma tabela discordam, sem dizer que uma está certa. Precisão, F1, pixel limpo e contaminação são relatados ao lado.

**"O F1 da máscara quase não muda, então não há problema."** A máscara não fica pior em tudo. O problema é uma nota de sombra 4 pontos maior ser lida como avanço quando cerca de metade dela custa pouco e a outra metade é uma escolha de preço.

**"Já existe métrica que desconta a frequência da classe; por que não usá-la?"** Calculamos a eficácia de Tang 2024. Ela não premia a constante: cai 2,0 a 3,3 onde a acurácia balanceada dos mesmos pixels sobe 4,9 a 6,2 (E30, exploratório). Isso reforça o ponto, mas não a torna a certa: ela também embute um peso entre os erros, e o benchmark usa a outra.

**"Para mim, perder sombra é muito pior."** Então a constante maior compensa, e o artigo diz a partir de quando em cada conjunto. O que ele pede é que esse preço seja declarado.

**"E na prática, faz diferença?"** Faz, e contra a nota de sombra. Numa imagem sem nuvem de 5 datas, a constante que ela premia afasta o resultado da referência nos oito modelos (E29). O tamanho é modesto, 8% a 15% da distância, e o artigo diz de que ele depende.

**"A distância pune céu limpo perdido, como a nota da máscara: é circular."** Em parte, e o artigo diz. As duas partilham a premissa de que perder data limpa é ruim. Mas a distância pesa cada erro pelo que ele muda na reflectância, e poderia ter dado o contrário: onde há uma só data limpa, deu.

**"Smits já mostrou isso em 2010."** Mostrou o princípio, para testes médicos, e o artigo parte dele. Aqui ele vira o preço de cada patch e explica onde a máscara perde.

**"A troca está toda na borda, onde o rótulo é duvidoso."** Não está. Sem 20 m de cada lado das bordas, a discordância se sustenta nos oito modelos, e a queda da máscara não se distingue da original (E25).

**"Só vale para os seus modelos."** O OmniCloudMask 1.0 a 4.0 cobre modelos de terceiros, e o KappaSet, outro conjunto (E16, E22, E26).

**"O efeito vem da sua forma de contar patches."** A forma é a do código do CloudSEN12. A queda da máscara aparece nas quatro formas, nos dois conjuntos. O ganho em sombra no KappaSet depende da forma: em duas ele vira perda, sustentada em 3 das 4 redes (E20, E22).

**"Então o BOA está errado?"** Não. Ele responde a uma pergunta em que perder sombra custa cerca de 7 vezes mais no patch mediano, e 9,4 com os pixels somados. O problema é não dizer isso.

**"Estão subtreinados."** Com 60 épocas, o ganho com a constante no OCM vai de +3,74 para +3,50 (E19), e a máscara ainda cai 0,7 a 1,9 nas quatro redes, com uma seed (E33).

**"O OCM de vocês não é o OmniCloudMask atual."** Certo. O artigo chama o nosso de "OCM (redes da 1.0), treinado aqui" e não o compara com as versões publicadas.

---

## 5. Verificações de IA

- **Contribuição principal:** comparação de modelos com foco em avaliação. Com isso, agora sabemos quanto a nota de sombra sobe antes de a da máscara cair, em que patches ela cai, a partir de que preço compensa, que para a máscara o ganho vale uma borda fixa e que, ao compor imagens, a coluna da máscara é que acerta.
- **O que continua válido com novos modelos:** o protocolo de relato, a análise de ponto de operação e as contagens por patch abertas, que servem para reavaliar qualquer modelo novo.
- **Riscos de evidência:**
  - separação de dados: OK (por ROI, auditada);
  - uso do teste: OK (constantes escolhidas só na validação); a revocação exata e o par da Focal Tversky com a constante usam os rótulos do teste, só para comparar, e isso precisa ser dito. O limite de 0,5 foi fixado depois de ver mudanças sem intervalo nos dois conjuntos (E26), então não é um teste cego;
  - comparação justa: OK (mesmo protocolo, LR buscado por rede e por perda);
  - métrica: OK (BOA, F1, IoU, cauda, concordância em E12);
  - variação: OK (5 seeds, nos intervalos de E12, E13, E14 e E18; Holm e equivalência em E18); 5 seeds ainda subestimam a variação;
  - causa do ganho: OK para a constante; a comparação entre perdas depende do orçamento (E19);
  - generalização: a queda da máscara vale nos dois conjuntos e em todas as formas de contar (E22); o ganho em sombra no KappaSet depende da forma (E14, E20); os valores absolutos não são comparáveis entre os conjuntos;
  - reprodução: OK se o repositório e as contagens forem publicados;
  - limitação L1: os modelos R-G-NIR treinaram com o recorte antigo, por isso ficam no material complementar.

---

## 6. Veículo e condições de publicação

**Decisão: IEEE JSTARS,** reavaliada em 31/12/2026 com cinco agentes de IA. Comparação completa em [avaliacao-revista-artigo-1.md](avaliacao-revista-artigo-1.md). Motivos, em ordem de peso:
1. **Encaixe.** Publica artigos só de avaliação, sem rede nova: achamos 10 entre 2022 e 2026, como [Gong 2026](https://doi.org/10.1109/jstars.2026.3740972), que mede uma troca com 8 seeds. Nenhum é de máscara de nuvem.
2. **Custo.** Está na lista de títulos do acordo CAPES–IEEE de dezembro de 2026, que paga a taxa (US$ 1.800) de artigos aceitos até 30/10/2027 com autor correspondente de instituição participante. `[A VERIFICAR: se a instituição do autor está na lista]`
3. **Espaço.** O argumento não cabe nas 5 páginas do GRSL, e o JSTARS não informa limite.

**Plano B: International Journal of Remote Sensing,** que publicou em 2026 Cal e Tiscornia e Xia e Xia. `[A VERIFICAR: publicar por assinatura, sem taxa]`

| Alternativa | Por que não agora |
|---|---|
| Remote Sensing (MDPI) | Bom encaixe, mas CHF 2.700, e não encontrei acordo da CAPES que a cubra |
| Science of Remote Sensing | Publicou Tarrio 2020 e Luo 2025, mas é de acesso aberto pago, e o acordo CAPES–Elsevier cobre só revistas híbridas |
| Remote Sensing of Environment | Risco alto sem um teste de uso |
| IEEE GRSL | Máximo de 5 páginas |
| IEEE TGRS | Coberto pelo acordo, mas espera contribuição de método, e aqui a contribuição é de avaliação `[SUGESTÃO DE IA]` |

| Critério | Situação | O que fazer |
|---|---|---|
| Encaixe | OK, a confirmar com o orientador | O JSTARS publica avaliação sem rede nova, mas pede trabalho aplicado: abrir pela decisão de quem usa a máscara |
| Contribuição | Pendente | Buscas em 25, 28, 29 e 30/12/2026, sem trabalho igual; Luo 2025 é o mais próximo; ele, Tang 2024 e Xiao 2024 foram lidos inteiros. O artigo do ISPRS Journal é fechado e fica como risco declarado. Falta ouvir o orientador |
| Evidência | OK | Números feitos, com intervalos, testes, conjunto externo, formas de contar, curva de custo, cenas reais, bordas do rótulo, a troca ao longo da constante, a dilatação, a escolha local do limite, o teste de uso e outra métrica (E16 a E30) |
| Viabilidade | OK | Nada obrigatório exige treino novo |
| Ética e direitos | OK para publicar | CloudSEN12+ CC BY; KappaSet CC BY 4.0. Pesos do OmniCloudMask conferidos em 28/12/2026: 2.0 a 4.0 MIT, 1.0 CC BY-NC 4.0. O artigo publica contagens, números e, nas figuras 3 e S2, três imagens com os mapas; as imagens pedem o crédito ao CloudSEN12+ e ao Copernicus. Nenhuma licença impede. **Se os nossos pesos forem abertos, tratar como não comerciais:** o convnextv2_nano pré-treinado que usamos é CC BY-NC 4.0, o mesmo motivo que os autores dão para a 1.0. PixBox: conferir só se entrar |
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
- crítica do roteiro por agentes, três vezes, a última com a avaliação das revistas, e as contas de E22, E23, E26 a E30;
- este roteiro.

---

## 7. Antes de escrever (ordem)

1. Mostrar a frase da contribuição ao orientador e confirmar o veículo e o acordo CAPES–IEEE.
2. Ler o artigo do ISPRS Journal e Aybar 2023, se forem obtidos (de Aybar 2023, só o resumo foi lido). Foody 2023, Tang 2024 e Xiao 2024: lidos em 31/12.
3. Revisar o rascunho em [artigo-1/](artigo-1/README.md), preencher o que está entre colchetes e ler as fontes listadas lá.

---

## 8. Artigo 2 (dissertação): bandas e foundation models

- **Experimento `rgb`:** OCM, Swin e DINOv3 ViT-L/16 de satélite em B04, B03 e B02 (pronto para treinar, D22). O DINOv3 foi publicado no TMLR em 04/2026 `[A VERIFICAR: referência final]`. Um trabalho do CVPRW 2026 relata que a versão de satélite não alcança a versão web no GEO-Bench `[A VERIFICAR: ler o original]`, por isso vale testar a versão web também `[SUGESTÃO DE IA]`.
  **Alerta (23/12/2026):** no CloudSEN12 do GEO-Bench-2, o DINOv3 ViT-L SAT fica em ~0,61 de Jaccard e o DINOv3 ConvNeXt-L web em ~0,70 (lidos no gráfico). O ConvNeXt-L web entrou no experimento (decisão do autor, 23/12/2026).
- **Fase 3:** DOFA congelado, 286 combinações de três bandas, classificador linear e kNN, reflectância × embedding, LOBO.
- **Fase 4:** retreinar as combinações vencedoras com o protocolo da Fase 2. A perda sai do artigo 1: entropia cruzada como principal, com F1 reportado.

---

## Fontes
- Tang, L. et al. (2024). Bolstering performance evaluation of image segmentation models with efficacy metrics in the absence of a gold standard. IEEE TGRS 62. https://doi.org/10.1109/tgrs.2024.3446950 (lido na íntegra)
- Xiao, Y. et al. (2024). The illusion of success: test set disproportion causes inflated accuracy in remote sensing mapping research. JAG 135, 104256. https://doi.org/10.1016/j.jag.2024.104256 (lido na íntegra)
- Golgiyaz, S. (2026). Evaluation metrics under class imbalance in machine learning: a methodological analysis. Machine Learning: Science and Technology 7(6), 065013. https://doi.org/10.1088/2632-2153/aeb9a4 (só o resumo)
- Gong, S.-H. et al. (2026). Multilooking trade-offs in deep-learning SAR ship detection. IEEE JSTARS 19. https://doi.org/10.1109/jstars.2026.3740972 (só o resumo)
- Smits, N. (2010). A note on Youden's J and its cost ratio. BMC Medical Research Methodology 10, 89. https://doi.org/10.1186/1471-2288-10-89 (lido na íntegra)
- Tarrio, K. et al. (2020). Comparison of cloud detection algorithms for Sentinel-2 imagery. Science of Remote Sensing 2, 100010. https://doi.org/10.1016/j.srs.2020.100010 (tabelas 2 e 3 conferidas na cópia da NASA; o resto, por resumo automático)
- Luo, D. et al. (2025). A globally applicable deep learning model for Sentinel-2 cloud and shadow detection. Science of Remote Sensing 12, 100278. https://doi.org/10.1016/j.srs.2025.100278 (lido na íntegra)
- Baetens, L.; Desjardins, C.; Hagolle, O. (2019). Validation of Copernicus Sentinel-2 cloud masks obtained from MAJA, Sen2Cor, and FMask processors. Remote Sensing 11(4), 433. https://doi.org/10.3390/rs11040433 (texto completo, por resumo automático)
- Pasquarella, V. J. et al. (2023). Comprehensive quality assessment of optical satellite imagery using weakly supervised video learning (Cloud Score+). CVPRW 2023, 2125–2135. https://doi.org/10.1109/cvprw59228.2023.00206 (só o resumo)
- Vickers, A. J.; Elkin, E. B. (2006). Decision curve analysis: a novel method for evaluating prediction models. Medical Decision Making 26(6), 565–574. https://doi.org/10.1177/0272989x06295361 (só o resumo)
- Zekoll, V. et al. (2021). Comparison of masking algorithms for Sentinel-2 imagery. Remote Sensing 13(1), 137. https://doi.org/10.3390/rs13010137 (só o resumo)
- Hughes, M. J.; Hayes, D. J. (2014). Automated detection of cloud and cloud shadow in single-date Landsat imagery using neural networks and spatial post-processing. Remote Sensing 6(6), 4907–4926. https://doi.org/10.3390/rs6064907 (lido em trecho)
- Xia, L.; Xia, X. (2026). Revisiting decoder-side improvements in Landsat-8 cloud detection. International Journal of Remote Sensing. https://doi.org/10.1080/01431161.2026.2753684 (só o resumo)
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
