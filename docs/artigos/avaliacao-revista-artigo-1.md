# Em que revista publicar o artigo 1

Avaliação de 31/12/2026, feita por cinco agentes de IA: três leram o que cada revista publica, dois agiram como revisores. Claude conferiu depois os pontos que decidem. As chances de aceite são **palpite dos agentes, não dado**: nenhuma das revistas publica taxa de aceite nas páginas que abrimos.

**Decisão:** manter o IEEE JSTARS. Plano B: International Journal of Remote Sensing (IJRS), no lugar do Remote Sensing (MDPI).

## Por que o JSTARS

- **Publica artigos só de avaliação.** Achamos 10 entre 2022 e 2026 (contagem mínima, não censo). Quatro foram conferidos pelo resumo:
  - [Gong 2026](https://doi.org/10.1109/jstars.2026.3740972): uma troca em detecção de navios, com 8 seeds e comparação na mesma revocação. É o modelo de estrutura mais próximo;
  - [Klotz 2025](https://doi.org/10.1109/jstars.2025.3624789): analisa dez métricas de explicação e termina em recomendações;
  - [Duro Fernández 2026](https://doi.org/10.1109/jstars.2026.3726831): auditoria de quatro modelos de fundação, em que duas ordenações discordam;
  - [Sharifi 2026](https://doi.org/10.1109/jstars.2026.3763021): exame dos protocolos de avaliação em inundação.
- **Nenhum desses é de máscara de nuvem.** O precedente é do tipo de artigo, não do tema.
- **Sem taxa, se a instituição participar.** O JSTARS está na [lista de títulos do acordo CAPES–IEEE](https://open.ieee.org/wp-content/uploads/IEEE-Title-List-December-2026-CAPES.pdf) de dezembro de 2026, sem ressalva. O [acordo](https://open.ieee.org/partners/capes-transformative-agreement/) vale para artigos aceitos até 30/10/2027, com autor correspondente de instituição participante. A lista de instituições está na mesma página. `[A VERIFICAR: instituição do autor]`
- Fator de impacto 6,3, Q1, na mesma lista.

## As outras

| Revista | Encaixe | O que pesa |
|---|---|---|
| **IJRS** | Bom; plano B | Publicou em 2026 os dois artigos mais próximos sem rede nova: [Cal e Tiscornia](https://doi.org/10.1080/01431161.2026.2747320) e [Xia e Xia](https://doi.org/10.1080/01431161.2026.2753684). Risco: "mais um estudo de limiar no CloudSEN12". Não achamos acordo da CAPES com a editora; publicar por assinatura, sem taxa, `[A VERIFICAR]` |
| Remote Sensing (MDPI) | Bom | Longo histórico em máscara de nuvem, mas CHF 2.700 e sem acordo encontrado |
| Science of Remote Sensing | Bom no tema | Publicou Tarrio 2020 e Luo 2025, mas é de acesso aberto pago, e o acordo CAPES–Elsevier cobre só revistas híbridas |
| Remote Sensing of Environment | Arriscado | Publica avaliação (CMIX), mas a falta de um teste de uso pesaria mais |
| IEEE TGRS | Arriscado | Pede avanço de método; cobra por página acima de 10 |
| IEEE GRSL | Ruim | Máximo de 5 páginas |

## Chance de aceite no JSTARS, depois de revisão (palpite)

| Situação | Revisor de métricas | Revisor de sensoriamento remoto |
|---|---|---|
| Como estava o roteiro | 40–55% | 45–60% |
| Com o texto corrigido | 55–70% | 52–66% |
| Com um teste de uso | não estimou | 58–72% |
| Com texto, uso, superfícies e dilatação no KappaSet | não estimou | 65–78% |

Os dois dariam "revisão grande". Ninguém achou trabalho que mostre uma só mudança movendo duas colunas do mesmo benchmark em sentidos opostos.

## O que eles acharam e procede

1. **A constante limitada não é de graça em toda conta.** Pela mediana, a máscara não muda de forma distinguível. Pela média dos patches, ela cai 0,29 a 0,67 nos oito modelos, sempre com intervalo abaixo de 0; com os pixels somados, fica igual ou sobe até 0,09. O dado já estava em `trade-off-ways.csv`, mas o plano e o registro não diziam. **Corrigido no plano e em E26.**
2. **A coluna da máscara pune qualquer máscara cautelosa.** Nas quatro redes daqui, uma dilatação que tira o mesmo céu limpo baixa a nota da máscara em 0,96 a 1,74; a constante, em 1,03 a 1,71. Conta por interpolação entre raios, sem intervalo.
3. **Quem já dilata muito aceita um preço maior.** Nas quatro redes, passar a dilatação de 40 m para 60 m custa 3,9 a 4,6 pixels limpos por contaminado; a constante de maior nota de sombra custa 1,3 a 1,9. Também sem intervalo.
4. **O empate com a dilatação é no total de pixels, não no lugar deles.** Mais da metade do céu limpo perdido com a constante está a mais de 50 m das bordas (E25).
5. **Trabalhos que faltava citar:** [Tang 2024](https://doi.org/10.1109/tgrs.2024.3446950) e [Xiao 2024](https://doi.org/10.1016/j.jag.2024.104256), sobre raridade da classe e notas em sensoriamento remoto, e [Golgiyaz 2026](https://doi.org/10.1088/2632-2153/aeb9a4), que liga o ótimo da acurácia balanceada à frequência da classe. Tang e Xiao foram lidos inteiros em 31/12/2026 e não tiram a contribuição: Xiao varia o teste com o mapa fixo, e Tang propõe outra métrica, que calculamos nos nossos modelos (E30). Golgiyaz, só o resumo.
6. **"Oito modelos" são menos independentes do que parecem:** três redes, a junção de duas delas e quatro versões de uma mesma família.

## O que falta, em ordem

| # | O quê | Por quê | Custo |
|---|---|---|---|
| 1 | Correções de texto (feitas no plano) e leitura de Tang e Xiao. Feitas em 31/12/2026 | Fecha a crítica mais grave e o "já se sabia" | Feito, sem GPU |
| 2 | **Escolher o limite no próprio KappaSet.** Feito em 31/12/2026 (E28): o conselho funciona em média, mas pede centenas de lugares anotados | O artigo aconselhava "confira o limite nos seus dados" sem ter testado | Feito, sem GPU |
| 3 | **Teste de uso com as 5 datas de cada região do teste.** Feito em 31/12/2026 (E29): a constante que sobe a nota de sombra afasta a imagem sem nuvem da feita com a máscara do anotador, nos 8 modelos | O JSTARS pede artigo aplicado; era o que mais aumentava a chance | Feito, sem treino |
| 4 | Resultado por superfície (água, floresta, cidade) | Cal e Tiscornia fazem | Falta o mapa de cobertura; por patch, sem GPU |
| 5 | Dilatação no KappaSet | Diz se o empate vale fora do CloudSEN12+ | Inferência |

Os itens 1 a 3 já foram feitos. Os itens 4 e 5 podem esperar os revisores.

## O que não foi conferido

- Nenhum artigo do JSTARS foi aberto no PDF final; os exemplos foram lidos por resumo ou preprint.
- Tempo de revisão e taxa de aceite: sem número oficial.
- Regras e custo do IJRS: as páginas da editora não abriram.
