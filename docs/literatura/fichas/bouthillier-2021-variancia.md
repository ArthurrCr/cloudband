# Bouthillier et al. (2021): variância em benchmarks

**Referência:** Bouthillier, X. et al. (2021). Accounting for variance in machine learning benchmarks. MLSys 2021.
https://doi.org/10.48550/arXiv.2103.03098, a versão lida.

**Corpo do artigo lido em 28/12/2026; os apêndices, não.** Ficha escrita com assistência de IA (Claude).

## Pergunta
Que fontes de variação mudam o resultado de um modelo, e como concluir que um é melhor que outro?

## Método
- Cinco tarefas de imagem, texto e bioquímica, com cada fonte de variação sorteada em separado: divisão dos dados, pesos iniciais, ordem, busca de
  hiperparâmetros.
- Simulação de três critérios de decisão: um treino, média de vários treinos e a probabilidade de um superar o outro.

## Resultados
- A divisão dos dados é a maior fonte de variação. Os pesos iniciais respondem por menos da metade dela.
- A variação é da ordem dos ganhos que se publicam.
- Com um treino por modelo, o critério erra em cerca de 10% dos casos sem diferença e deixa passar cerca de 75% das diferenças reais.
- Repetir só com pesos iniciais diferentes melhora pouco a estimativa.

## Recomendações
Sortear o máximo de fontes, usar várias divisões dos dados e levar a variação em conta na conclusão.

## Limites
- Não trata de modelos já prontos: ali, só o teste varia.
- Não trata a fundo da comparação de muitos modelos.

## O que muda no projeto
- Apoia o bootstrap que reamostra ROIs **e** seeds (E12, E18), e reamostrar só ROIs nas versões publicadas.
- **Uma limitação a declarar:** aqui a divisão dos dados é fixa, a do CloudSEN12+, e cada rede teve uma busca de LR só. As 5 seeds medem uma parte
  da variação entre treinos.
