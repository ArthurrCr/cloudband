# Xiao et al. (2024): a proporção de classes do teste infla a acurácia

**Referência:** Xiao, Y. et al. (2024). The illusion of success: test set disproportion causes inflated accuracy in remote sensing mapping research.
International Journal of Applied Earth Observation and Geoinformation 135, 104256. https://doi.org/10.1016/j.jag.2024.104256. Aberto, CC BY-NC 4.0: só o link.

**Lido na íntegra em 31/12/2026.** Ficha escrita com assistência de IA (Claude).

## Pergunta
Quando o teste tem mais da classe de interesse do que o lugar mapeado, quanto as notas publicadas ficam altas demais?

## Método
- Mapa fixo, proporção do teste variando de 1:1 a 1:25, com 10 sorteios cada (XGBoost, morango e feijão-caupi, em imagem hiperespectral).
- Um caso real, plantações de chá: pontos ao acaso contra amostras tiradas do dado rotulado.
- Fórmulas para corrigir as notas pela proporção verdadeira, aplicadas a 42 mapas de 16 artigos.

## Resultados
- A acurácia do produtor (revocação) quase não muda. A do usuário (precisão) cai de 96,8 para 56,4 no morango e de 94,4 para 39,2 no feijão-caupi; o F1, de 95,1 para 70,4 e de 88,6 para 53,5.
- Chá: acurácia do usuário de 74,1 com pontos ao acaso e 96,1 com amostras do dado rotulado.
- Nos 42 mapas, a acurácia do usuário muda menos de 10% em 40,5% deles, 10% a 25% em 45,2% e mais de 25% em 14,3%.
- Na seção 4.2, dizem que em detecção de nuvem a proporção real é difícil de fixar, porque muda o tempo todo.

## O que não fazem
Não movem a decisão, não usam acurácia balanceada, não tratam de sombra, de redes profundas nem de várias seeds.

## O que muda no projeto
- **Não tira a contribuição: é o desenho inverso.** Lá o mapa é fixo e o teste varia; aqui o teste é fixo e varia a decisão.
- **Apoia um limite nosso.** Os patches do CloudSEN12+ foram escolhidos por cobertura de nuvem, então a precisão, o F1 e os preços do artigo são desta amostra, não os de uso.
