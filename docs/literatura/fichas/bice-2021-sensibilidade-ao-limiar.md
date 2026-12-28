# Bice et al. (2021): sensibilidade ao limiar

**Referência:** Bice, N. et al. (2021). A sensitivity analysis of probability maps in deep-learning-based anatomical segmentation.
Journal of Applied Clinical Medical Physics 22(8), 105–119. https://doi.org/10.1002/acm2.13331. [Cópia aqui](../pdf/bice-2021-sensibilidade-ao-limiar.pdf)

**Lido na íntegra em 28/12/2026.** Ficha escrita com assistência de IA (Claude).

## Pergunta
Quanto se perde ao cortar a probabilidade em 0,5? O limiar ótimo depende do tamanho da estrutura nos dados de treino?

## Método
- 10 estruturas de cabeça e pescoço em tomografia, uma U-Net 2D por estrutura, entropia cruzada.
- 124 pacientes no treino, 8 na validação e 5 no teste.
- Limiar escolhido pelo Dice 3D na validação, de 0 a 1 em passos de 0,01.
- "Proeminência": fração dos voxels de treino que são da estrutura.
- À parte, cérebro com entropia cruzada + Dice em várias proporções.

## Resultados
- Com 0,5 no lugar do ótimo, o Dice cai 13,5% na mediana, no teste.
- Errar o ótimo em 0,05 custa 11,8% de Dice (mediana). Em distância média de superfície e em Hausdorff, 5,7% e 6,4%.
- O limiar ótimo fica perto de 0,1 na maioria das estruturas e cresce com a proeminência: r = 0,92, p = 1,56 × 10⁻⁴, 10 pontos. O
  resumo chama a correlação de fraca, e o texto, de forte.
- Somar Dice à perda deixa o resultado menos sensível ao limiar.
- Dice e métricas de distância discordam sobre qual modelo é melhor. Os autores recomendam mais de uma métrica.

## Limites
- 10 estruturas, e no gráfico (Figura 16) o cérebro fica muito longe das outras nove. Boa parte da correlação parece vir dele (leitura
  nossa do gráfico).
- A proeminência muda junto com a forma e a dificuldade da estrutura.
- Um treino por estrutura; a validação cruzada só foi feita em duas.
- Não usa acurácia balanceada nem relata precisão e revocação.

## O que muda no projeto
- **É precedente do nosso resultado 2.** "O corte ótimo depende da raridade da classe" já foi mostrado em segmentação, com Dice. O artigo
  1 cita Bice e não apresenta isso como novo.
- **O que ainda é nosso:** a mesma rede e a mesma classe, em grupos de patches com raridade diferente; a nuvem como controle; o BOA; e o
  preço em precisão.
- **Ajuda a explicar** por que os escores da Focal Tversky quase não respondem à constante.
