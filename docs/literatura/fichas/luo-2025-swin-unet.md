# Luo et al. (2025): Swin-Unet para nuvem e sombra em Sentinel-2

**Referência:** Luo, D.; Zhang, H. K.; De Lemos, H.; Li, J.; Roy, D. P. (2025). A globally applicable deep learning model for Sentinel-2 cloud and shadow detection.
Science of Remote Sensing 12, 100278. https://doi.org/10.1016/j.srs.2025.100278.

**Lido na íntegra em 31/12/2026.** Ficha escrita com assistência de IA (Claude).

## Pergunta
Um Swin-Unet treinado com quase 20 mil recortes, com rótulos revistos à mão, dá uma máscara de nuvem e sombra pronta para usar no mundo todo?

## Método
- 13 bandas L1C, recortes de 512 × 512 a 20 m, três classes: nuvem (fina e espessa juntas), sombra e céu limpo.
- Entropia cruzada com peso pela proporção de cada classe, para dar mais influência à sombra (2,61% dos pixels de treino).
- Um modelo por configuração, sem várias seeds e sem intervalo.
- Teste: uma matriz de confusão só, com todos os pixels de 5.830 recortes de cinco fontes, entre elas 1.076 do KappaSet (escolhidos à mão entre 4.403) e 974 do teste do CloudSEN12+. Não há número por
  conjunto.
- Uso: 11.458 imagens de 78 tiles em 2023, sem rótulo. Mede a irregularidade da série de reflectância (TSI: menor é mais suave) e o número de observações limpas que sobram.
- Compara com Fmask 4.6 (nuvem e sombra dilatadas em 3 pixels), Sen2Cor e CloudS2Mask (CSM), mais redes retreinadas nos dados deles (CSM-R, LANA-R).

## Resultados (Tabela 3)

| Modelo | F1 nuvem | F1 sombra | F1 limpo | Revocação da sombra | Revocação do limpo |
|---|---|---|---|---|---|
| CSM, como publicado | 0,880 | **0,743** | 0,913 | 78,02 | 86,61 |
| CSM-R, mesma arquitetura, dados deles | 0,903 | 0,676 | 0,933 | 69,07 | 91,75 |
| Swin-Unet | 0,909 | 0,691 | **0,935** | 72,05 | 94,18 |

- Eles atribuem a vantagem do CSM em sombra ao treino dele, que segundo eles incluiu dados deste teste, e a erros de rótulo. Com o CSM retreinado, o Swin-Unet fica à frente nas três classes.
- Na série temporal, o CSM deixa menos observações limpas (44,70 contra 45,81) e uma série menos suave nas seis bandas (vermelho: 0,0426 contra 0,0362). No tile agrícola dado como exemplo a ordem se inverte em três das seis bandas; eles culpam a neve.

## Conta nossa, a partir da Tabela 3
Com as acurácias dos sete modelos dá para recuperar a fração de cada classe no teste (nuvem 38,2%, sombra 4,7%, limpo 57,1%; a tabela fecha com erro de até 0,0001) e, daí, as duas notas que o artigo não traz,
com todos os pixels somados. Tabela em [`luo-2025-table3-derived.csv`](../../results/luo-2025-table3-derived.csv):

| Modelo | BOA de sombra | BOA da máscara junta | Céu limpo retirado | Contaminação que passa |
|---|---|---|---|---|
| CSM | 88,2 | 91,3 | 13,4% | 4,1% |
| CSM-R | 83,7 | 92,6 | 8,3% | 6,6% |
| Swin-Unet | 85,1 | 92,2 | 5,8% | 9,7% |

De CSM-R para CSM, a nota de sombra sobe cerca de 4,5 e a da máscara cai 1,3. É a mesma direção que vemos com a constante, em números que nós não produzimos.

**Cuidado ao usar:** é reconstrução nossa, de números arredondados, sem intervalo. Os dois CSM diferem nos dados de treino, no ajuste e nas classes, e o publicado, segundo eles, viu parte do teste.
Então mostra que a discordância aparece em tabela publicada, e não a causa.

## Limites
- Não diz que as notas de sombra e de céu limpo possam discordar por causa da métrica; explica por vazamento e rótulo.
- Não relata a máscara junta (válido/inválido) nem trata do ponto de operação.
- O TSI não mede céu limpo perdido, como eles mesmos dizem.
- O texto se contradiz sobre os dados: numa frase da seção 3.2.4 dá a entender que treinou nos conjuntos de teste; o resto do artigo diz que não.

## O que muda no projeto
- **Correção:** a discordância do resumo (0,691 contra 0,743 em sombra) não é um precedente limpo. Ela some quando o CSM é retreinado sem os dados do teste. O plano a citava só pelo resumo.
- A frase da introdução passa a usar a comparação entre CSM e CSM-R, com as ressalvas acima, e a da série temporal.
- Serve de exemplo de que pesar a classe rara no treino é prática atual na área, ao lado da Focal Tversky.
- O par TSI mais número de observações limpas é um bom modelo para o teste de uso opcional do artigo 1.
- Apoia a comparação com a dilatação: o Fmask foi rodado com 3 pixels de margem.
