# Cal e Tiscornia (2026): limiares de Cloud Probability e Cloud Score+

**Referência:** Cal, A.; Tiscornia, G. (2026). Beyond the SCL: threshold optimisation of Cloud Probability and Cloud Score+ for cloud and
shadow masking in Sentinel-2 imagery using CloudSEN12. International Journal of Remote Sensing. https://doi.org/10.1080/01431161.2026.2747320

**Lido na íntegra em 28/12/2026**, na versão aberta (manuscrito original, antes da revisão). Ficha escrita com assistência de IA (Claude).

## Pergunta
Que limiar usar no Cloud Probability (CP) e no Cloud Score+ (cs e cs_cdf), e como eles se comparam à máscara SCL do Sentinel-2?

## Método
- 3.980 patches de alta qualidade do CloudSEN12, só com 25% a 65% de nuvem: 3.184 para escolher o limiar e 796 para testar. O manuscrito não
  diz se a divisão foi por região.
- Duas tarefas: só nuvem, e nuvem com sombra juntas. Nuvem fina conta como "não é nuvem".
- Limiar de 1 a 99, escolhido pelo IoU mediano por patch no treino.
- No teste: medianas de IoU, precisão, revocação, F1 e BOA; Friedman e Nemenyi sobre o IoU, com cada patch como amostra independente.

## Resultados (medianas no teste, %)

| Produto e tarefa | Limiar | Precisão | Revocação | F1 | IoU | BOA |
|---|---|---|---|---|---|---|
| cs_cdf, nuvem | 0,523 | 89,7 | 81,8 | 82,8 | 70,7 | 85,5 |
| cs, nuvem | 0,356 | 86,0 | 82,2 | 80,3 | 67,0 | 83,8 |
| CP, nuvem | 38,1 | 88,0 | 84,9 | 76,8 | 62,3 | 81,4 |
| SCL, nuvem | não tem | 99,4 | 52,9 | 62,7 | 45,7 | 73,5 |
| cs_cdf, nuvem e sombra | 0,76 | 91,0 | 95,7 | 90,1 | 82,0 | 87,0 |
| cs, nuvem e sombra | 0,538 | 92,6 | 93,6 | 87,3 | 77,5 | 85,2 |
| CP, nuvem e sombra | 10,2 | 72,5 | 89,5 | 73,4 | 57,9 | 66,1 |
| SCL, nuvem e sombra | não tem | 98,3 | 48,1 | 58,8 | 41,6 | 70,0 |

- O melhor limiar muda quando a sombra entra na classe.
- No CP, o limiar baixo mascara demais e derruba a precisão. Os autores sugerem ajuste manual conforme a aplicação.

## Limites
- A sombra nunca é avaliada sozinha.
- São produtos prontos: não compara redes, perdas nem seeds.
- Não discute raridade da classe nem o que o BOA premia. O BOA aparece só como uma das cinco métricas.
- Fora do estudo: patches sem nuvem, quase limpos e muito nublados.
- A equação 5 traz o BOA com TN/(TN + TP). Deve ser erro de digitação: o CloudSEN12 usa TN/(TN + FP).

**Os números acima são do manuscrito.** O resumo da versão publicada traz outros, próximos: 3.994 patches divididos por região, 804 no teste,
limiar de 0,764 e BOA de 87,8 para o cs_cdf em nuvem e sombra. No artigo, citar os da versão publicada.

## O que muda no projeto
- **A contribuição do artigo 1 continua de pé.** O trabalho escolhe limiares; não pergunta o que a métrica paga.
- **É precedente de "ajustar limiar no CloudSEN12"**, então o artigo 1 não pode apresentar isso como novo.
- **Serve de contraste:** eles escolhem pelo IoU, que pune o excesso; nós medimos o que acontece quando a escolha segue o BOA.
- **Leva a outro trabalho do mesmo autor, mais perto da nossa classe:** o CLOSDI (Cal, 2026,
  [revista](https://doi.org/10.1016/j.rsase.2026.101990), [preprint](https://eartharxiv.org/repository/view/11139/)), um
  índice com limiar para **sombra sozinha** no CloudSEN12. Também escolhe pelo IoU mediano. Consultado só por um resumo automático do preprint,
  que não encontrou discussão de raridade nem do comportamento do BOA. `[A VERIFICAR: ler a versão publicada]`
