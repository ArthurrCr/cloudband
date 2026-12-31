# Literatura

Artigos lidos na íntegra para o projeto. Cada um tem uma ficha de leitura; o PDF só fica aqui quando a licença permite
redistribuir, porque este repositório é público.

| Artigo | Ficha | PDF | Licença | Para quê |
|---|---|---|---|---|
| Nordström, Hult e Maki (2023), *Marginal thresholding in noisy image segmentation* | [ficha](fichas/nordstrom-2023-limiar-marginal.md) | [no arXiv](https://arxiv.org/pdf/2304.04116) | Padrão do arXiv: não permite redistribuir | Precedente da relação entre perda e limiar (E13) |
| Simumba et al. (2025), *GEO-Bench-2* | [ficha](fichas/simumba-2025-geo-bench-2.md) | [cópia aqui](pdf/simumba-2025-geo-bench-2.pdf) · [no arXiv](https://arxiv.org/pdf/2511.15658) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Protocolo que seguimos; trabalho mais próximo do artigo 1 |
| Bice et al. (2021), *A sensitivity analysis of probability maps* | [ficha](fichas/bice-2021-sensibilidade-ao-limiar.md) | [cópia aqui](pdf/bice-2021-sensibilidade-ao-limiar.pdf) · [na revista](https://doi.org/10.1002/acm2.13331) | CC BY (declarada na 1ª página) | Precedente de "o limiar ótimo depende da raridade" (E15, E16) |
| Nordström, Maki e Hult (2025), *The impact label noise and choice of threshold has* | [ficha](fichas/nordstrom-2025-ruido-e-limiar.md) | [na CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Nordstrom_The_Impact_Label_Noise_and_Choice_of_Threshold_has_on_CVPR_2025_paper.html) | O PDF não traz licença aberta: só o link | Versão publicada do preprint de 2023 |
| Choi et al. (2026), *Hardly better than binary cross-entropy* | [ficha](fichas/choi-2026-perdas-com-limiar-ajustado.md) | [no OpenReview](https://openreview.net/forum?id=0Rtj4OqLxf) | O PDF não traz licença aberta: só o link | Precedente do desenho de E13 |
| Cal e Tiscornia (2026), *Beyond the SCL* | [ficha](fichas/cal-2026-limiares-cloud-score.md) | [na revista](https://doi.org/10.1080/01431161.2026.2747320); versão aberta no EarthArXiv | O PDF não traz licença: só o link | Precedente de ajustar limiar no CloudSEN12 |
| Cal (2026), *CLOSDI* | [ficha](fichas/cal-2026-closdi.md) | [na revista](https://doi.org/10.1016/j.rsase.2026.101990) | Todos os direitos reservados: só o link | Precedente de ajustar limiar para sombra no CloudSEN12 |
| Abraham e Khan (2019), *A novel focal Tversky loss function* | [ficha](fichas/abraham-2019-focal-tversky.md) | [no arXiv](https://arxiv.org/abs/1810.07842) | Não conferida: só o link | A nossa configuração da perda (E11) |
| Salehi et al. (2017), *Tversky loss function* | [ficha](fichas/salehi-2017-tversky.md) | [no arXiv](https://arxiv.org/abs/1706.05721) | Não conferida: só o link | Origem da notação de α e β |
| Mohajerani e Saeedi (2021), *Filtered Jaccard loss* | [ficha](fichas/mohajerani-2021-jaccard-filtrada.md) | [no arXiv](https://arxiv.org/abs/2001.08768) | Não conferida: só o link | A troca precisão × revocação em sombra, no JSTARS |
| Bouthillier et al. (2021), *Accounting for variance* | [ficha](fichas/bouthillier-2021-variancia.md) | [no arXiv](https://arxiv.org/abs/2103.03098) | Não conferida: só o link | Reamostrar regiões e seeds (E12, E18); corpo lido, sem os apêndices |
| Luo et al. (2025), *A globally applicable deep learning model for Sentinel-2 cloud and shadow detection* | [ficha](fichas/luo-2025-swin-unet.md) | [na revista](https://doi.org/10.1016/j.srs.2025.100278), aberto | CC BY-NC-ND 4.0: só o link | Notas de sombra e de céu limpo que discordam em tabela publicada; série temporal como teste de uso |
| Tang et al. (2024), *Bolstering performance evaluation of image segmentation models with efficacy metrics* | [ficha](fichas/tang-2024-eficacia.md) | [na revista](https://doi.org/10.1109/tgrs.2024.3446950), aberto | CC BY 4.0; 18 MB, só o link | Métrica que desconta a frequência da classe; calculada nos nossos modelos em E30 |
| Xiao et al. (2024), *The illusion of success* | [ficha](fichas/xiao-2024-proporcao-do-teste.md) | [na revista](https://doi.org/10.1016/j.jag.2024.104256), aberto | CC BY-NC 4.0: só o link | O desenho inverso do nosso: mapa fixo, proporção do teste variando |

**Sobre a cópia do GEO-Bench-2:** autores Naomi Simumba, Nils Lehmann, Paolo Fraccaro et al., versão 2 do arXiv (02/02/2026). As
imagens foram recomprimidas para o arquivo cair de 40 para 10 MB; texto e páginas são os mesmos. A cópia segue sob CC BY-SA 4.0.

Comparação do artigo 1 com o que já foi publicado: [novidade-artigo-1.md](novidade-artigo-1.md).

## Como acrescentar um artigo

1. Conferir a licença na página do arXiv ou da revista ("view license").
2. Se for CC BY ou CC BY-SA, pôr o PDF em `pdf/`, com o nome `autor-ano-assunto.pdf`. Se não for, deixar só o link.
3. Para guardar no computador um PDF que não pode ser redistribuído, usar `pdf-local/`, que o git ignora.
4. Escrever a ficha em `fichas/`: pergunta, método, resultados com números, limites e o que muda no projeto.
