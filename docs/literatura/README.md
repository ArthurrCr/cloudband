# Literatura

Artigos lidos na íntegra para o projeto. Cada um tem uma ficha de leitura; o PDF só fica aqui quando a licença permite
redistribuir, porque este repositório é público.

| Artigo | Ficha | PDF | Licença | Para quê |
|---|---|---|---|---|
| Nordström, Hult e Maki (2023), *Marginal thresholding in noisy image segmentation* | [ficha](fichas/nordstrom-2023-limiar-marginal.md) | [no arXiv](https://arxiv.org/pdf/2304.04116) | Padrão do arXiv: não permite redistribuir | Precedente da relação entre perda e limiar (E13) |
| Simumba et al. (2025), *GEO-Bench-2* | [ficha](fichas/simumba-2025-geo-bench-2.md) | [cópia aqui](pdf/simumba-2025-geo-bench-2.pdf) · [no arXiv](https://arxiv.org/pdf/2511.15658) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Protocolo que seguimos; trabalho mais próximo do artigo 1 |

**Sobre a cópia do GEO-Bench-2:** autores Naomi Simumba, Nils Lehmann, Paolo Fraccaro et al., versão 2 do arXiv (02/02/2026). As
imagens foram recomprimidas para o arquivo cair de 40 para 10 MB; texto e páginas são os mesmos. A cópia segue sob CC BY-SA 4.0.

Comparação do artigo 1 com o que já foi publicado: [novidade-artigo-1.md](novidade-artigo-1.md).

## Como acrescentar um artigo

1. Conferir a licença na página do arXiv ou da revista ("view license").
2. Se for CC BY ou CC BY-SA, pôr o PDF em `pdf/`, com o nome `autor-ano-assunto.pdf`. Se não for, deixar só o link.
3. Para guardar no computador um PDF que não pode ser redistribuído, usar `pdf-local/`, que o git ignora.
4. Escrever a ficha em `fichas/`: pergunta, método, resultados com números, limites e o que muda no projeto.
