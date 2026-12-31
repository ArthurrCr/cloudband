# Artigo 1: rascunho em inglês

Rascunho completo para o IEEE JSTARS, segunda versão de 31/12/2026, escrito com assistência de IA (Claude), a revisar pelos autores. Segue o [plano](../artigo-1-avaliacao-cloudsen12.md).

| Arquivo | O que é |
|---|---|
| [`main.pdf`](main.pdf) | O artigo, no modelo do IEEE |
| [`supplement.pdf`](supplement.pdf) | Material complementar: protocolo, testes de sensibilidade e previsões escritas antes de rodar |
| `main.tex`, `supplement.tex`, `tables/`, `refs.bib` | As fontes. As figuras vêm de [`../figuras/`](../figuras/) |

Para compilar: `latexmk -pdf main.tex`, com a classe `IEEEtran` (pacote `texlive-publishers`).

**Falta preencher,** marcado em negrito e entre colchetes no texto: autores, afiliações, ORCID, financiamento, orientador, endereço do repositório aberto com DOI e a declaração de que os autores revisaram o conteúdo.

**Como foi conferido:** três agentes de IA leram artigos do JSTARS e conferiram as referências antes da escrita; outros três revisaram o rascunho (números contra os CSVs, citações contra as fontes, parecer de revisor), e o texto foi corrigido. Depois, quatro agentes deram notas à primeira versão, e a segunda responde a eles (resumo no [plano](../artigo-1-avaliacao-cloudsen12.md)).

**Falta um resultado:** a comparação com a constante em toda a máscara (E32). Enquanto o notebook não roda, o texto a declara como limitação.

**Ler antes de submeter,** porque só se viu o resumo ou um resumo automático: White 2014, Aybar 2023, Xia e Xia 2026, Kurihara 2025, Pasquarella 2023, Baetens 2019, López-Puigdollers 2021, Hughes e Hayes 2014, Zekoll 2021, Skakun 2022, Tarrio 2020, Wright 2024, King 2013, Menon 2013 e Koyejo 2014 (os dois últimos pelo resumo). Daroya 2025, Mohajerani 2021 e Mateo-García 2020 foram lidos na versão do arXiv: conferir os números na versão da revista.
