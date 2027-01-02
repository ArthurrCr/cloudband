# Artigo 1: rascunho em inglês

Rascunho completo para o IEEE JSTARS, quarta versão de 02/01/2027, escrito com assistência de IA (Claude), a revisar pelos autores. Segue o [plano](../artigo-1-avaliacao-cloudsen12.md).

| Arquivo | O que é |
|---|---|
| [`main.pdf`](main.pdf) | O artigo, no modelo do IEEE |
| [`supplement.pdf`](supplement.pdf) | Material complementar: protocolo, testes de sensibilidade e previsões escritas antes de rodar |
| `main.tex`, `supplement.tex`, `tables/`, `refs.bib` | As fontes. As figuras vêm de [`../figuras/`](../figuras/) |
| [`fazer_tabelas.py`](fazer_tabelas.py) | Escreve, a partir de `docs/results`, as tabelas de notas, mudanças, agregação, modelos publicados, comparação das redes ajustadas, leitura com pixels somados, limite, escolha repetida, decomposição por céu limpo, composição e constante conjunta |

Para compilar: `latexmk -pdf main.tex`, com a classe `IEEEtran` (pacote `texlive-publishers`).

**Falta preencher,** marcado em negrito e entre colchetes no texto: autores, afiliações, ORCID, financiamento, orientador, endereço do repositório aberto com DOI e a declaração de que os autores revisaram o conteúdo.

**Como foi conferido:** três agentes de IA leram artigos do JSTARS e conferiram as referências antes da escrita; outros três revisaram o rascunho (números contra os CSVs, citações contra as fontes, parecer de revisor), e o texto foi corrigido. Depois, quatro agentes deram notas à primeira versão, e a segunda responde a eles (resumo no [plano](../artigo-1-avaliacao-cloudsen12.md)).

Em 02/01/2027 entrou a comparação com a constante em todas as classes contaminadas (E32), no CloudSEN12+ e no KappaSet.

**Ler antes de submeter,** porque só se viu o resumo ou um resumo automático: White 2014, Aybar 2023, Xia e Xia 2026, Kurihara 2025, Pasquarella 2023, Baetens 2019, López-Puigdollers 2021, Hughes e Hayes 2014, Zekoll 2021, Skakun 2022, Tarrio 2020, Wright 2024, King 2013, Menon 2013 e Koyejo 2014 (os dois últimos pelo resumo). Daroya 2025, Mohajerani 2021 e Mateo-García 2020 foram lidos na versão do arXiv: conferir os números na versão da revista.

**Terceira versão (02/01/2027).** Responde à segunda avaliação dos quatro agentes e inclui E34:
- doze modelos em vez de oito, com quatro redes publicadas de outras famílias, previstas antes de rodar;
- figura 2, com os treze modelos publicados e o que a constante faz com a posição de cada um;
- teste da causa: sem a constante nos patches com até 50% de céu limpo, a nota da máscara sobe;
- a margem de ±0,5 vale agora também para a constante conjunta, e os resultados contrários entraram no texto (F1 da máscara no KappaSet, referência alargada em 20 m, raio zero com preço 1);
- o texto diz quais previsões têm data verificável;
- tabela de opções no lugar da lista de conselhos; a tabela de notas, a do gasto por patch e a figura do custo foram para o complementar.

Referências novas, conferidas no Crossref e lidas só pelo resumo ou pela página do modelo: Francis 2024, Qiu 2019, Main-Knorn 2017 e Aybar 2024 (DTACSNet).

**Quarta versão (02/01/2027).** Responde à terceira avaliação, feita por quatro agentes que não viram as anteriores (E35):
- título e resumo giram em torno de uma mensagem: uma nota de sombra maior pode vir só do ponto de operação e não garante uma máscara melhor;
- corrigida a frase "nenhum par tem vencedores opostos": são 8 de 78, nenhum com as duas diferenças sustentadas;
- a figura 2 compara todas as redes com a sua constante, e não uma contra as outras sem ela;
- o "teste da causa" virou decomposição, com sorteio de patches como referência;
- entram o intervalo que repete a escolha da constante, a leitura com pixels somados, a sombra a mais no KappaSet e os detalhes de implementação;
- custo, margem, constante conjunta e imagem sem nuvem cabem agora em uma seção e uma figura; o resto foi para o complementar, com a tabela de opções. São 5 figuras e 4 tabelas no artigo;
- a DTACSNet é citada pela versão do próprio JSTARS (vol. 17, 2024). Entraram Farhadpour 2024 e Nurkamal 2026 (este, preprint, só o resumo lido).
