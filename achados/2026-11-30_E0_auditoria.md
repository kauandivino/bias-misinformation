# E0 — Auditoria do FakenewsBR e construção do corpus auditado

- **Data:** 2026-11-30 · **Estudo:** E0 (descritivo; não exige pré-registro)
- **Resultados:** `results/e0/{acquire,build,audit,splits}/` (cada um com `_run.json`)
- **Reprodução:** `dvc repro` (determinismo verificado: as 12 tabelas principais regeradas pelo DVC
  são idênticas byte a byte às da execução direta)
- **Decisões:** ADRs 0002–0005, 0007, 0008

## Resumo executivo

1. **Dupla ingestão no FakenewsBR publicado (confirmada no arquivo publicado — ver E0b).** Reproduzindo a lógica do
   pipeline publicado sobre as fontes fixadas, a Tabela 4 do artigo só é recuperada se as versões
   *raw* e processada de COVID19.BR, Fake.br e MuMiN-PT tiverem sido ingeridas como arquivos
   distintos: diferença total de 258 instâncias (0,5%) nesse cenário contra 11.110 no cenário
   "só processado"; Fake.br reproduzido **exatamente** (7.180/7.179). Implica ≈ **10,5 mil linhas
   redundantes (≈ 20% do corpus)** e 22 textos idênticos com rótulos opostos entre versões.
2. **Vazamento de rótulo por metadados e por metatexto.** No código publicado, `dataset_name`,
   `source_type` e `source_description` do Selau vêm do nome do arquivo (`fakes`/`true`) e codificam o
   rótulo. No LLM4BR-300, a coluna usada (`text`) é o **artigo de checagem** para as falsas: o léxico
   de veredito aparece em 84,6% delas (0% no conteúdo original, `Texto_Original`).
3. **Os corpora não são o que os rótulos de plataforma dizem.** O "Portuguese Fake News" (Selau,
   45% do FakenewsBR) é um corpus de **alegações checadas** por agências brasileiras **e portuguesas**;
   o MuMiN-PT também são alegações de checadores (não tweets) e **84% dele aparece literalmente no Selau**.
4. **Cada fonte carrega artefatos de proveniência associados ao rótulo** — publicador (92,7% das
   falsas do Fake.br vêm de um só site), comprimento (WhatsApp: falsas ~2× mais longas; LLM4BR: 19 vs
   554 tokens), pontuação (Selau: 52,5% das verdadeiras são perguntas vs 19,7% das falsas), variedade
   linguística (Selau: P(true | pt-PT) = 23,6% vs 6,8% em pt-BR), datas e até o formato da data nos metadados.
5. **Split aleatório ingênuo vaza** mesmo após deduplicação intrafonte: 13–14% dos itens de teste têm
   (quase-)duplicata no treino. Nos protocolos agrupados o vazamento é 0 (verificado).
6. **Corpus auditado:** 39.927 instâncias (de 41.926 brutas), 6 fontes, 72,3% falsas; um preditor que
   só usa a fonte declarada (rótulo majoritário por fonte) atinge macro-F1 0,654 contra 0,420 do
   "sempre falsa" — o piso que qualquer detector precisa superar para não ser só proveniência.

## 1. Objetivo e escopo
Garantir que as conclusões quantitativas da dissertação não sejam artefato do corpus integrado:
reconciliar contagens, detectar duplicatas/vazamentos, documentar a proveniência real de cada fonte e
produzir o corpus auditado + protocolos de avaliação. Estudo **descritivo**: nenhum modelo de
veracidade foi treinado (isso é E1/E2, após o pré-registro).

## 2. Procedimento
Fontes primárias fixadas por commit/revisão/versão e verificadas por SHA-256 (`configs/`); um
carregador por fonte (`src/provbias/data/sources.py`); auditoria em `src/provbias/audit/`:
duplicatas exatas sobre texto normalizado, prefixos (truncagens), quase-duplicatas (5-gramas de
caracteres, MinHash+LSH para candidatos e Jaccard exato para verificar), clusters, políticas
reversíveis, inventário descritivo de artefatos e **reconciliação com o FakenewsBR** reproduzindo a
lógica de contagem do pipeline `fakenews-br-data` (commit 93b2474, lido mas não executado).

## 3. Achados

### F1 — Dupla ingestão de versões no FakenewsBR publicado · *confirmado no arquivo publicado (E0b)*
**Evidência** (`results/e0/audit/replication_fakenewsbr_counts`):

| Fonte | Artigo (F/V) | Cenário A: só processado | Cenário B: raw + processado |
|---|---|---|---|
| Fake.br | 7.180 / 7.179 | 3.580 / 3.580 | **7.180 / 7.179** |
| COVID-19.BR | 1.723 / 2.554 | 841 / 1.110 | 1.718 / 2.490 |
| MuMiN-PT | 2.680 / 126 | 1.336 / 60 | 2.668 / 124 |
| FakeWhatsApp-BR | 3.055 / 3.328 | 3.050 / 3.328 | 3.050 / 3.328 |
| LLM4BR-300 | 148 / 151 | 148 / 151 | 148 / 151 |
| Selau | 20.364 / 2.717 | 20.204 / 2.707 | 20.204 / 2.707 |
| **Diferença absoluta total** | — | **11.110** | **258** |

No cenário B, a sobreposição entre versões (`replication_fakenewsbr_cross_version_dups`) é de 7.160
textos no Fake.br (as duas versões do HF são o mesmo texto normalizado por tamanho), 1.951 no
COVID19.BR e 1.396 no MuMiN-PT — **10.507 linhas redundantes**, com 18 (COVID) + 4 (MuMiN) textos com
rótulos opostos entre as versões (reanotações de Gomes et al. 2025). Mecanismo plausível: o pipeline
ingere todo `.csv/.parquet` de `data/raw` (`_iter_raw_files`), e a deduplicação é feita **por
`dataset_name`** (nome do arquivo), então `Fake.br` e `Fake.br_raw` não se deduplicam entre si.
A diferença residual do Selau (170) é compatível com as diferenças entre nossas expressões regulares
e `URLExtract`/`demoji`. A contagem bruta do Selau (23.198) coincide com a Tabela 2 do artigo.

**Interpretação.** Em qualquer split aleatório do FakenewsBR, cerca de metade dos itens de teste do
Fake.br teria cópia exata no treino. Métricas reportadas sobre o corpus publicado estariam infladas
por memorização. **Implicação:** errata/versão 1.1 do FakenewsBR; usar o corpus auditado.

### F2 — Metadados que codificam o rótulo · *confirmado no arquivo publicado (E0b)*
No código publicado (`pipeline.py`, commit 93b2474): `dataset_name` = nome do arquivo (o Selau vira
`fakes`/`true`); `source_type_map` atribui "tweets" ao Fake.br, "news" ao COVID19.BR e ao MuMiN-PT e
"tweets with only fake news"/"tweets with only true info" aos arquivos do Selau; o mesmo vale para
`source_description`. Qualquer modelo ou análise que use esses campos tem acesso direto ao rótulo
em 45% do corpus (o análogo do campo `subject` do ISOT, com F1 = 1,0 em Verma 2026 [P]).

### F3 — LLM4BR-300: o "texto falso" é o artigo de checagem · *confirmado nas fontes*
Léxico de veredito (`inventory_lexicons`): **84,6%** das falsas em `text` (usado pelo FakenewsBR)
contra **0,0%** em `Texto_Original` (usado pelos autores do dataset); nomes de agências em 64,3%,
moldura de checador ("circula nas redes…") em 55,2%. Mesmo com o campo correto, permanece um
confundidor de **gênero**: as falsas são descrições de posts (93 vídeos, 41 imagens, 3 áudios, 6
textos) com mediana de 19 tokens; as verdadeiras são notícias de portais (mediana de 554 tokens,
98% com quebra de linha título|corpo, 27,8% com URL). No LLM4BR, comprimento separa as classes
quase perfeitamente. *Ressalva para trabalhos que usam o LLM4BR como teste OOD (ex.: Mori et al.,
SBBD 2026, macro-F1 0,950 em zero-shot): o resultado pode refletir gênero/comprimento.*

### F4 — O "Portuguese Fake News" (Selau) é um corpus de alegações checadas, BR + PT · *confirmado*
- Colunas `publisher_site` e `origin`: todos os itens vêm de **agências de checagem** (Lupa, Polígrafo,
  Boatos.org, Aos Fatos, Estadão Verifica, Observador, AFP Checamos…); `text` é a alegação e `title`
  a manchete da checagem (com veredito em 29,7% das falsas).
- **Concentração das verdadeiras:** 97,5% vêm de dois verificadores (Polígrafo 59,8%, Lupa 37,7%;
  HHI 0,50) contra HHI 0,15 nas falsas (`inventory_publishers`).
- **Variedade linguística como proxy de rótulo:** 60% das verdadeiras são de verificadores
  portugueses (pt-PT) contra 26% das falsas; P(true | pt-PT) = 23,6% vs P(true | pt-BR) = 6,8%
  (`inventory_language_variety`). O FakenewsBR não é, portanto, só português brasileiro.
- **Estilo de checador:** 52,5% das verdadeiras são perguntas (formato "Confirma-se?" do Polígrafo)
  contra 19,7% das falsas; exclamações 0,8% vs 7,8%; marcas de edição de citação "(...)"/"[...]" em
  19,0% vs 9,9% (`inventory_surface`, `inventory_lexicons`).
- **Seleção:** as alegações falsas têm como alegante majoritário "redes sociais/boatos"; as
  verdadeiras, políticos (`inventory_selau_claimants`) — o processo de escolha do que checar gera o
  prior de rótulo.
- Licença declarada no Kaggle: "Unknown"; sem documentação acadêmica.

### F5 — MuMiN-PT é (quase) um subconjunto do Selau · *confirmado*
1.171 textos normalizados idênticos entre MuMiN-PT e Selau, cobrindo **1.183 itens (84%) do
MuMiN-PT**, com 98,2% de concordância de rótulo (`duplicates_exact_cross_source`,
`duplicates_cross_source_label_agreement`); mais 48 pares de quase-duplicatas (Jaccard ≥ 0,7).
Ambos derivam de ClaimReview das mesmas agências. No FakenewsBR publicado, cada alegação do
MuMiN-PT pode aparecer **até 3 vezes** (raw, processado, Selau). Em LODO sem purga, 84% do teste
MuMiN-PT estaria no treino via Selau; nos nossos splits a purga remove 1.211 itens do treino nesse fold.

### F6 — Inventário de artefatos de proveniência (corpus auditado) · *confirmado*

| Fonte | Artefatos associados ao rótulo (falsas vs verdadeiras) |
|---|---|
| Fake.br | publicador: 92,7% das falsas de `diariodobrasil.org` (HHI 0,86) vs 63,9% G1 + ~27% Estadão; "!" em 33,3% vs 6,8%; "?" em 25,8% vs 11,2%; colchetes/"(...)" em 36,5% vs 3,2% (a investigar); datas: mediana 15/12/2016 vs 10/10/2017; **formato da data nos metadados** difere por classe (falsas: dd/mm/aaaa ou ISO; verdadeiras: "dd/mm/aaaa HHhMM" ou "dd de mês de aaaa"). Comprimento equilibrado na versão normalizada (157 vs 160 tokens). |
| COVID19.BR | comprimento: mediana 51 vs 24 tokens; "!" 40,9% vs 16,1%; marcadores de mensageria 16,5% vs 6,7%; dos 599 itens curtos/vazios removidos, **586 eram "true"** (mensagens curtíssimas e só emojis rotuladas como não-desinformação). |
| FakeWhatsApp.BR | comprimento: 57 vs 30 tokens; "!" 51,2% vs 36,0%; marcadores de mensageria 23,2% vs 13,3%. |
| MuMiN-PT | 96,4% falsas; verdadeiras com marcas de edição de citação em 51,0% vs 4,4%. |
| LLM4BR-300 | gênero/comprimento (F3). |
| Selau | publicador, variedade, perguntas, alegante (F4). |

Datas disponíveis: Fake.br (99,9%), FakeWhatsApp.BR (100%, primeira aparição; jul–out/2018), Selau
(85–99%, 2005–2022); COVID19.BR, MuMiN-PT e LLM4BR-300 sem datas nas fontes usadas.
Figuras: `results/e0/audit/figures/length_by_source_label.png`, `label_prior_by_source.png`.

### F7 — Vazamento do split aleatório ingênuo · *confirmado*
Com o corpus já deduplicado dentro de cada fonte, o split R (estratificado só por rótulo) ainda
deixa **12,9–13,8%** dos itens de teste com cluster (duplicata/quase-duplicata) no treino; nos
protocolos agrupados (RG, LODO, LOPO, WP, IF, T) o vazamento é 0 e é verificado a cada execução
(`results/e0/splits/splits_leakage`). Purga necessária: LODO-MuMiN 1.211, LODO-Selau 1.267,
WP MuMiN↔Selau 1.159/1.205 (`splits_purge`).

### F8 — Arquivos públicos ≠ contagens dos artigos originais · *confirmado*
COVID19.BR (HF raw): 912/1.986 vs 865/1.178 no artigo; FakeWhatsApp.BR (CSV do GitHub): 3.301/3.625
textos únicos rotulados vs 2.193/3.091 no artigo; Fake.br e LLM4BR-300 batem
(`reconciliation_original_papers`). Interpretação: versões públicas mais novas/maiores ou com outra
filtragem — comparações com resultados publicados precisam declarar a versão usada.

### F9 — Qualidade de rótulo · *confirmado; revisão manual pendente*
70 instâncias em grupos de texto idêntico com rótulos opostos (descartadas); 273 pares de
quase-duplicatas (Jaccard ≥ 0,7) com rótulos discordantes, 233 deles **dentro** do FakeWhatsApp.BR
(`near_duplicates_label_discordant`) — possível ruído de rótulo ou correções; listados para revisão
em `data/processed/review/`. Reanotações de Gomes et al. 2025: 14 itens do COVID19.BR e 2 do
MuMiN-PT passaram de true → fake (`inventory_label_alt`).

### F10 — Inconsistências na versão canônica do Fake.br · *confirmado*
Os números 697 e 1468 da versão normalizada não correspondem aos itens 697/1468 da versão completa
(que não existem; a completa tem 586 e 1607 no lugar) — itens distintos, verificados por conteúdo
(sobreposição de vocabulário 0,01–0,05). Os demais 3.598 números são o mesmo item nas duas versões
(contenção de vocabulário ≥ 0,88). Uma duplicata exata dentro do Fake.br.

## 4. Corpus auditado (base para E1+)

| Fonte | Gênero | Falsas | Verdadeiras | Total | % falsas |
|---|---|---|---|---|---|
| fakebr | news_article | 3.600 | 3.599 | 7.199 | 50,0 |
| covid19br | whatsapp_message | 851 | 1.364 | 2.215 | 38,4 |
| fakewhatsapp_br | whatsapp_message | 2.905 | 3.183 | 6.088 | 47,7 |
| mumin_pt | factcheck_claim | 1.317 | 49 | 1.366 | 96,4 |
| llm4br300 | social_post / news_article | 143 | 151 | 294 | 48,6 |
| selau_pfn | factcheck_claim | 20.064 | 2.701 | 22.765 | 88,1 |
| **Total** | | **28.880** | **11.047** | **39.927** | **72,3** |

Funil (`audit_funnel`): 41.926 → −771 curtos/vazios → −70 conflitos exatos de rótulo → −1.158
duplicatas intrafonte → 39.927. Clusters: 36.636 (maior com 83 itens; 1.197 multifonte).
Piso de proveniência declarada (descritivo, contagens): rótulo majoritário por fonte = acurácia
74,3% / macro-F1 0,654; "sempre falsa" = 72,3% / 0,420.

## 5. Implicações
**Para a dissertação.**
- A proveniência no FakenewsBR opera em **três camadas**: (i) metadados com o rótulo; (ii) metatexto
  e duplicação introduzidos na integração; (iii) artefatos de coleta de cada corpus. O corpus
  auditado remove (i) e (ii) — (iii) é o objeto de E1–E3.
- Gênero textual é um eixo de proveniência mais forte que "plataforma": LOPO passa a ser por gênero
  (ADR 0005) e H1 usa pares do mesmo gênero (pré-registro §2).
- Candidatos a atalho priorizados para E3: comprimento (WhatsApp, LLM4BR), pontuação/estilo de
  checador (Selau, MuMiN), publicador (Fake.br), variedade pt-PT (Selau), datas/época (Fake.br).

**Para o FakenewsBR (sugestão de errata / v1.1).** Confirmar F1–F2 no arquivo publicado; reconstruir
com uma versão por fonte; usar `Texto_Original` no LLM4BR; corrigir `dataset_name`/`source_type`;
documentar que o "Portuguese Fake News" são alegações BR+PT e a sobreposição MuMiN-PT ⊂ Selau;
publicar splits agrupados. Observação: "fakenewsbr" também nomeia uma plataforma de 2023 (arXiv 2309.11052).

## 6. Limitações desta auditoria
- F1/F2 dependem do arquivo publicado (não disponível no repositório) para confirmação definitiva.
- Os léxicos (veredito, moldura, marcadores) são v0, de alta precisão pretendida e recall
  desconhecido; precisam de validação por amostragem.
- A variedade pt-PT é inferida pelo verificador, não pelo texto.
- Quase-duplicatas dependem do limiar (relatório de sensibilidade 0,5–0,9 em `near_duplicates_sensitivity`).

## 7. Pendências e decisões para o discente
1. Fornecer o arquivo publicado do FakenewsBR (CSV/parquet) para confirmar F1–F2 (estágio de reconciliação).
2. Revisar e **congelar o pré-registro** (`projeto/preregistro.md` + `.yaml`).
3. Decidir se itens pt-PT ficam no corpus principal (padrão: ficam, sinalizados; S1 é sensibilidade).
4. Revisar manualmente uma amostra dos 233 pares discordantes do FakeWhatsApp.
5. Avaliar comunicar F1–F4 aos coautores do FakenewsBR.

## 8. Para a redação (frases prontas)
- "Ao reconstruir o FakenewsBR a partir das fontes fixadas, a composição publicada só é reproduzida
  sob a hipótese de ingestão dupla de versões, o que implica ≈ 20% de linhas redundantes."
- "Em três dos seis corpora, a proveniência está escrita no próprio texto (metatexto de checagem,
  estilo de verificador) ou nos metadados (nome do arquivo de origem)."
- "Mesmo após deduplicação intrafonte, um split aleatório deixa 13–14% do teste com
  (quase-)duplicatas no treino."
