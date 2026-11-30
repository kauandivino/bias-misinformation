# 0002 — Reconstruir o corpus a partir das fontes originais (uma versão por fonte)
- Status: aceita
- Data: 2026-11-30

## Contexto
O FakenewsBR publicado (DSW 2026) não está hospedado como arquivo: é produzido pelo pipeline
`fakenews-br-data`, que ingere **todo** `.csv/.parquet` presente em `data/raw`. A reconciliação
(achado E0-F1) indica que a versão publicada ingeriu, para COVID19.BR, Fake.br e MuMiN-PT, **as
versões `*_raw` e as processadas** do Hugging Face, como arquivos distintos: o cenário "raw +
processado" reproduz a Tabela 4 do artigo com diferença total de 258 instâncias (0,5%), contra
11.110 do cenário "só processado" — e reproduz o Fake.br **exatamente** (7.180/7.179).

## Decisão
Construir o corpus auditado a partir das fontes primárias fixadas, com **uma única versão por
fonte**:

| Fonte | Origem fixada | Versão usada | Observação |
|---|---|---|---|
| Fake.br | GitHub roneysco/Fake.br-Corpus @780f551 | `size_normalized_texts` (+ `full_texts` em `text_alt`) | fonte canônica; traz metadados (data, link do veículo) |
| COVID19.BR | HF ju-resplande/portuguese-fact-checking @2b0593e | `COVID19.BR_raw` (rótulos originais) | rótulo da versão processada em `label_alt` |
| MuMiN-PT | idem | `MuMiN-PT_raw` (rótulos originais) | idem |
| FakeWhatsApp.BR | GitHub cabrau/FakeWhatsApp.Br @9c6bf19 | linhas com `misinformation ∈ {0,1}`, 1 instância por texto único | contagens de aparição/grupos em `extra` |
| LLM4BR-300 | GitHub GoloMarcos/LLM4BrazilianFakeNews @b2e6acb | `Texto_Original` (ver ADR 0003) | |
| Selau (Kaggle) | fabioselau/fakes-news-portuguese v1 | `fakes.csv` + `true.csv`, campo `text` | título da checagem em `text_alt` |

Rótulos **originais** de cada corpus são a referência; reanotações posteriores (Gomes et al. 2025)
ficam em `label_alt` para análise de sensibilidade.

## Alternativas
- Usar o arquivo publicado do FakenewsBR e corrigi-lo: herdaria alterações manuais sem log e a
  dupla ingestão; mantida apenas como **reconciliação** (quando o arquivo for disponibilizado).
- Usar as versões processadas do HF (desenho "pretendido" pelo código): mistura limpeza e
  reanotação de um terceiro processo de proveniência (Google Fact Check) aos rótulos originais.

## Consequências
- Nosso corpus auditado ≠ FakenewsBR publicado (39.927 vs 51.205 instâncias); a diferença é
  explicada e documentada em `results/e0/audit/`.
- Contagens de algumas fontes também diferem dos artigos originais (arquivos públicos mais novos
  ou com outra filtragem): ver `reconciliation_original_papers`.
- Pendente: confirmar a hipótese de dupla ingestão no arquivo publicado do FakenewsBR.
