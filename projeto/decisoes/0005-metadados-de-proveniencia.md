# 0005 — Variáveis de proveniência: fonte, gênero textual, publicador, variedade
- Status: aceita
- Data: 2026-11-30

## Contexto
O código do FakenewsBR atribui `source_type` incorretamente (Fake.br = "tweets"; COVID19.BR e
MuMiN-PT = "news") e, para o Selau, `dataset_name`/`source_type`/`source_description` derivam do
nome do arquivo (`fakes`/`true`), **codificando o rótulo nos metadados**. Além disso, a auditoria
mostrou que o "gênero" real dos textos difere do rótulo de plataforma do artigo: MuMiN-PT e Selau
são **alegações redigidas por checadores**, não tweets nem notícias.

## Decisão
Variáveis de proveniência do corpus auditado, todas derivadas da documentação primária e do texto:
- `source`: corpus de origem (id canônico).
- `genre`: gênero textual observado — `news_article` (Fake.br; verdadeiras do LLM4BR),
  `whatsapp_message` (COVID19.BR, FakeWhatsApp.BR), `factcheck_claim` (MuMiN-PT, Selau),
  `social_post` (falsas do LLM4BR).
- `publisher`: veículo/verificador quando recuperável (domínio do link no Fake.br; `publisher_site`
  no Selau; `Fonte` no LLM4BR).
- `language_variety`: `pt-PT` quando o verificador é português (Polígrafo, Observador), `pt-BR` para
  fontes brasileiras, `unknown` para MuMiN-PT.
- Grupos para LOPO por **gênero**: `news_article = {fakebr}`, `whatsapp_message = {covid19br,
  fakewhatsapp_br}`, `factcheck_claim = {mumin_pt, selau_pfn}`; LLM4BR (gênero misto) fica sempre no treino.

## Alternativas
Usar `source_type` do FakenewsBR: rejeitada (incorreto e com vazamento de rótulo).

## Consequências
- O pré-projeto (§2.3) descrevia o Selau como "Web"; fica corrigido: é um corpus de alegações
  checadas (BR + PT). A hipótese H1 deixa de usar o par "Fake.br vs Selau (ambos web)" e passa a usar
  pares do mesmo gênero (WhatsApp; alegações).
- `language_variety` torna-se um candidato a atalho a ser testado (no Selau, 60% das verdadeiras são pt-PT vs 26% das falsas).
- Metadados NUNCA entram como atributos dos detectores; servem apenas para estratificar, agrupar e diagnosticar.
