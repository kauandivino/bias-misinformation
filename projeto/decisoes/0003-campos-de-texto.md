# 0003 — Campos de texto por fonte
- Status: aceita
- Data: 2026-11-30

## Contexto
A escolha do campo de texto é, por si, uma decisão de proveniência:
- **LLM4BR-300**: a coluna `text` contém, para as falsas, o **artigo de checagem** (ex.: "É #FAKE
  que…", "a falsa informação de que…"); `Texto_Original` contém o conteúdo checado. O léxico de
  veredito dispara em **84,6%** das falsas em `text` e em **0%** em `Texto_Original`
  (`results/e0/audit/inventory_lexicons`). O notebook de avaliação dos autores usa
  `Texto_Original`; o pipeline do FakenewsBR usa `text` (`pick_first`).
- **Fake.br**: a versão normalizada por tamanho (truncagem por par) é a recomendada pelos autores
  para evitar o viés de comprimento; o texto completo preserva o artefato natural.
- **Selau**: `text` é a alegação; `title` é a manchete da checagem (contém veredito em 29,7% das
  falsas).

## Decisão
- LLM4BR-300: `text = Texto_Original`; artigo de checagem em `text_alt` (`text_alt_kind = factcheck_article`).
- Fake.br: `text = size_normalized`; completo em `text_alt` (`full_text`). Configurável
  (`params.build.fakebr_text_version`).
- Selau: `text = text` (alegação); manchete em `text_alt` (`factcheck_title`).
- Demais fontes: único campo disponível (`text_no_url` nas versões do HF; `text` no FakeWhatsApp).

## Alternativas
Usar `text` no LLM4BR (como o FakenewsBR): rejeitada — o rótulo fica escrito no texto.

## Consequências
- Mesmo com `Texto_Original`, o LLM4BR mantém um confundidor forte de gênero: falsas são descrições
  de posts (94% vídeo/imagem/áudio; mediana de 19 tokens) e verdadeiras são notícias (mediana de 554).
- As versões alternativas (`text_alt`) viabilizam experimentos de intervenção no E3 (comprimento
  natural vs truncado; metatexto presente vs ausente) sem nova coleta.
- Na versão canônica do Fake.br, os números 697/1468 (normalizada) e 586/1607 (completa) são itens
  distintos; para eles `text_alt` fica vazio (`extra.full_text_available = false`).
