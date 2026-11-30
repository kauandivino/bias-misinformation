# 0007 — Não redistribuir textos; só agregados e identificadores
- Status: aceita
- Data: 2026-11-30

## Contexto
Licenças heterogêneas: Selau "Unknown" (Kaggle); Fake.br e LLM4BR-300 sem licença declarada;
FakeWhatsApp.BR GPL-3.0 (licença do repositório); HF Portuguese Fact-Checking MIT. Mensagens de
WhatsApp, ainda que anonimizadas na origem, merecem cuidado adicional.

## Decisão
- O repositório não contém textos das fontes; o pipeline baixa cada uma do local original.
- `results/` contém apenas estatísticas agregadas, identificadores (`rid`) e figuras agregadas.
- Arquivos com texto para revisão manual ficam em `data/processed/review/` (fora do git).
- Exemplos curtos em artigos/achados: no máximo poucos excertos, com fonte citada, quando
  indispensáveis para ilustrar um artefato.
- Splits e corpus auditado podem ser compartilhados como **listas de `rid` + hashes**, que permitem
  reconstrução exata a partir das fontes.

## Consequências
Um terceiro reproduz tudo com `dvc repro` (todas as fontes são públicas e baixáveis sem credenciais
em 30/11/2026, inclusive o Kaggle). Se uma fonte sair do ar, o lock de hashes ainda permite
verificar uma cópia obtida por outro meio.
