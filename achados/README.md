# Caderno de achados

Registro datado do que cada estudo encontrou, escrito para virar texto de artigo/dissertação com o
mínimo de retrabalho. Um arquivo por entrega de estudo: `AAAA-MM-DD_<estudo>_<tema>.md`.

## Convenções
- Todo número cita a tabela de origem em `results/` (que tem manifesto `_run.json` com commit,
  parâmetros e hashes). Números sem origem rastreável não entram.
- Cada achado tem: **evidência** (números + tabela), **interpretação**, **implicação** (para a
  dissertação e, quando houver, para trabalhos anteriores) e **status**:
  `confirmado` · `a confirmar` (depende de dado externo) · `exploratório`.
- Achados de estudos confirmatórios (E1+) referenciam o pré-registro e declaram desvios.
- Excertos de texto das fontes: no máximo poucos e curtos, só quando indispensáveis (ADR 0007).

## Índice

| Data | Estudo | Arquivo | Resumo |
|---|---|---|---|
| 2026-11-30 | E0 | [2026-11-30_E0_auditoria.md](2026-11-30_E0_auditoria.md) | Auditoria do FakenewsBR e construção do corpus auditado: dupla ingestão, vazamento de rótulo por metadados e metatexto, MuMiN-PT ⊂ Selau, artefatos de proveniência por fonte |
| 2026-11-30 | E0b | [2026-11-30_E0b_reconciliacao_publicado.md](2026-11-30_E0b_reconciliacao_publicado.md) | Auditoria direta do arquivo publicado no HF: dupla ingestão e rótulo nos metadados confirmados; 23,8% de linhas duplicadas; split aleatório ingênuo com 37% do teste copiado no treino |
