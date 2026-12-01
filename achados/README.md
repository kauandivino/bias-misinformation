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
| 2026-11-30 | E1+E2 | [2026-11-30_E1_E2_primeiros_resultados.md](2026-11-30_E1_E2_primeiros_resultados.md) | Confirmatório: fonte identificável só pelo texto (macro-F1 0,79 em L4); PSR = 0,52 (≈metade do ganho é proveniência); queda de 18 p.p. fora da distribuição |
| 2026-12-01 | A1 (E1+E2, BERTimbau congelado) | [2026-12-01_A1_embeddings_congelados.md](2026-12-01_A1_embeddings_congelados.md) | Confirmatório: com embeddings pré-treinados, a dependência de proveniência **aumenta** (PSR 0,52 → 0,58; +0,06 [0,05; 0,07]); a fonte segue identificável (0,70 em L4, abaixo do TF-IDF); vazamento do split ingênuo quase some; sem ganho OOD claro |
