# 0004 — Duplicatas, conflitos de rótulo e clusters para agrupamento
- Status: aceita
- Data: 2026-11-30

## Contexto
Duplicatas entre treino e teste inflam métricas (literatura: ISOT, Twitter15/16). No corpus há
duplicatas exatas dentro das fontes (mensagens virais), entre fontes (MuMiN-PT ⊂ Selau em 84%),
quase-duplicatas (variações de correntes de WhatsApp) e textos idênticos com rótulos opostos.

## Decisão
1. **Normalização de igualdade** (`dedup_normalize`): NFKC, minúsculas, sem URLs, sem emojis, sem
   acentos, sem pontuação, espaços colapsados.
2. **Políticas** (ordem de prioridade do motivo registrado; nada é apagado do arquivo):
   - `too_short`: < 5 tokens após normalização (mesmo limiar do FakenewsBR). Textos vazios após
     normalização (ex.: só emojis) não formam grupo de duplicata entre si.
   - `label_conflict_exact`: textos normalizados idênticos com rótulos opostos → todos descartados
     (inavaliáveis como tarefa só-texto).
   - `dup_within_source`: duplicatas exatas na mesma fonte → mantém a 1ª ocorrência.
   - Duplicatas **entre fontes** com o mesmo rótulo são **mantidas** e sinalizadas
     (`flag_cross_source_dup`): a mesma alegação em duas proveniências é informativa; o vazamento é
     tratado no agrupamento dos splits.
3. **Quase-duplicatas**: 5-gramas de caracteres, MinHash (128 permutações, implementação própria
   determinística) + LSH para candidatos e **Jaccard exato** para verificar; relatório de
   sensibilidade em 0,5–0,9.
4. **Clusters** (`cluster_id`): união de duplicatas exatas, prefixos (truncagens, ≥ 20 tokens) e
   pares com Jaccard ≥ 0,7. Usados para agrupar todos os splits (exceto R) e para a purga.

## Alternativas
- Deduplicar entre fontes mantendo uma cópia: apagaria a informação de que a mesma alegação tem
  proveniências diferentes; a purga resolve o vazamento sem perder isso.
- Limiar 0,8: menos agrupamento (mais risco de vazamento). 0,7 alinha com o FakenewsBR; maior
  cluster resultante tem 83 itens (aceitável para agrupar).

## Consequências
39.927 de 41.926 instâncias mantidas (funil em `results/e0/audit/audit_funnel`). 233 pares de
quase-duplicatas com rótulos discordantes no FakeWhatsApp (Jaccard ≥ 0,7) ficam **mantidos** e
listados para revisão manual (`data/processed/review/`), por serem possível ruído de rótulo.
