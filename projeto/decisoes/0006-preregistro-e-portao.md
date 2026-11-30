# 0006 — Pré-registro interno com portão de execução
- Status: aceita
- Data: 2026-11-30

## Contexto
Os limiares das hipóteses (H1–H7) e os protocolos precisam ser fixados antes de ver resultados, para
que E1+ sejam confirmatórios. Sem um mecanismo, é fácil "olhar só um pouquinho" e ajustar.

## Decisão
- `projeto/preregistro.md` (texto) + `projeto/preregistro.yaml` (estado máquina-legível: `status`,
  `frozen_utc`, `frozen_commit`, `corpus_sha256`, `splits_sha256`, `studies`).
- `python -m provbias e1|e2` **recusa** rodar se `status != frozen` ou se os hashes do corpus/splits
  atuais diferirem dos congelados (`provbias.experiments.gate`).
- `--exploratory` permite rodar, mas grava em `results/<estudo>/exploratory/` e o manifesto marca o
  modo; esses resultados não podem sustentar conclusões confirmatórias.
- Desvios após o congelamento são registrados na seção "Desvios" do pré-registro, com data e motivo.

## Consequências
O E0 (descritivo) pode rodar livremente; E1/E2 aguardam o congelamento pelo discente e pela orientação.
