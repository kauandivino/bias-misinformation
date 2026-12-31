# Registro de decisões metodológicas (ADRs)

Cada decisão que afeta dados, avaliação ou interpretação fica registrada aqui **antes** de produzir
resultados confirmatórios. Uma decisão nunca é apagada: se mudar, cria-se um novo ADR que a
**substitui** (campo `Status`).

| # | Decisão | Status | Data |
|---|---|---|---|
| [0001](0001-pipeline-reprodutivel.md) | Pipeline com DVC, lock de hashes e manifestos de execução | aceita | 2026-11-30 |
| [0002](0002-fontes-e-versoes.md) | Reconstruir o corpus a partir das fontes originais (uma versão por fonte) | aceita | 2026-11-30 |
| [0003](0003-campos-de-texto.md) | Campos de texto por fonte (LLM4BR: `Texto_Original`; Fake.br: normalizado + completo) | aceita | 2026-11-30 |
| [0004](0004-duplicatas-e-clusters.md) | Políticas de duplicatas, conflitos de rótulo e clusters para agrupamento | aceita | 2026-11-30 |
| [0005](0005-metadados-de-proveniencia.md) | Variáveis de proveniência: fonte, gênero textual, publicador, variedade | aceita | 2026-11-30 |
| [0006](0006-preregistro-e-portao.md) | Pré-registro interno com portão de execução | aceita | 2026-11-30 |
| [0007](0007-licencas-e-redistribuicao.md) | Não redistribuir textos; só agregados e identificadores | aceita | 2026-11-30 |
| [0008](0008-implementacao-dos-splits.md) | `StratifiedGroupKFold` do scikit-learn; purga entre fontes | aceita | 2026-11-30 |
| [0009](0009-representacoes-congeladas.md) | Detector linear sobre embeddings congelados (CPU) como primeira família pré-treinada | aceita | 2026-12-01 |
| [0010](0010-fontes-novas-a9.md) | Fontes novas para o adendo A9: escolha, regras de rótulo e exclusões | aceita | 2026-12-30 |
| [0011](0011-neutralizacao-e-placebo.md) | Neutralizar artefatos por remoção, com placebo pareado em dose (Estudo 3) | aceita | 2026-12-31 |

## Modelo

```markdown
# NNNN — Título curto
- Status: proposta | aceita | substituída por NNNN
- Data: AAAA-MM-DD
## Contexto        (o problema, com evidência e links para resultados)
## Decisão         (o que foi decidido, de forma verificável)
## Alternativas    (o que foi considerado e por que não)
## Consequências   (efeitos em dados, análises e interpretação; riscos)
```
