# 0008 — Implementação dos splits: StratifiedGroupKFold (scikit-learn) e purga entre fontes
- Status: aceita
- Data: 2026-11-30

## Contexto
Os splits agrupados precisam (i) manter clusters inteiros, (ii) estratificar por fonte × rótulo e
(iii) ser reprodutíveis e citáveis. O `StratifiedGroupKFold` do scikit-learn leva ~12 s por chamada
com ~36 mil grupos (o estágio inteiro leva ~12 min).

## Decisão
- Usar `sklearn.model_selection.StratifiedGroupKFold` (versão registrada no manifesto) em vez de uma
  implementação própria mais rápida: implementação revisada e citável; o estágio roda raramente e o
  arquivo de splits é congelado por hash no pré-registro (a reprodução exata não depende de rerodar).
- Validação sempre retirada do pool de treino (agrupada; em T, a fatia mais recente do treino).
- **Purga**: em todo protocolo exceto R, itens de treino/validação cujo cluster aparece no teste são
  removidos e contados (`results/e0/splits/splits_purge`).
- Invariantes verificados a cada execução (`provbias.splits.checks`); qualquer violação interrompe.

## Consequências
- R (ingênuo) mantém o vazamento de propósito, como referência do que a literatura costuma fazer:
  13–14% dos itens de teste têm cluster no treino.
- Mudar a versão do scikit-learn pode mudar a atribuição dos folds; por isso o arquivo de splits
  (não o código) é o artefato congelado.
