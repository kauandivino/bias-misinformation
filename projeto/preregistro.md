# Pré-registro interno — Estudos E1 e E2

> **Status:** ver [`preregistro.yaml`](preregistro.yaml) (`status`, data, commit e hashes do corpus e
> dos splits). Enquanto `status: frozen`, este texto, `params.yaml` (seções `e1`, `e2`,
> `hypotheses`) e os arquivos de dados com os hashes registrados definem a análise confirmatória.
> Qualquer mudança posterior é um **desvio** (§7). O portão `provbias.experiments.gate` impede rodar
> E1/E2 em modo confirmatório se o estado não estiver congelado ou se os dados tiverem mudado.

Base: [pré-projeto](pre-projeto.md) §3 e §9 · [Estudo 0](../achados/2026-11-30_E0_auditoria.md) ·
[reconciliação com o FakenewsBR publicado](../achados/2026-11-30_E0b_reconciliacao_publicado.md).

## 1. Dados congelados

| Artefato | Arquivo | Identificação |
|---|---|---|
| Corpus auditado | `data/processed/corpus.parquet` | `corpus_sha256` em `preregistro.yaml` |
| Splits | `data/processed/splits.parquet` | `splits_sha256` em `preregistro.yaml` |
| Fontes | `configs/sources.lock.json` | versionado no git |

Unidade de análise: instância com `keep = True` (39.927; 6 fontes). Rótulo: `label` original de cada
fonte (`fake` = classe positiva). Metadados de proveniência **nunca** entram como atributos dos
detectores; servem para estratificar, agrupar e diagnosticar.

## 2. Mudanças em relação ao pré-projeto (todas feitas ANTES de qualquer resultado de E1/E2)

1. O Selau é um corpus de **alegações checadas** (BR + PT), não "Web"; o MuMiN-PT também são
   alegações. LOPO usa grupos por **gênero textual** (ADR 0005).
2. **Alvo principal do E1 com 5 classes de proveniência**: MuMiN-PT e Selau fundidos em `claims`,
   porque 84% do MuMiN-PT aparece literalmente no Selau (E0-F5) — exigir que um classificador
   distinga textos idênticos tornaria o teste de identificabilidade mal posto. As 6 fontes ficam
   como análise secundária; o par MuMiN-PT × Selau é exploratório (H1d).
3. H1c usa o par do mesmo gênero (COVID19.BR × FakeWhatsApp.BR) no lugar de "Fake.br × Selau (web)".
4. **H3a compara os MESMOS itens** treinados com e sem a sua fonte (RG agrupado × LODO), em vez de
   comparar o macro-F1 global do RG com o macro-F1 por fonte do LODO: o macro-F1 global do RG se
   beneficia das diferenças de prior entre fontes, o que confundiria "fora da distribuição" com
   "avaliado dentro de uma fonte".
5. **H2 é decidida sobre as predições agrupadas do RG** (uma por item, 39.927 itens) — mais estável
   que a média de 5 folds; a média por fold é reportada.
6. Detalhes de implementação fixados por viabilidade computacional (4 CPUs, sem GPU): LinearSVC no E1;
   bootstrap estratificado **por pesos** (exatamente equivalente à reamostragem explícita; testado).
7. Corpus auditado em vez do FakenewsBR publicado (ADR 0002), cuja auditoria direta confirmou dupla
   ingestão e vazamento de rótulo nos metadados (E0b).

Operações sobre os dados reais antes do congelamento: E0 (descritivo), reconciliação com o arquivo
publicado (descritiva) e medições de **tempo** de ajuste de modelos sobre o conjunto de treino
(sem predições, sem métricas). Nenhum desempenho de modelo em validação ou teste foi observado.

## 3. Hipóteses e critérios de decisão

Decisões aplicadas mecanicamente por `provbias.experiments.hypotheses` com os valores de
`params.yaml → hypotheses`: **suportada** / **refutada** / **inconclusiva** (entre os limiares).

### E1 — Identificabilidade da proveniência
Protocolo RG (5 folds agrupados). TF-IDF (palavras 1–2, `min_df=2`, ≤200k; caracteres `char_wb`
2–5, `min_df=3`, ≤300k; ajustado UMA vez por nível × fold no treino do fold e reutilizado por todas
as tarefas/variantes) + LinearSVC (`class_weight=balanced`), `C ∈ {0,1; 0,3; 1}` escolhido por
macro-F1 na validação de cada fold (C = 10 excluído por custo, medido só em tempo de treino). Métrica: macro-F1 multiclasse no teste; estimativa = média dos
5 folds. Níveis da escada (`provbias.experiments.ladder`): L0 bruto · L1 sem URLs · L2 minúsculas,
sem acentos · L3 sem emojis/#/@/marcas de citação · L4 só palavras · L5 janela aleatória de 12
tokens (itens ≥ 12 tokens) · L6 = L5 com entidades/números mascarados.

| ID | Tarefa / variante / nível | Suportada se | Refutada se |
|---|---|---|---|
| H1a | prov5 / todos / **L4** | macro-F1 ≥ 0,80 (acaso = 0,20) | < 0,50 |
| H1b | prov5 / **só falsas e só verdadeiras** / L4 | ambas ≥ 0,80 | alguma < 0,50 |
| H1c | par COVID19.BR × FakeWhatsApp.BR / L4 | ≥ 0,75 | < 0,60 |
| H1d | par MuMiN-PT × Selau / L4 | exploratória | — |
| H1e | prov5 / todos / **L5** | ≥ 0,60 | < 0,40 |

Também reportados (descritivos): curva L0–L6 da tarefa prov5; 6 fontes (src6) em L0/L4; matrizes de confusão.

### E2 — Dependência do desempenho em relação à proveniência
Por fold: B0 (trivial), B1 (prior por fonte declarada), B2 (prior por fonte inferida do texto; se o
treino tem uma só fonte, B2 = prior dessa fonte), B3 (atributos superficiais + LR), B4 (detector
treinado com rótulos permutados dentro de cada fonte, no treino E na validação) e o detector **F1**
(TF-IDF palavras 1–2 + regressão logística `class_weight=balanced`, solver liblinear, `C ∈ {0,25; 1; 4}`
por macro-F1 na validação; limiar 0,5). Protocolos: R, RG, LODO, LOPO, WP, IF, T. IC 95% por
bootstrap estratificado (fonte × rótulo), 1.000 reamostras, as mesmas para todos os modelos do fold.

| ID | Estatística | Suportada se | Refutada se |
|---|---|---|---|
| H2 | PSR(B4, AUROC) nas predições agrupadas do RG | ≥ 0,50 **e** IC inferior ≥ 0,35 | < 0,20 |
| H3a | média, sobre as fontes elegíveis, de Δ = macro-F1(itens da fonte \| RG) − macro-F1(mesmos itens \| LODO da fonte); bootstrap pareado por fonte | ≥ 0,15 | < 0,05 |
| H3b | folds elegíveis de LODO e WP: teste unilateral por bootstrap de H0: AUROC ≥ 0,5; Holm sobre os folds elegíveis | algum fold com p ajustado < 0,05 e AUROC < 0,5 | nenhum ("não suportada") |
| H3c | macro-F1(R) − macro-F1(RG), mesmos itens, IC pareado | descritiva | — |

**Elegibilidade:** fontes/folds de teste com ≥ 50 itens em cada classe (exclui MuMiN-PT, com 49
verdadeiras, como teste em LODO e em WP Selau→MuMiN-PT). Itens/folds não elegíveis são reportados.

## 4. Plano de análise
- **Variabilidade**: 5 folds (R, RG, IF); 6 (LODO); 3 (LOPO, T); 4 (WP). Uma semente por fold
  derivada por nome (`derive_seed`). IC 95% percentil do bootstrap.
- **Comparações múltiplas**: Holm dentro de H3b; demais decisões são por limiares de magnitude
  (pré-especificados), não por significância.
- **Seleção de modelo**: exclusivamente na validação ID de cada fold.
- **Relato**: todos os folds e todas as métricas (macro-F1, AUROC, acurácia balanceada, MCC, recall
  por classe, AUROC intrafonte, ECE) são reportados, inclusive os não elegíveis.

## 5. Análises de sensibilidade pré-especificadas
Executadas com B0, B1, B4 e F1 nos protocolos RG e LODO; reportam as estatísticas de H2 e H3a, sem
alterar as decisões: **S1** sem itens pt-PT · **S2** sem LLM4BR-300 · **S3** `label_alt` onde houver ·
**S4** sem duplicatas entre fontes · **S5** Fake.br com texto completo.

## 6. Exclusões e regras de parada
Sem exclusões além das políticas do E0 (ADR 0004). Nenhum fold é descartado por desempenho. Falhas
técnicas são registradas e o fold é reexecutado com a mesma semente.

## 7. Desvios
| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| 2026-11-30 | Ajuste técnico em `src/provbias/utils/manifest.py`: o estado do git passa a ser registrado no INÍCIO da execução e considera apenas arquivos versionados (antes, as próprias saídas novas marcavam a árvore como "suja"). | Registro de proveniência correto para as execuções confirmatórias. | Nenhum sobre dados, modelos, métricas ou decisões (o módulo só escreve `_run.json`). |
| 2026-11-30 | Ajuste técnico de portabilidade: tabelas `.md` de resultados passam a ser gravadas com finais de linha LF em qualquer SO (`newline="
"`); `dvc.yaml` passa a declarar `utils`, `config.py` e `paths.py` como dependências de E1/E2. | Bytes (e hashes) idênticos entre sistemas operacionais. | Nenhum sobre dados, modelos, métricas ou decisões. |

## 8. Congelamento
Congelado em 30/11/2026 pelo assistente de pesquisa (Claude), por delegação explícita do discente
(Kauan Divino Pouso Mariano, mensagem de 30/11/2026: "pode prosseguir a execução como achar mais
conveniente em relação a congelar as partes que precisam"). **Revisão da orientação: pendente** —
alterações decorrentes dela serão registradas na §7 como desvios. Commit e hashes: `preregistro.yaml`.
