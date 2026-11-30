# E0b — Auditoria direta do FakenewsBR publicado (Hugging Face)

- **Data:** 2026-11-30 · **Estudo:** E0 (descritivo) · **Status:** confirmado
- **Arquivo auditado:** `kauandivino/FakenewsBR`, revisão `e30191221ccc…`, `FakenewsBR_factchecked.csv`
  (51.205 linhas × 17 colunas; SHA-256 em `configs/sources.lock.json`)
- **Resultados:** `results/e0/release/` (estágio `reconcile`, com `_run.json`)
- **Confirma:** E0-F1 (dupla ingestão), E0-F2 (rótulo nos metadados), E0-F3 (metatexto no LLM4BR), E0-F5 (MuMiN-PT ⊂ Selau)

## Resumo
1. **Dupla ingestão confirmada.** O arquivo publicado contém, como `dataset_name` distintos,
   `Fake.br` e `Fake.br_raw`, `COVID19.BR` e `COVID19.BR_raw`, `MuMiN-PT` e `MuMiN-PT_raw`
   (`release_composition`). Os textos se repetem entre as versões: 7.160 (Fake.br), 1.921 (COVID19.BR)
   e 1.392 (MuMiN-PT) textos compartilhados (`release_duplicates_shared_pairs`).
2. **23,8% das linhas (12.178) são duplicatas exatas** (texto normalizado) de outra linha.
3. **Um split aleatório ingênuo do corpus publicado põe 37,1% do teste com cópia idêntica no treino**
   (5 folds estratificados por rótulo; média) — **79–81%** nos subconjuntos do Fake.br e
   **91–94%** nos do MuMiN-PT (`release_naive_split_leakage`). Qualquer resultado reportado com
   split aleatório sobre o FakenewsBR publicado mede, em boa parte, memorização.
4. **Rótulo nos metadados confirmado.** `dataset_name` (e `source_description`) assume os valores
   `fakes` (20.364 falsas, 0 verdadeiras) e `true` (0 falsas, 2.717 verdadeiras): 45,1% das linhas
   têm um valor de metadado puro em rótulo. Prever o rótulo pelo majoritário de `dataset_name`
   alcança macro-F1 **0,710** (acurácia 0,761), contra 0,407 do "sempre falsa"
   (`release_metadata_leakage`). `source_type` traz "tweets with only true info" (100% verdadeiras),
   "tweets" para o Fake.br processado e "news" para COVID19.BR e MuMiN-PT.
5. **Metatexto no LLM4BR confirmado:** 84,5% das falsas trazem linguagem de veredito e 54,7% a
   moldura de checador (6,6% e 2,6% nas verdadeiras); mediana de 3.384 caracteres
   (`release_llm4br_metatext`).
6. **MuMiN-PT ⊂ Selau:** 1.135 textos do MuMiN-PT (em cada versão) aparecem também em `fakes` e 36
   em `true`; somando a dupla ingestão, cada alegação do MuMiN-PT pode aparecer até 3 vezes.
7. **Conflitos de rótulo** em grupos de texto idêntico: 23 linhas em cada versão do MuMiN-PT, 20 em
   cada versão do COVID19.BR, 20 em `fakes`, 8 em `true` (`release_duplicates_by_dataset_name`).
8. **Cobertura cruzada:** 97–99,9% dos textos de cada subconjunto publicado estão no nosso corpus
   auditado; a exceção é o LLM4BR (50,8%: só as verdadeiras), porque o publicado usa o artigo de
   checagem como texto das falsas (`release_coverage_by_audited_corpus`).

## Implicações
- O corpus auditado (reconstruído das fontes primárias) está justificado: ele contém praticamente
  todo o conteúdo do publicado, sem a duplicação, sem os metadados com rótulo e com o texto correto
  do LLM4BR.
- Errata sugerida para o FakenewsBR v1.1 (ver E0 §5): uma versão por corpus; `Texto_Original` no
  LLM4BR; `dataset_name`/`source_type` corrigidos; splits agrupados publicados; aviso explícito
  sobre o vazamento de splits aleatórios (achado 3).
- Para a dissertação: o achado 3 é, por si, um resultado publicável sobre avaliação em corpora
  integrados de desinformação em português ("integração sem deduplicação entre versões infla
  métricas por memorização").
