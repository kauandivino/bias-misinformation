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
| 2026-12-01 | A2 (E4, BERTimbau congelado + brechas do A1) | [2026-12-01_A2_E4_camadas_apagamento.md](2026-12-01_A2_E4_camadas_apagamento.md) | Confirmatório: H5·C suportada — apagar a fonte (LEACE condicional) tira do detector a ordenação de coleções, melhora a ordenação dentro das fontes (0,78 → 0,80) e o LODO em 5 de 6 fontes; a vantagem do B4 com BERT vem da ordenação entre coleções; modelos só de proveniência ordenam abaixo do acaso dentro das fontes; grade de C e truncamento não mudam decisões; no LODO o BERT ordena pior por fold (−0,035) |
| 2026-12-26 | A3 (ajuste fino do BERTimbau) | [2026-12-26_A3_ajuste_fino.md](2026-12-26_A3_ajuste_fino.md) | Confirmatório: PSR 0,55 também no modelo ajustado; o ajuste fino codifica mais a fonte; fora da fonte o AUROC sobe e o macro-F1 cai |
| 2026-12-27 | A4 (calibração e limiar) | [2026-12-27_A4_calibracao_limiar.md](2026-12-27_A4_calibracao_limiar.md) | Confirmatório: ≈44% da queda fora da fonte é limiar; EM sem rótulos piora; 50 rótulos fecham a lacuna de limiar |
| 2026-12-28 | A5 (mitigação no treino) | [2026-12-28_A5_mitigacao_treino.md](2026-12-28_A5_mitigacao_treino.md) | Confirmatório: reponderação e PoE melhoram o AUROC fora da fonte (+0,026 e +0,035) sem custo dentro dela; adversário e Group DRO refutados |
| 2026-12-29 | A6 (mitigação + poucos rótulos) | [2026-12-29_A6_mitigacao_mais_rotulos.md](2026-12-29_A6_mitigacao_mais_rotulos.md) | Mitigação e rótulos se somam (PoE + 50 rótulos: 0,709 contra 0,586), mas o ganho da mitigação é pequeno (+0,027, inconclusivo) e treinar só nos 50 rótulos locais rende mais (0,749): receita completa refutada |
| 2026-12-29 | A7 (mitigado e rótulos juntos) | [2026-12-29_A7_mitigado_e_rotulos_juntos.md](2026-12-29_A7_mitigado_e_rotulos_juntos.md) | Com 50 rótulos locais, acrescentar o escore do detector não traz ganho (+0,001; H9a refutada) e a mitigação deixa de importar (H9c refutada); treinar sobre os dois supera só ajustar o limiar (+0,041 a +0,048; H9b). Exploratório: somar os escores ajuda com ≈20 rótulos |
| 2026-12-29 | A8, parte L (soma em detectores lineares) | [2026-12-29_A8L_soma_detectores_lineares.md](2026-12-29_A8L_soma_detectores_lineares.md) | Com 20 rótulos, a soma supera o detector (+0,062; H10b suportada) e só os rótulos (+0,020; H10a inconclusiva, direção positiva); mitigação na soma abaixo do tamanho de interesse (H10c refutada). |
| 2026-12-30 | A8, parte G (soma em detectores ajustados) | [2026-12-30_A8G_soma_detectores_ajustados.md](2026-12-30_A8G_soma_detectores_ajustados.md) | Confirmatório: com 20 rótulos, a soma supera só os rótulos (+0,025) e o detector (+0,032) em BERTimbau, XLM-R e RoBERTaCrawlPT; o ganho sobre só os rótulos depende da fonte; mitigação na soma (H10c) e representação interna (H11) refutadas |
| 2026-12-30 | A9, parte L (soma em fontes nunca usadas, detectores lineares) | [2026-12-30_A9L_soma_fontes_novas_lineares.md](2026-12-30_A9L_soma_fontes_novas_lineares.md) | Confirmatório: em 4 fontes novas, com 20 rótulos, a soma supera o detector (+0,111) mas não só os rótulos (−0,020; H12a refutada); só ganha no WhaVax. PoE supera ERM (+0,042 de AUROC), resultado que depende do BRACE.br. |
| 2026-12-31 | A9, parte G (soma em fontes nunca usadas, detectores ajustados) | [2026-12-31_A9G_soma_fontes_novas_ajustados.md](2026-12-31_A9G_soma_fontes_novas_ajustados.md) | Confirmatório: a soma supera o detector (+0,104) mas perde para só os rótulos (−0,021; H12a refutada); o ganho do A8 não se generaliza. PoE − ERM inconclusivo (+0,019). Um modelo ordena ao contrário no FakeTrue.Br |
| 2026-12-31 | A10, parte L (Estudo 3: efeito de cada artefato, detectores lineares) | [2026-12-31_A10L_artefatos_detectores_lineares.md](2026-12-31_A10L_artefatos_detectores_lineares.md) | Confirmatório: H4 refutada nos lineares. Cortar o comprimento custa 0,088, mas não mais que o placebo; metatexto, plataforma e entidades pesam menos de 0,03 cada. Tirar marcas de plataforma piora fora da fonte |
| 2026-12-31 | Panorama E0–A10L | [2026-12-31_panorama_geral.md](2026-12-31_panorama_geral.md) | Síntese por pergunta de pesquisa e por hipótese: o que está suportado, refutado, inconclusivo e aberto |
