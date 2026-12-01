# Hipóteses E2 — cenário S4

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.561 | [0.548, 0.573] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.136 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | inconclusiva |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.706 | 0.696 | 0.716 |
| B1 | macro_f1 | 0.713 | 0.704 | 0.723 |
| B4 | auroc | 0.561 | 0.548 | 0.573 |
| B4 | macro_f1 | 0.699 | 0.687 | 0.711 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.671 | 0.555 | 0.116 | 0.096 | 0.136 | 0.000 |
| covid19br | auroc | 0.750 | 0.635 | 0.115 | 0.101 | 0.130 | 0.000 |
| fakebr | macro_f1 | 0.913 | 0.614 | 0.300 | 0.289 | 0.311 | 0.000 |
| fakebr | auroc | 0.982 | 0.735 | 0.246 | 0.236 | 0.256 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.653 | 0.542 | 0.111 | 0.097 | 0.124 | 0.000 |
| fakewhatsapp_br | auroc | 0.717 | 0.577 | 0.141 | 0.131 | 0.151 | 0.000 |
| llm4br300 | macro_f1 | 0.892 | 0.900 | -0.008 | -0.036 | 0.017 | 0.530 |
| llm4br300 | auroc | 0.944 | 0.935 | 0.010 | -0.003 | 0.022 | 0.136 |
| selau_pfn | macro_f1 | 0.595 | 0.436 | 0.159 | 0.151 | 0.167 | 0.000 |
| selau_pfn | auroc | 0.733 | 0.568 | 0.165 | 0.154 | 0.175 | 0.000 |
