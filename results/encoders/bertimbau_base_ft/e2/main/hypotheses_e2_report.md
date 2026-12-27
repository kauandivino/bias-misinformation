# Hipóteses E2 — cenário main

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.553 | [0.544, 0.562] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.240 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.626 | 0.619 | 0.633 |
| B1 | macro_f1 | 0.587 | 0.581 | 0.594 |
| B4 | auroc | 0.553 | 0.544 | 0.562 |
| B4 | macro_f1 | 0.644 | 0.636 | 0.652 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.734 | 0.419 | 0.315 | 0.295 | 0.335 | 0.000 |
| covid19br | auroc | 0.838 | 0.744 | 0.094 | 0.077 | 0.112 | 0.000 |
| fakebr | macro_f1 | 0.986 | 0.624 | 0.362 | 0.351 | 0.374 | 0.000 |
| fakebr | auroc | 0.998 | 0.752 | 0.246 | 0.235 | 0.257 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.739 | 0.424 | 0.314 | 0.302 | 0.327 | 0.000 |
| fakewhatsapp_br | auroc | 0.819 | 0.696 | 0.123 | 0.109 | 0.136 | 0.000 |
| llm4br300 | macro_f1 | 0.956 | 0.939 | 0.017 | -0.004 | 0.041 | 0.110 |
| llm4br300 | auroc | 0.990 | 0.976 | 0.014 | 0.005 | 0.026 | 0.000 |
| selau_pfn | macro_f1 | 0.666 | 0.473 | 0.193 | 0.184 | 0.203 | 0.000 |
| selau_pfn | auroc | 0.831 | 0.611 | 0.220 | 0.210 | 0.230 | 0.000 |
