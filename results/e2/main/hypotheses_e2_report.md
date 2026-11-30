# Hipóteses E2 — cenário main

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.521 | [0.506, 0.534] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.179 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |
| H3B | 0.588 | por fold em h3b_folds | algum fold elegível com AUROC < 0,5 (Holm, α=0.05) | não suportada |
| H3C | 0.030 | [0.026, 0.033] | descritiva: macro-F1(R) − macro-F1(RG) > 0 com IC excluindo 0 | descritiva |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.719 | 0.709 | 0.728 |
| B1 | macro_f1 | 0.677 | 0.669 | 0.686 |
| B2 | auroc | 0.570 | 0.558 | 0.581 |
| B2 | macro_f1 | 0.431 | 0.419 | 0.444 |
| B4 | auroc | 0.521 | 0.506 | 0.534 |
| B4 | macro_f1 | 0.645 | 0.634 | 0.656 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.695 | 0.442 | 0.253 | 0.232 | 0.274 | 0.000 |
| covid19br | auroc | 0.793 | 0.675 | 0.117 | 0.100 | 0.135 | 0.000 |
| fakebr | macro_f1 | 0.879 | 0.673 | 0.207 | 0.196 | 0.217 | 0.000 |
| fakebr | auroc | 0.954 | 0.735 | 0.219 | 0.210 | 0.228 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.680 | 0.472 | 0.207 | 0.194 | 0.221 | 0.000 |
| fakewhatsapp_br | auroc | 0.751 | 0.599 | 0.152 | 0.141 | 0.164 | 0.000 |
| llm4br300 | macro_f1 | 0.959 | 0.939 | 0.020 | 0.003 | 0.041 | 0.036 |
| llm4br300 | auroc | 0.993 | 0.987 | 0.006 | 0.002 | 0.012 | 0.000 |
| selau_pfn | macro_f1 | 0.614 | 0.408 | 0.206 | 0.197 | 0.215 | 0.000 |
| selau_pfn | auroc | 0.751 | 0.624 | 0.127 | 0.117 | 0.137 | 0.000 |
