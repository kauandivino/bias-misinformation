# Hipóteses E2 — cenário main

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.587 | [0.574, 0.600] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.138 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | inconclusiva |
| H3B | 0.569 | por fold em h3b_folds | algum fold elegível com AUROC < 0,5 (Holm, α=0.05) | não suportada |
| H3C | 0.004 | [0.002, 0.007] | descritiva: macro-F1(R) − macro-F1(RG) > 0 com IC excluindo 0 | descritiva |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.750 | 0.740 | 0.759 |
| B1 | macro_f1 | 0.741 | 0.732 | 0.751 |
| B2 | auroc | 0.642 | 0.630 | 0.654 |
| B2 | macro_f1 | 0.634 | 0.621 | 0.647 |
| B4 | auroc | 0.587 | 0.574 | 0.600 |
| B4 | macro_f1 | 0.720 | 0.708 | 0.732 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.658 | 0.522 | 0.136 | 0.115 | 0.158 | 0.000 |
| covid19br | auroc | 0.733 | 0.618 | 0.115 | 0.100 | 0.129 | 0.000 |
| fakebr | macro_f1 | 0.910 | 0.602 | 0.308 | 0.297 | 0.319 | 0.000 |
| fakebr | auroc | 0.983 | 0.734 | 0.249 | 0.237 | 0.259 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.641 | 0.545 | 0.096 | 0.082 | 0.110 | 0.000 |
| fakewhatsapp_br | auroc | 0.705 | 0.604 | 0.101 | 0.092 | 0.111 | 0.000 |
| llm4br300 | macro_f1 | 0.783 | 0.800 | -0.018 | -0.056 | 0.023 | 0.384 |
| llm4br300 | auroc | 0.934 | 0.918 | 0.016 | 0.000 | 0.032 | 0.052 |
| selau_pfn | macro_f1 | 0.602 | 0.434 | 0.168 | 0.161 | 0.176 | 0.000 |
| selau_pfn | auroc | 0.745 | 0.569 | 0.177 | 0.166 | 0.186 | 0.000 |
