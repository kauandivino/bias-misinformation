# Hipóteses E2 — cenário S3

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.581 | [0.569, 0.593] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.140 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | inconclusiva |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.730 | 0.719 | 0.740 |
| B1 | macro_f1 | 0.724 | 0.715 | 0.734 |
| B4 | auroc | 0.581 | 0.569 | 0.593 |
| B4 | macro_f1 | 0.704 | 0.692 | 0.716 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.668 | 0.549 | 0.119 | 0.101 | 0.138 | 0.000 |
| covid19br | auroc | 0.742 | 0.627 | 0.115 | 0.102 | 0.130 | 0.000 |
| fakebr | macro_f1 | 0.908 | 0.609 | 0.299 | 0.287 | 0.309 | 0.000 |
| fakebr | auroc | 0.981 | 0.737 | 0.243 | 0.233 | 0.253 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.643 | 0.545 | 0.098 | 0.085 | 0.111 | 0.000 |
| fakewhatsapp_br | auroc | 0.716 | 0.578 | 0.138 | 0.129 | 0.149 | 0.000 |
| llm4br300 | macro_f1 | 0.893 | 0.879 | 0.013 | -0.011 | 0.039 | 0.336 |
| llm4br300 | auroc | 0.941 | 0.928 | 0.014 | 0.001 | 0.026 | 0.042 |
| selau_pfn | macro_f1 | 0.602 | 0.433 | 0.169 | 0.162 | 0.177 | 0.000 |
| selau_pfn | auroc | 0.745 | 0.560 | 0.184 | 0.174 | 0.195 | 0.000 |
