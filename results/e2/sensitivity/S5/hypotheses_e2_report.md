# Hipóteses E2 — cenário S5

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.571 | [0.558, 0.583] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.157 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.692 | 0.684 | 0.701 |
| B1 | macro_f1 | 0.640 | 0.634 | 0.648 |
| B4 | auroc | 0.571 | 0.558 | 0.583 |
| B4 | macro_f1 | 0.632 | 0.623 | 0.642 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.681 | 0.403 | 0.278 | 0.257 | 0.299 | 0.000 |
| covid19br | auroc | 0.771 | 0.605 | 0.166 | 0.145 | 0.186 | 0.000 |
| fakebr | macro_f1 | 0.943 | 0.813 | 0.130 | 0.122 | 0.139 | 0.000 |
| fakebr | auroc | 0.993 | 0.913 | 0.080 | 0.075 | 0.086 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.661 | 0.433 | 0.228 | 0.215 | 0.241 | 0.000 |
| fakewhatsapp_br | auroc | 0.735 | 0.581 | 0.154 | 0.142 | 0.166 | 0.000 |
| llm4br300 | macro_f1 | 0.952 | 0.939 | 0.014 | -0.000 | 0.031 | 0.138 |
| llm4br300 | auroc | 0.992 | 0.982 | 0.010 | 0.004 | 0.016 | 0.000 |
| selau_pfn | macro_f1 | 0.622 | 0.485 | 0.137 | 0.128 | 0.146 | 0.000 |
| selau_pfn | auroc | 0.756 | 0.578 | 0.179 | 0.168 | 0.189 | 0.000 |
