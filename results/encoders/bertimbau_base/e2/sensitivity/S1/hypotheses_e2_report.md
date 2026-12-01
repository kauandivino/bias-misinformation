# Hipóteses E2 — cenário S1

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.647 | [0.636, 0.658] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.152 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.772 | 0.762 | 0.781 |
| B1 | macro_f1 | 0.705 | 0.697 | 0.713 |
| B4 | auroc | 0.647 | 0.636 | 0.658 |
| B4 | macro_f1 | 0.692 | 0.681 | 0.702 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.671 | 0.539 | 0.132 | 0.112 | 0.152 | 0.000 |
| covid19br | auroc | 0.745 | 0.608 | 0.137 | 0.122 | 0.152 | 0.000 |
| fakebr | macro_f1 | 0.913 | 0.587 | 0.326 | 0.315 | 0.337 | 0.000 |
| fakebr | auroc | 0.982 | 0.716 | 0.266 | 0.255 | 0.277 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.655 | 0.561 | 0.094 | 0.082 | 0.107 | 0.000 |
| fakewhatsapp_br | auroc | 0.722 | 0.593 | 0.129 | 0.120 | 0.139 | 0.000 |
| llm4br300 | macro_f1 | 0.897 | 0.877 | 0.020 | -0.001 | 0.041 | 0.076 |
| llm4br300 | auroc | 0.940 | 0.923 | 0.016 | 0.004 | 0.029 | 0.014 |
| selau_pfn | macro_f1 | 0.567 | 0.380 | 0.186 | 0.176 | 0.195 | 0.000 |
| selau_pfn | auroc | 0.725 | 0.556 | 0.169 | 0.152 | 0.186 | 0.000 |
