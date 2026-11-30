# Hipóteses E2 — cenário S1

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.598 | [0.585, 0.609] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.189 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.764 | 0.755 | 0.773 |
| B1 | macro_f1 | 0.669 | 0.662 | 0.677 |
| B4 | auroc | 0.598 | 0.585 | 0.609 |
| B4 | macro_f1 | 0.635 | 0.625 | 0.646 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.701 | 0.418 | 0.283 | 0.262 | 0.304 | 0.000 |
| covid19br | auroc | 0.789 | 0.626 | 0.163 | 0.143 | 0.184 | 0.000 |
| fakebr | macro_f1 | 0.881 | 0.658 | 0.223 | 0.212 | 0.234 | 0.000 |
| fakebr | auroc | 0.955 | 0.724 | 0.231 | 0.221 | 0.241 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.682 | 0.453 | 0.229 | 0.216 | 0.244 | 0.000 |
| fakewhatsapp_br | auroc | 0.751 | 0.577 | 0.174 | 0.161 | 0.187 | 0.000 |
| llm4br300 | macro_f1 | 0.956 | 0.939 | 0.017 | -0.004 | 0.037 | 0.112 |
| llm4br300 | auroc | 0.994 | 0.987 | 0.007 | 0.003 | 0.014 | 0.000 |
| selau_pfn | macro_f1 | 0.569 | 0.377 | 0.192 | 0.181 | 0.204 | 0.000 |
| selau_pfn | auroc | 0.733 | 0.631 | 0.101 | 0.087 | 0.115 | 0.000 |
