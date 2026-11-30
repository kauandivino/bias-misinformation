# Hipóteses E2 — cenário S3

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.537 | [0.525, 0.550] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.177 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.718 | 0.708 | 0.730 |
| B1 | macro_f1 | 0.676 | 0.668 | 0.684 |
| B4 | auroc | 0.537 | 0.525 | 0.550 |
| B4 | macro_f1 | 0.645 | 0.635 | 0.655 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.693 | 0.442 | 0.251 | 0.231 | 0.273 | 0.000 |
| covid19br | auroc | 0.793 | 0.676 | 0.118 | 0.099 | 0.137 | 0.000 |
| fakebr | macro_f1 | 0.880 | 0.674 | 0.206 | 0.196 | 0.217 | 0.000 |
| fakebr | auroc | 0.954 | 0.736 | 0.217 | 0.209 | 0.227 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.680 | 0.474 | 0.206 | 0.194 | 0.219 | 0.000 |
| fakewhatsapp_br | auroc | 0.752 | 0.600 | 0.151 | 0.139 | 0.163 | 0.000 |
| llm4br300 | macro_f1 | 0.956 | 0.939 | 0.017 | -0.000 | 0.037 | 0.124 |
| llm4br300 | auroc | 0.993 | 0.987 | 0.006 | 0.002 | 0.012 | 0.000 |
| selau_pfn | macro_f1 | 0.615 | 0.409 | 0.206 | 0.197 | 0.216 | 0.000 |
| selau_pfn | auroc | 0.752 | 0.622 | 0.129 | 0.120 | 0.140 | 0.000 |
