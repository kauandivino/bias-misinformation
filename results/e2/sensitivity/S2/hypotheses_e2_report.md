# Hipóteses E2 — cenário S2

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.519 | [0.506, 0.532] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.240 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, selau_pfn | suportada |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.722 | 0.713 | 0.731 |
| B1 | macro_f1 | 0.677 | 0.669 | 0.686 |
| B4 | auroc | 0.519 | 0.506 | 0.532 |
| B4 | macro_f1 | 0.642 | 0.630 | 0.652 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.695 | 0.434 | 0.261 | 0.241 | 0.283 | 0.000 |
| covid19br | auroc | 0.794 | 0.676 | 0.119 | 0.101 | 0.137 | 0.000 |
| fakebr | macro_f1 | 0.880 | 0.620 | 0.260 | 0.249 | 0.273 | 0.000 |
| fakebr | auroc | 0.954 | 0.708 | 0.246 | 0.235 | 0.256 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.683 | 0.467 | 0.216 | 0.202 | 0.230 | 0.000 |
| fakewhatsapp_br | auroc | 0.754 | 0.601 | 0.153 | 0.141 | 0.166 | 0.000 |
| selau_pfn | macro_f1 | 0.612 | 0.390 | 0.223 | 0.214 | 0.232 | 0.000 |
| selau_pfn | auroc | 0.751 | 0.627 | 0.124 | 0.114 | 0.134 | 0.000 |
