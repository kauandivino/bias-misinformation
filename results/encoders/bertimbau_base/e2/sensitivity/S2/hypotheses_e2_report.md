# Hipóteses E2 — cenário S2

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.566 | [0.553, 0.578] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.172 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, selau_pfn | suportada |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.733 | 0.724 | 0.743 |
| B1 | macro_f1 | 0.724 | 0.716 | 0.733 |
| B4 | auroc | 0.566 | 0.553 | 0.578 |
| B4 | macro_f1 | 0.700 | 0.690 | 0.711 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.666 | 0.549 | 0.118 | 0.099 | 0.137 | 0.000 |
| covid19br | auroc | 0.741 | 0.625 | 0.116 | 0.103 | 0.130 | 0.000 |
| fakebr | macro_f1 | 0.912 | 0.635 | 0.276 | 0.265 | 0.288 | 0.000 |
| fakebr | auroc | 0.981 | 0.706 | 0.275 | 0.263 | 0.286 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.644 | 0.545 | 0.099 | 0.087 | 0.112 | 0.000 |
| fakewhatsapp_br | auroc | 0.718 | 0.580 | 0.138 | 0.127 | 0.148 | 0.000 |
| selau_pfn | macro_f1 | 0.601 | 0.407 | 0.195 | 0.187 | 0.203 | 0.000 |
| selau_pfn | auroc | 0.744 | 0.563 | 0.180 | 0.169 | 0.191 | 0.000 |
