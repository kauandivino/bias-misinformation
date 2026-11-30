# Hipóteses E2 — cenário S4

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.499 | [0.485, 0.512] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | inconclusiva |
| H3A | 0.182 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.700 | 0.690 | 0.710 |
| B1 | macro_f1 | 0.668 | 0.660 | 0.677 |
| B4 | auroc | 0.499 | 0.485 | 0.512 |
| B4 | macro_f1 | 0.631 | 0.620 | 0.641 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.711 | 0.448 | 0.264 | 0.243 | 0.286 | 0.000 |
| covid19br | auroc | 0.797 | 0.693 | 0.104 | 0.086 | 0.123 | 0.000 |
| fakebr | macro_f1 | 0.875 | 0.668 | 0.207 | 0.196 | 0.218 | 0.000 |
| fakebr | auroc | 0.952 | 0.736 | 0.216 | 0.206 | 0.226 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.684 | 0.462 | 0.222 | 0.209 | 0.236 | 0.000 |
| fakewhatsapp_br | auroc | 0.748 | 0.604 | 0.145 | 0.134 | 0.157 | 0.000 |
| llm4br300 | macro_f1 | 0.955 | 0.938 | 0.017 | -0.003 | 0.038 | 0.090 |
| llm4br300 | auroc | 0.993 | 0.987 | 0.006 | 0.002 | 0.012 | 0.000 |
| selau_pfn | macro_f1 | 0.611 | 0.412 | 0.199 | 0.190 | 0.208 | 0.000 |
| selau_pfn | auroc | 0.737 | 0.625 | 0.112 | 0.102 | 0.122 | 0.000 |
