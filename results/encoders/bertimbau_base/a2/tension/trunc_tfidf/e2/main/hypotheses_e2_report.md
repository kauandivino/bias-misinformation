# Hipóteses E2 — cenário main

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.534 | [0.520, 0.547] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.194 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |
| H3B | 0.588 | por fold em h3b_folds | algum fold elegível com AUROC < 0,5 (Holm, α=0.05) | não suportada |
| H3C | 0.028 | [0.024, 0.031] | descritiva: macro-F1(R) − macro-F1(RG) > 0 com IC excluindo 0 | descritiva |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.741 | 0.732 | 0.752 |
| B1 | macro_f1 | 0.696 | 0.687 | 0.705 |
| B2 | auroc | 0.584 | 0.572 | 0.596 |
| B2 | macro_f1 | 0.407 | 0.394 | 0.419 |
| B4 | auroc | 0.534 | 0.520 | 0.547 |
| B4 | macro_f1 | 0.660 | 0.648 | 0.671 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.679 | 0.400 | 0.279 | 0.256 | 0.300 | 0.000 |
| covid19br | auroc | 0.786 | 0.663 | 0.123 | 0.102 | 0.144 | 0.000 |
| fakebr | macro_f1 | 0.885 | 0.674 | 0.211 | 0.200 | 0.222 | 0.000 |
| fakebr | auroc | 0.957 | 0.738 | 0.219 | 0.210 | 0.229 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.669 | 0.436 | 0.233 | 0.219 | 0.247 | 0.000 |
| fakewhatsapp_br | auroc | 0.747 | 0.621 | 0.127 | 0.113 | 0.139 | 0.000 |
| llm4br300 | macro_f1 | 0.901 | 0.859 | 0.042 | 0.005 | 0.085 | 0.030 |
| llm4br300 | auroc | 0.979 | 0.963 | 0.017 | 0.004 | 0.038 | 0.000 |
| selau_pfn | macro_f1 | 0.614 | 0.408 | 0.206 | 0.197 | 0.215 | 0.000 |
| selau_pfn | auroc | 0.751 | 0.624 | 0.127 | 0.117 | 0.137 | 0.000 |
