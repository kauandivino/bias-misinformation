# Hipóteses E2 — cenário main

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.583 | [0.570, 0.594] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.135 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | inconclusiva |
| H3B | 0.569 | por fold em h3b_folds | algum fold elegível com AUROC < 0,5 (Holm, α=0.05) | não suportada |
| H3C | 0.006 | [0.003, 0.008] | descritiva: macro-F1(R) − macro-F1(RG) > 0 com IC excluindo 0 | descritiva |

## PSR (RG agrupado)

| b_prov | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| B1 | auroc | 0.729 | 0.720 | 0.739 |
| B1 | macro_f1 | 0.726 | 0.718 | 0.736 |
| B2 | auroc | 0.622 | 0.610 | 0.634 |
| B2 | macro_f1 | 0.637 | 0.624 | 0.650 |
| B4 | auroc | 0.583 | 0.570 | 0.594 |
| B4 | macro_f1 | 0.706 | 0.694 | 0.716 |

## H3a por fonte

| source | metric | id_rg | ood_lodo | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.666 | 0.550 | 0.116 | 0.098 | 0.135 | 0.000 |
| covid19br | auroc | 0.742 | 0.627 | 0.115 | 0.101 | 0.129 | 0.000 |
| fakebr | macro_f1 | 0.905 | 0.605 | 0.300 | 0.289 | 0.310 | 0.000 |
| fakebr | auroc | 0.981 | 0.738 | 0.242 | 0.232 | 0.253 | 0.000 |
| fakewhatsapp_br | macro_f1 | 0.641 | 0.543 | 0.098 | 0.085 | 0.111 | 0.000 |
| fakewhatsapp_br | auroc | 0.715 | 0.578 | 0.137 | 0.127 | 0.147 | 0.000 |
| llm4br300 | macro_f1 | 0.893 | 0.900 | -0.008 | -0.032 | 0.016 | 0.492 |
| llm4br300 | auroc | 0.944 | 0.934 | 0.010 | -0.003 | 0.024 | 0.142 |
| selau_pfn | macro_f1 | 0.601 | 0.434 | 0.168 | 0.160 | 0.175 | 0.000 |
| selau_pfn | auroc | 0.745 | 0.569 | 0.176 | 0.166 | 0.186 | 0.000 |
