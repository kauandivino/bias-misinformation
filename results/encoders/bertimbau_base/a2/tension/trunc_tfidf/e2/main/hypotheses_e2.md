| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2 | 0.534 | [0.520, 0.547] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A | 0.194 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |
| H3B | 0.588 | por fold em h3b_folds | algum fold elegível com AUROC < 0,5 (Holm, α=0.05) | não suportada |
| H3C | 0.028 | [0.024, 0.031] | descritiva: macro-F1(R) − macro-F1(RG) > 0 com IC excluindo 0 | descritiva |
