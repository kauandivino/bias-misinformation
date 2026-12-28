# A5 — mitigação do atalho de proveniência durante o treino

Todas as diferenças são método − ERM (o ajuste do A3, mesma semente por fold; no LODO, média de 3 sementes). IC das decisões: Bonferroni em 4 métodos, bootstrap dos itens + variabilidade entre sementes.

## Decisões

| hipotese | metodo | estatistica | metodo_valor | erm_valor | estimativa | ic_low | ic_high | dp_semente | nivel | criterio | decisao |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H7a·rw | rw | Δ AUROC fora da fonte (média de 5 fontes), método − ERM | 0.779 | 0.753 | 0.026 | 0.007 | 0.044 | 0.007 | 0.988 | >= 0.02 e IC inf > 0; refutação se IC sup < 0.02 | suportada |
| H7a·poe | poe | Δ AUROC fora da fonte (média de 5 fontes), método − ERM | 0.788 | 0.753 | 0.035 | 0.014 | 0.052 | 0.007 | 0.988 | >= 0.02 e IC inf > 0; refutação se IC sup < 0.02 | suportada |
| H7a·adv | adv | Δ AUROC fora da fonte (média de 5 fontes), método − ERM | 0.748 | 0.753 | -0.006 | -0.026 | 0.013 | 0.007 | 0.988 | >= 0.02 e IC inf > 0; refutação se IC sup < 0.02 | refutada |
| H7a·dro | dro | Δ AUROC fora da fonte (média de 5 fontes), método − ERM | 0.747 | 0.753 | -0.006 | -0.024 | 0.014 | 0.007 | 0.988 | >= 0.02 e IC inf > 0; refutação se IC sup < 0.02 | refutada |
| H7b·rw | rw | Δ AUROC intrafonte no RG (média de 5 folds), método − ERM (não inferioridade) | 0.864 | 0.867 | -0.003 | -0.006 | -0.000 | 0.001 | 0.988 | IC inf >= −0.02; refutação se IC sup < −0.02 | suportada |
| H7b·poe | poe | Δ AUROC intrafonte no RG (média de 5 folds), método − ERM (não inferioridade) | 0.865 | 0.867 | -0.002 | -0.006 | 0.001 | 0.001 | 0.988 | IC inf >= −0.02; refutação se IC sup < −0.02 | suportada |
| H7b·adv | adv | Δ AUROC intrafonte no RG (média de 5 folds), método − ERM (não inferioridade) | 0.858 | 0.867 | -0.009 | -0.013 | -0.004 | 0.001 | 0.988 | IC inf >= −0.02; refutação se IC sup < −0.02 | suportada |
| H7b·dro | dro | Δ AUROC intrafonte no RG (média de 5 folds), método − ERM (não inferioridade) | 0.865 | 0.867 | -0.002 | -0.005 | 0.002 | 0.001 | 0.988 | IC inf >= −0.02; refutação se IC sup < −0.02 | suportada |
| H7c·rw | rw | Δ macro-F1 (0,5) fora da fonte (média de 5 fontes), método − ERM | 0.596 | 0.586 | 0.010 | -0.014 | 0.033 | 0.009 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | inconclusiva |
| H7c·poe | poe | Δ macro-F1 (0,5) fora da fonte (média de 5 fontes), método − ERM | 0.597 | 0.586 | 0.011 | -0.014 | 0.034 | 0.009 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | inconclusiva |
| H7c·adv | adv | Δ macro-F1 (0,5) fora da fonte (média de 5 fontes), método − ERM | 0.545 | 0.586 | -0.041 | -0.068 | -0.015 | 0.009 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | refutada |
| H7c·dro | dro | Δ macro-F1 (0,5) fora da fonte (média de 5 fontes), método − ERM | 0.588 | 0.586 | 0.002 | -0.025 | 0.025 | 0.009 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | refutada |


## Mitigação efetiva (H7a e H7b suportadas)

| metodo | H7a | H7b | H7c | mitigacao_efetiva |
|---|---|---|---|---|
| rw | suportada | suportada | inconclusiva | suportada |
| poe | suportada | suportada | inconclusiva | suportada |
| adv | refutada | suportada | refutada | refutada |
| dro | refutada | suportada | refutada | refutada |


## R5 — por fonte (LODO)

| fonte | metrica | metodo | metodo_valor | erm_media_sementes | dp_semente_erm | delta | ic_low | ic_high | leitura |
|---|---|---|---|---|---|---|---|---|---|
| covid19br | auroc | rw | 0.751 | 0.748 | 0.003 | 0.003 | -0.009 | 0.016 | compatível com igualdade |
| covid19br | auroc | poe | 0.782 | 0.748 | 0.003 | 0.035 | 0.022 | 0.048 | melhora |
| covid19br | auroc | adv | 0.772 | 0.748 | 0.003 | 0.024 | 0.003 | 0.047 | melhora |
| covid19br | auroc | dro | 0.746 | 0.748 | 0.003 | -0.002 | -0.017 | 0.013 | compatível com igualdade |
| covid19br | macro_f1 | rw | 0.477 | 0.428 | 0.015 | 0.049 | 0.012 | 0.086 | melhora |
| covid19br | macro_f1 | poe | 0.508 | 0.428 | 0.015 | 0.080 | 0.041 | 0.115 | melhora |
| covid19br | macro_f1 | adv | 0.394 | 0.428 | 0.015 | -0.035 | -0.073 | 0.004 | compatível com igualdade |
| covid19br | macro_f1 | dro | 0.411 | 0.428 | 0.015 | -0.017 | -0.055 | 0.020 | compatível com igualdade |
| fakebr | auroc | rw | 0.826 | 0.744 | 0.023 | 0.082 | 0.030 | 0.134 | melhora |
| fakebr | auroc | poe | 0.823 | 0.744 | 0.023 | 0.080 | 0.027 | 0.134 | melhora |
| fakebr | auroc | adv | 0.749 | 0.744 | 0.023 | 0.005 | -0.050 | 0.059 | compatível com igualdade |
| fakebr | auroc | dro | 0.765 | 0.744 | 0.023 | 0.022 | -0.031 | 0.074 | compatível com igualdade |
| fakebr | macro_f1 | rw | 0.659 | 0.637 | 0.019 | 0.022 | -0.022 | 0.065 | compatível com igualdade |
| fakebr | macro_f1 | poe | 0.657 | 0.637 | 0.019 | 0.020 | -0.024 | 0.064 | compatível com igualdade |
| fakebr | macro_f1 | adv | 0.576 | 0.637 | 0.019 | -0.061 | -0.103 | -0.017 | piora |
| fakebr | macro_f1 | dro | 0.706 | 0.637 | 0.019 | 0.069 | 0.025 | 0.115 | melhora |
| fakewhatsapp_br | auroc | rw | 0.696 | 0.687 | 0.011 | 0.010 | -0.016 | 0.035 | compatível com igualdade |
| fakewhatsapp_br | auroc | poe | 0.722 | 0.687 | 0.011 | 0.036 | 0.010 | 0.062 | melhora |
| fakewhatsapp_br | auroc | adv | 0.636 | 0.687 | 0.011 | -0.050 | -0.077 | -0.021 | piora |
| fakewhatsapp_br | auroc | dro | 0.669 | 0.687 | 0.011 | -0.018 | -0.045 | 0.009 | compatível com igualdade |
| fakewhatsapp_br | macro_f1 | rw | 0.446 | 0.452 | 0.024 | -0.006 | -0.058 | 0.051 | compatível com igualdade |
| fakewhatsapp_br | macro_f1 | poe | 0.452 | 0.452 | 0.024 | -0.001 | -0.056 | 0.054 | compatível com igualdade |
| fakewhatsapp_br | macro_f1 | adv | 0.441 | 0.452 | 0.024 | -0.011 | -0.065 | 0.049 | compatível com igualdade |
| fakewhatsapp_br | macro_f1 | dro | 0.474 | 0.452 | 0.024 | 0.022 | -0.034 | 0.076 | compatível com igualdade |
| llm4br300 | auroc | rw | 0.975 | 0.976 | 0.015 | -0.001 | -0.035 | 0.035 | compatível com igualdade |
| llm4br300 | auroc | poe | 0.973 | 0.976 | 0.015 | -0.003 | -0.042 | 0.033 | compatível com igualdade |
| llm4br300 | auroc | adv | 0.934 | 0.976 | 0.015 | -0.042 | -0.084 | -0.000 | piora |
| llm4br300 | auroc | dro | 0.982 | 0.976 | 0.015 | 0.006 | -0.030 | 0.042 | compatível com igualdade |
| llm4br300 | macro_f1 | rw | 0.939 | 0.941 | 0.020 | -0.002 | -0.053 | 0.048 | compatível com igualdade |
| llm4br300 | macro_f1 | poe | 0.925 | 0.941 | 0.020 | -0.016 | -0.069 | 0.033 | compatível com igualdade |
| llm4br300 | macro_f1 | adv | 0.850 | 0.941 | 0.020 | -0.091 | -0.153 | -0.033 | piora |
| llm4br300 | macro_f1 | dro | 0.942 | 0.941 | 0.020 | 0.001 | -0.051 | 0.051 | compatível com igualdade |
| selau_pfn | auroc | rw | 0.648 | 0.612 | 0.005 | 0.036 | 0.024 | 0.047 | melhora |
| selau_pfn | auroc | poe | 0.638 | 0.612 | 0.005 | 0.026 | 0.014 | 0.038 | melhora |
| selau_pfn | auroc | adv | 0.648 | 0.612 | 0.005 | 0.035 | 0.022 | 0.049 | melhora |
| selau_pfn | auroc | dro | 0.574 | 0.612 | 0.005 | -0.038 | -0.050 | -0.025 | piora |
| selau_pfn | macro_f1 | rw | 0.458 | 0.474 | 0.002 | -0.015 | -0.020 | -0.010 | piora |
| selau_pfn | macro_f1 | poe | 0.444 | 0.474 | 0.002 | -0.030 | -0.035 | -0.025 | piora |
| selau_pfn | macro_f1 | adv | 0.463 | 0.474 | 0.002 | -0.011 | -0.016 | -0.005 | piora |
| selau_pfn | macro_f1 | dro | 0.410 | 0.474 | 0.002 | -0.064 | -0.069 | -0.059 | piora |


## R1 — decodificação da fonte na última camada (RG)

| metodo | tarefa | macro_f1 | ic_low | ic_high | delta_vs_erm | delta_ic_low | delta_ic_high | leitura |
|---|---|---|---|---|---|---|---|---|
| erm | src6 | 0.602 | 0.597 | 0.606 |  |  |  |  |
| erm | control | 0.103 | 0.100 | 0.106 |  |  |  |  |
| erm | seletividade (src6 − controle) | 0.499 | 0.493 | 0.504 |  |  |  |  |
| rw | src6 | 0.596 | 0.591 | 0.600 | -0.006 | -0.009 | -0.003 | difere |
| rw | control | 0.102 | 0.100 | 0.105 | -0.000 | -0.004 | 0.003 | compatível com igualdade |
| rw | seletividade (src6 − controle) | 0.493 | 0.488 | 0.498 | -0.006 | -0.011 | -0.001 | difere |
| poe | src6 | 0.593 | 0.589 | 0.598 | -0.008 | -0.012 | -0.005 | difere |
| poe | control | 0.105 | 0.102 | 0.108 | 0.002 | -0.002 | 0.005 | compatível com igualdade |
| poe | seletividade (src6 − controle) | 0.489 | 0.484 | 0.494 | -0.010 | -0.015 | -0.005 | difere |
| adv | src6 | 0.587 | 0.582 | 0.592 | -0.015 | -0.020 | -0.010 | difere |
| adv | control | 0.102 | 0.099 | 0.105 | -0.001 | -0.005 | 0.003 | compatível com igualdade |
| adv | seletividade (src6 − controle) | 0.485 | 0.479 | 0.491 | -0.014 | -0.020 | -0.008 | difere |
| dro | src6 | 0.593 | 0.588 | 0.597 | -0.009 | -0.013 | -0.005 | difere |
| dro | control | 0.104 | 0.101 | 0.107 | 0.001 | -0.003 | 0.005 | compatível com igualdade |
| dro | seletividade (src6 − controle) | 0.489 | 0.484 | 0.494 | -0.010 | -0.015 | -0.006 | difere |


## R2/R4 — medidas no RG agrupado

| metodo | medida | valor | delta_vs_erm | ic_low | ic_high | leitura |
|---|---|---|---|---|---|---|
| erm | within_fold_mean | 0.867 |  |  |  |  |
| erm | auroc | 0.910 |  |  |  |  |
| erm | auc_within | 0.858 |  |  |  |  |
| erm | auc_between | 0.926 |  |  |  |  |
| erm | w_within | 0.243 |  |  |  |  |
| erm | macro_f1 | 0.819 |  |  |  |  |
| erm | eta2 | 0.359 |  |  |  |  |
| erm | worst_group | 0.441 |  |  |  |  |
| rw | within_fold_mean | 0.864 | -0.003 | -0.005 | -0.001 | difere |
| rw | auroc | 0.906 | -0.004 | -0.005 | -0.002 | difere |
| rw | auc_within | 0.858 | 0.001 | -0.002 | 0.003 | compatível com igualdade |
| rw | auc_between | 0.921 | -0.005 | -0.006 | -0.004 | difere |
| rw | w_within | 0.243 | 0.000 | 0.000 | 0.000 | compatível com igualdade |
| rw | macro_f1 | 0.815 | -0.004 | -0.006 | -0.001 | difere |
| rw | eta2 | 0.330 | -0.030 | -0.033 | -0.026 | difere |
| rw | worst_group | 0.577 | 0.136 | 0.122 | 0.151 | difere |
| poe | within_fold_mean | 0.865 | -0.002 | -0.004 | 0.000 | compatível com igualdade |
| poe | auroc | 0.906 | -0.004 | -0.005 | -0.002 | difere |
| poe | auc_within | 0.864 | 0.006 | 0.004 | 0.009 | difere |
| poe | auc_between | 0.919 | -0.007 | -0.009 | -0.005 | difere |
| poe | w_within | 0.243 | 0.000 | 0.000 | 0.000 | compatível com igualdade |
| poe | macro_f1 | 0.811 | -0.008 | -0.011 | -0.005 | difere |
| poe | eta2 | 0.339 | -0.021 | -0.024 | -0.017 | difere |
| poe | worst_group | 0.619 | 0.178 | 0.164 | 0.194 | difere |
| adv | within_fold_mean | 0.858 | -0.009 | -0.012 | -0.005 | difere |
| adv | auroc | 0.880 | -0.030 | -0.033 | -0.027 | difere |
| adv | auc_within | 0.856 | -0.002 | -0.005 | 0.002 | compatível com igualdade |
| adv | auc_between | 0.887 | -0.039 | -0.042 | -0.036 | difere |
| adv | w_within | 0.243 | 0.000 | 0.000 | 0.000 | compatível com igualdade |
| adv | macro_f1 | 0.806 | -0.013 | -0.017 | -0.010 | difere |
| adv | eta2 | 0.144 | -0.216 | -0.222 | -0.209 | difere |
| adv | worst_group | 0.519 | 0.079 | 0.063 | 0.096 | difere |
| dro | within_fold_mean | 0.865 | -0.002 | -0.004 | 0.001 | compatível com igualdade |
| dro | auroc | 0.904 | -0.006 | -0.007 | -0.004 | difere |
| dro | auc_within | 0.864 | 0.007 | 0.004 | 0.009 | difere |
| dro | auc_between | 0.916 | -0.010 | -0.012 | -0.008 | difere |
| dro | w_within | 0.243 | 0.000 | 0.000 | 0.000 | compatível com igualdade |
| dro | macro_f1 | 0.804 | -0.015 | -0.018 | -0.012 | difere |
| dro | eta2 | 0.162 | -0.198 | -0.202 | -0.193 | difere |
| dro | worst_group | 0.604 | 0.163 | 0.149 | 0.178 | difere |


## R3 — decomposição do A4

| contrast | quantity | point | ci_low | ci_high | reading |
|---|---|---|---|---|---|
| rw − erm | drop | -0.013 | -0.020 | -0.007 | difere |
| rw − erm | rank_drop | -0.012 | -0.025 | -0.001 | difere |
| rw − erm | thr_component | -0.001 | -0.012 | 0.012 | compatível com igualdade |
| rw − erm | share_thr | 0.020 | -0.023 | 0.074 | compatível com igualdade |
| rw − erm | ID_FIX | 0.007 | 0.002 | 0.012 | difere |
| rw − erm | ID_O2 | 0.006 | -0.002 | 0.013 | compatível com igualdade |
| rw − erm | OOD_FIX | 0.020 | 0.015 | 0.026 | difere |
| rw − erm | OOD_O2 | 0.018 | 0.010 | 0.027 | difere |
| rw − erm | OOD_K2@50 | 0.016 | 0.007 | 0.024 | difere |
| rw − erm | oracle_gain | -0.003 | -0.011 | 0.008 | compatível com igualdade |
| rw − erm | G_K2@50 | -0.014 | -0.126 | 0.074 | compatível com igualdade |
| poe − erm | drop | -0.014 | -0.021 | -0.008 | difere |
| poe − erm | rank_drop | -0.020 | -0.032 | -0.008 | difere |
| poe − erm | thr_component | 0.006 | -0.007 | 0.018 | compatível com igualdade |
| poe − erm | share_thr | 0.055 | 0.001 | 0.104 | difere |
| poe − erm | ID_FIX | 0.007 | 0.002 | 0.012 | difere |
| poe − erm | ID_O2 | 0.009 | 0.002 | 0.016 | difere |
| poe − erm | OOD_FIX | 0.021 | 0.015 | 0.027 | difere |
| poe − erm | OOD_O2 | 0.029 | 0.018 | 0.038 | difere |
| poe − erm | OOD_K2@50 | 0.025 | 0.017 | 0.033 | difere |
| poe − erm | oracle_gain | 0.008 | -0.004 | 0.018 | compatível com igualdade |
| poe − erm | G_K2@50 | -0.028 | -0.120 | 0.086 | compatível com igualdade |
| adv − erm | drop | 0.022 | 0.011 | 0.032 | difere |
| adv − erm | rank_drop | -0.001 | -0.017 | 0.013 | compatível com igualdade |
| adv − erm | thr_component | 0.023 | 0.006 | 0.041 | difere |
| adv − erm | share_thr | 0.051 | -0.013 | 0.111 | compatível com igualdade |
| adv − erm | ID_FIX | -0.009 | -0.015 | -0.003 | difere |
| adv − erm | ID_O2 | -0.007 | -0.018 | 0.002 | compatível com igualdade |
| adv − erm | OOD_FIX | -0.031 | -0.040 | -0.021 | difere |
| adv − erm | OOD_O2 | -0.005 | -0.019 | 0.007 | compatível com igualdade |
| adv − erm | OOD_K2@50 | -0.009 | -0.026 | 0.007 | compatível com igualdade |
| adv − erm | oracle_gain | 0.025 | 0.011 | 0.039 | difere |
| adv − erm | G_K2@50 | -0.016 | -0.142 | 0.136 | compatível com igualdade |
| dro − erm | drop | -0.022 | -0.030 | -0.013 | difere |
| dro − erm | rank_drop | -0.019 | -0.032 | -0.004 | difere |
| dro − erm | thr_component | -0.003 | -0.017 | 0.011 | compatível com igualdade |
| dro − erm | share_thr | 0.031 | -0.028 | 0.088 | compatível com igualdade |
| dro − erm | ID_FIX | -0.009 | -0.014 | -0.004 | difere |
| dro − erm | ID_O2 | -0.017 | -0.027 | -0.008 | difere |
| dro − erm | OOD_FIX | 0.013 | 0.006 | 0.020 | difere |
| dro − erm | OOD_O2 | 0.001 | -0.010 | 0.012 | compatível com igualdade |
| dro − erm | OOD_K2@50 | -0.001 | -0.011 | 0.009 | compatível com igualdade |
| dro − erm | oracle_gain | -0.011 | -0.022 | -0.001 | difere |
| dro − erm | G_K2@50 | -0.030 | -0.137 | 0.084 | compatível com igualdade |


## R4 — pior grupo no LODO

| metodo | pior_grupo_lodo |
|---|---|
| erm | 0.105 |
| rw | 0.132 |
| poe | 0.137 |
| adv | 0.120 |
| dro | 0.138 |
| erm_r1 | 0.172 |
| erm_r2 | 0.150 |


## R6 — variabilidade entre sementes do ERM (LODO)

| fonte | metrica | erm | rw | poe | adv | dro | erm_r1 | erm_r2 | dp |
|---|---|---|---|---|---|---|---|---|---|
| covid19br | auroc | 0.744 | 0.751 | 0.782 | 0.772 | 0.746 | 0.748 | 0.751 | 0.003 |
| covid19br | macro_f1 | 0.419 | 0.477 | 0.508 | 0.394 | 0.411 | 0.446 | 0.420 | 0.015 |
| fakebr | auroc | 0.752 | 0.826 | 0.823 | 0.749 | 0.765 | 0.717 | 0.761 | 0.023 |
| fakebr | macro_f1 | 0.624 | 0.659 | 0.657 | 0.576 | 0.706 | 0.627 | 0.659 | 0.019 |
| fakewhatsapp_br | auroc | 0.696 | 0.696 | 0.722 | 0.636 | 0.669 | 0.674 | 0.690 | 0.011 |
| fakewhatsapp_br | macro_f1 | 0.424 | 0.446 | 0.452 | 0.441 | 0.474 | 0.469 | 0.463 | 0.024 |
| llm4br300 | auroc | 0.976 | 0.975 | 0.973 | 0.934 | 0.982 | 0.991 | 0.961 | 0.015 |
| llm4br300 | macro_f1 | 0.939 | 0.939 | 0.925 | 0.850 | 0.942 | 0.963 | 0.922 | 0.020 |
| selau_pfn | auroc | 0.611 | 0.648 | 0.638 | 0.648 | 0.574 | 0.608 | 0.617 | 0.005 |
| selau_pfn | macro_f1 | 0.473 | 0.458 | 0.444 | 0.463 | 0.410 | 0.473 | 0.476 | 0.002 |


RG fold 0 (A3, 3 sementes), AUROC intrafonte: [0.8680300280088975, 0.8686527160523219, 0.86668668834198]


## R7 — regra de seleção pelo pior grupo (exploratória)

| metodo | regra | tarefas_com_outra_epoca | lodo_auroc_media | delta_auroc_vs_erm | lodo_macro_f1_media | delta_macro_f1_vs_erm | rg_intrafonte_media | delta_intrafonte_vs_erm |
|---|---|---|---|---|---|---|---|---|
| rw | pior grupo na validação | 8 | 0.783 | 0.030 | 0.601 | 0.014 | 0.870 | 0.004 |
| poe | pior grupo na validação | 8 | 0.793 | 0.040 | 0.608 | 0.022 | 0.868 | 0.002 |
| adv | pior grupo na validação | 6 | 0.770 | 0.017 | 0.605 | 0.019 | 0.855 | -0.011 |
| dro | pior grupo na validação | 9 | 0.745 | -0.008 | 0.600 | 0.014 | 0.863 | -0.004 |


## S1 — referência só com o ERM do ambiente do A5

| hipotese | referencia | estimativa | ic_low | ic_high | nivel |
|---|---|---|---|---|---|
| H7a·rw | ERM só no ambiente do A5 (erm_r1, erm_r2) | 0.027 | 0.007 | 0.047 | 0.988 |
| H7a·poe | ERM só no ambiente do A5 (erm_r1, erm_r2) | 0.036 | 0.017 | 0.056 | 0.988 |
| H7a·adv | ERM só no ambiente do A5 (erm_r1, erm_r2) | -0.004 | -0.024 | 0.017 | 0.988 |
| H7a·dro | ERM só no ambiente do A5 (erm_r1, erm_r2) | -0.005 | -0.024 | 0.012 | 0.988 |
| H7c·rw | ERM só no ambiente do A5 (erm_r1, erm_r2) | 0.004 | -0.021 | 0.029 | 0.988 |
| H7c·poe | ERM só no ambiente do A5 (erm_r1, erm_r2) | 0.005 | -0.019 | 0.031 | 0.988 |
| H7c·adv | ERM só no ambiente do A5 (erm_r1, erm_r2) | -0.047 | -0.073 | -0.020 | 0.988 |
| H7c·dro | ERM só no ambiente do A5 (erm_r1, erm_r2) | -0.003 | -0.029 | 0.023 | 0.988 |


## Verificações

| tarefa | auroc_a3 | auroc_a5 | abs_delta_auroc | abs_delta_macro_f1 | max_abs_delta_score | pearson | epoca_a3 | epoca_a5 | ok |
|---|---|---|---|---|---|---|---|---|---|
| RG_0 | 0.913 | 0.914 | 0.001 | 0.003 | 0.996 | 0.949 | 3 | 2 | True |
| LODO_covid19br | 0.744 | 0.737 | 0.007 | 0.001 | 0.654 | 0.968 | 2 | 2 | True |


V5 (motor do A4 reproduz o A4 no ERM): {'ok': True, 'max_abs_diff': 0.0, 'n': 290290, 'nan_mismatch': 0}


Reinícios: 0; degeneradas: 0


## Treino

| tarefa | metodo | protocolo | fold | replica | tentativas | degenerada | epoca | val_macro_f1 | val_pior_grupo | adv_val_acc_bal | adv_acaso | treino_min | gpu | worker |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| erm_RG_0_r0 | erm | RG | 0 | 0 | 1 | False | 2 | 0.824 | 0.431 |  |  | 13.679 | Tesla T4 | gpu0 |
| erm_LODO_covid19br_r0 | erm | LODO | covid19br | 0 | 1 | False | 2 | 0.830 | 0.485 |  |  | 15.878 | Tesla T4 | gpu0 |
| rw_RG_0_r0 | rw | RG | 0 | 0 | 1 | False | 3 | 0.809 | 0.523 |  |  | 14.101 | Tesla T4 | gpu0 |
| rw_RG_1_r0 | rw | RG | 1 | 0 | 1 | False | 3 | 0.827 | 0.608 |  |  | 14.213 | Tesla T4 | gpu0 |
| rw_RG_2_r0 | rw | RG | 2 | 0 | 1 | False | 2 | 0.830 | 0.580 |  |  | 14.150 | Tesla T4 | gpu0 |
| rw_RG_3_r0 | rw | RG | 3 | 0 | 1 | False | 3 | 0.825 | 0.599 |  |  | 14.160 | Tesla T4 | gpu0 |
| rw_RG_4_r0 | rw | RG | 4 | 0 | 1 | False | 3 | 0.823 | 0.579 |  |  | 14.209 | Tesla T4 | gpu0 |
| rw_LODO_covid19br_r0 | rw | LODO | covid19br | 0 | 1 | False | 3 | 0.819 | 0.515 |  |  | 16.086 | Tesla T4 | gpu0 |
| rw_LODO_fakebr_r0 | rw | LODO | fakebr | 0 | 1 | False | 3 | 0.752 | 0.637 |  |  | 13.015 | Tesla T4 | gpu0 |
| rw_LODO_fakewhatsapp_br_r0 | rw | LODO | fakewhatsapp_br | 0 | 1 | False | 3 | 0.831 | 0.604 |  |  | 14.282 | Tesla T4 | gpu0 |
| rw_LODO_llm4br300_r0 | rw | LODO | llm4br300 | 0 | 1 | False | 3 | 0.815 | 0.548 |  |  | 16.753 | Tesla T4 | gpu0 |
| rw_LODO_selau_pfn_r0 | rw | LODO | selau_pfn | 0 | 1 | False | 3 | 0.882 | 0.615 |  |  | 10.526 | Tesla T4 | gpu0 |
| poe_RG_0_r0 | poe | RG | 0 | 0 | 1 | False | 3 | 0.802 | 0.579 |  |  | 14.020 | Tesla T4 | gpu0 |
| poe_RG_1_r0 | poe | RG | 1 | 0 | 1 | False | 3 | 0.826 | 0.659 |  |  | 14.184 | Tesla T4 | gpu0 |
| poe_RG_2_r0 | poe | RG | 2 | 0 | 1 | False | 3 | 0.831 | 0.644 |  |  | 14.185 | Tesla T4 | gpu0 |
| poe_RG_3_r0 | poe | RG | 3 | 0 | 1 | False | 3 | 0.820 | 0.618 |  |  | 14.214 | Tesla T4 | gpu0 |
| poe_RG_4_r0 | poe | RG | 4 | 0 | 1 | False | 3 | 0.818 | 0.634 |  |  | 14.199 | Tesla T4 | gpu0 |
| poe_LODO_covid19br_r0 | poe | LODO | covid19br | 0 | 1 | False | 3 | 0.820 | 0.559 |  |  | 15.949 | Tesla T4 | gpu0 |
| poe_LODO_fakebr_r0 | poe | LODO | fakebr | 0 | 1 | False | 3 | 0.749 | 0.684 |  |  | 13.053 | Tesla T4 | gpu0 |
| poe_LODO_fakewhatsapp_br_r0 | poe | LODO | fakewhatsapp_br | 0 | 1 | False | 3 | 0.826 | 0.637 |  |  | 14.288 | Tesla T4 | gpu0 |
| poe_LODO_llm4br300_r0 | poe | LODO | llm4br300 | 0 | 1 | False | 3 | 0.810 | 0.596 |  |  | 16.697 | Tesla T4 | gpu0 |
| poe_LODO_selau_pfn_r0 | poe | LODO | selau_pfn | 0 | 1 | False | 3 | 0.883 | 0.615 |  |  | 10.500 | Tesla T4 | gpu0 |
| adv_RG_0_r0 | adv | RG | 0 | 0 | 1 | False | 2 | 0.807 | 0.532 | 0.184 | 0.167 | 14.360 | Tesla T4 | gpu0 |
| adv_RG_1_r0 | adv | RG | 1 | 0 | 1 | False | 3 | 0.821 | 0.599 | 0.181 | 0.167 | 14.416 | Tesla T4 | gpu0 |
| adv_RG_2_r0 | adv | RG | 2 | 0 | 1 | False | 3 | 0.830 | 0.532 | 0.167 | 0.167 | 14.424 | Tesla T4 | gpu0 |
| adv_RG_3_r0 | adv | RG | 3 | 0 | 1 | False | 3 | 0.811 | 0.521 | 0.196 | 0.167 | 14.340 | Tesla T4 | gpu0 |
| adv_RG_4_r0 | adv | RG | 4 | 0 | 1 | False | 3 | 0.815 | 0.528 | 0.172 | 0.167 | 14.347 | Tesla T4 | gpu0 |
| adv_LODO_covid19br_r0 | adv | LODO | covid19br | 0 | 1 | False | 3 | 0.806 | 0.530 | 0.269 | 0.200 | 16.288 | Tesla T4 | gpu0 |
| adv_LODO_fakebr_r0 | adv | LODO | fakebr | 0 | 1 | False | 3 | 0.733 | 0.593 | 0.199 | 0.200 | 13.277 | Tesla T4 | gpu0 |
| adv_LODO_fakewhatsapp_br_r0 | adv | LODO | fakewhatsapp_br | 0 | 1 | False | 3 | 0.818 | 0.591 | 0.270 | 0.200 | 14.477 | Tesla T4 | gpu0 |
| adv_LODO_llm4br300_r0 | adv | LODO | llm4br300 | 0 | 1 | False | 3 | 0.802 | 0.530 | 0.221 | 0.200 | 17.119 | Tesla T4 | gpu0 |
| adv_LODO_selau_pfn_r0 | adv | LODO | selau_pfn | 0 | 1 | False | 3 | 0.880 | 0.722 | 0.200 | 0.200 | 10.670 | Tesla T4 | gpu0 |
| dro_RG_0_r0 | dro | RG | 0 | 0 | 1 | False | 3 | 0.803 | 0.560 |  |  | 13.933 | Tesla T4 | gpu0 |
| dro_RG_1_r0 | dro | RG | 1 | 0 | 1 | False | 3 | 0.823 | 0.650 |  |  | 13.942 | Tesla T4 | gpu0 |
| dro_RG_2_r0 | dro | RG | 2 | 0 | 1 | False | 3 | 0.823 | 0.648 |  |  | 13.985 | Tesla T4 | gpu0 |
| dro_RG_3_r0 | dro | RG | 3 | 0 | 1 | False | 3 | 0.812 | 0.608 |  |  | 14.013 | Tesla T4 | gpu0 |
| dro_RG_4_r0 | dro | RG | 4 | 0 | 1 | False | 3 | 0.806 | 0.648 |  |  | 13.975 | Tesla T4 | gpu0 |
| dro_LODO_covid19br_r0 | dro | LODO | covid19br | 0 | 1 | False | 3 | 0.803 | 0.570 |  |  | 15.790 | Tesla T4 | gpu0 |
| dro_LODO_fakebr_r0 | dro | LODO | fakebr | 0 | 1 | False | 3 | 0.748 | 0.649 |  |  | 12.846 | Tesla T4 | gpu0 |
| dro_LODO_fakewhatsapp_br_r0 | dro | LODO | fakewhatsapp_br | 0 | 1 | False | 3 | 0.821 | 0.630 |  |  | 13.945 | Tesla T4 | gpu0 |
| dro_LODO_llm4br300_r0 | dro | LODO | llm4br300 | 0 | 1 | False | 3 | 0.796 | 0.611 |  |  | 16.395 | Tesla T4 | gpu0 |
| dro_LODO_selau_pfn_r0 | dro | LODO | selau_pfn | 0 | 1 | False | 3 | 0.881 | 0.385 |  |  | 10.434 | Tesla T4 | gpu0 |
| erm_LODO_covid19br_r1 | erm | LODO | covid19br | 1 | 1 | False | 3 | 0.822 | 0.459 |  |  | 15.830 | Tesla T4 | gpu0 |
| erm_LODO_fakebr_r1 | erm | LODO | fakebr | 1 | 1 | False | 3 | 0.770 | 0.585 |  |  | 12.968 | Tesla T4 | gpu0 |
| erm_LODO_fakewhatsapp_br_r1 | erm | LODO | fakewhatsapp_br | 1 | 1 | False | 2 | 0.836 | 0.519 |  |  | 14.047 | Tesla T4 | gpu0 |
| erm_LODO_llm4br300_r1 | erm | LODO | llm4br300 | 1 | 1 | False | 2 | 0.819 | 0.481 |  |  | 16.442 | Tesla T4 | gpu0 |
| erm_LODO_selau_pfn_r1 | erm | LODO | selau_pfn | 1 | 1 | False | 3 | 0.877 | 0.732 |  |  | 9.768 | Tesla T4 | gpu0 |
| erm_LODO_covid19br_r2 | erm | LODO | covid19br | 2 | 1 | False | 3 | 0.821 | 0.444 |  |  | 15.667 | Tesla T4 | gpu0 |
| erm_LODO_fakebr_r2 | erm | LODO | fakebr | 2 | 1 | False | 3 | 0.767 | 0.578 |  |  | 12.929 | Tesla T4 | gpu0 |
| erm_LODO_fakewhatsapp_br_r2 | erm | LODO | fakewhatsapp_br | 2 | 1 | False | 3 | 0.839 | 0.519 |  |  | 13.992 | Tesla T4 | gpu0 |
| erm_LODO_llm4br300_r2 | erm | LODO | llm4br300 | 2 | 1 | False | 2 | 0.827 | 0.407 |  |  | 16.343 | Tesla T4 | gpu0 |
| erm_LODO_selau_pfn_r2 | erm | LODO | selau_pfn | 2 | 1 | False | 2 | 0.880 | 0.695 |  |  | 9.741 | Tesla T4 | gpu0 |
