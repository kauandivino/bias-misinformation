# A2 / E4.3 — apagamento linear da fonte (LEACE)

`diff` = (queda ID no RG) − (queda OOD no LODO), mesmos itens, média sobre as fontes elegíveis do H3a.

## Média sobre as fontes

| variant | metric | sources | drop_id | drop_ood | diff | ci_low | ci_high |
|---|---|---|---|---|---|---|---|
| cond | macro_f1 | 5 | -0.009 | -0.037 | 0.028 | 0.019 | 0.036 |
| cond | auroc | 5 | -0.010 | -0.043 | 0.033 | 0.029 | 0.037 |
| marg | macro_f1 | 5 | 0.023 | 0.017 | 0.007 | -0.003 | 0.016 |
| marg | auroc | 5 | -0.001 | -0.034 | 0.033 | 0.028 | 0.037 |
| rand | macro_f1 | 5 | -0.002 | 0.006 | -0.007 | -0.012 | -0.003 |
| rand | auroc | 5 | 0.001 | 0.004 | -0.003 | -0.004 | -0.001 |

## Por fonte

| variant | metric | source | id_orig | id_erased | ood_orig | ood_erased | drop_id | drop_ood | diff | ci_low | ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cond | macro_f1 | covid19br | 0.666 | 0.713 | 0.550 | 0.626 | -0.046 | -0.076 | 0.030 | 0.009 | 0.050 |
| marg | macro_f1 | covid19br | 0.666 | 0.702 | 0.550 | 0.634 | -0.036 | -0.084 | 0.048 | 0.027 | 0.069 |
| rand | macro_f1 | covid19br | 0.666 | 0.670 | 0.550 | 0.552 | -0.004 | -0.002 | -0.002 | -0.009 | 0.007 |
| cond | auroc | covid19br | 0.742 | 0.800 | 0.627 | 0.757 | -0.058 | -0.131 | 0.073 | 0.062 | 0.084 |
| marg | auroc | covid19br | 0.742 | 0.820 | 0.627 | 0.777 | -0.078 | -0.150 | 0.072 | 0.061 | 0.084 |
| rand | auroc | covid19br | 0.742 | 0.741 | 0.627 | 0.627 | 0.001 | -0.000 | 0.001 | -0.002 | 0.004 |
| cond | macro_f1 | fakebr | 0.905 | 0.873 | 0.605 | 0.700 | 0.032 | -0.095 | 0.127 | 0.115 | 0.138 |
| marg | macro_f1 | fakebr | 0.905 | 0.936 | 0.605 | 0.725 | -0.031 | -0.120 | 0.089 | 0.076 | 0.103 |
| rand | macro_f1 | fakebr | 0.905 | 0.905 | 0.605 | 0.603 | 0.000 | 0.003 | -0.002 | -0.007 | 0.002 |
| cond | auroc | fakebr | 0.981 | 0.941 | 0.738 | 0.771 | 0.040 | -0.033 | 0.072 | 0.066 | 0.078 |
| marg | auroc | fakebr | 0.981 | 0.988 | 0.738 | 0.801 | -0.007 | -0.063 | 0.056 | 0.048 | 0.062 |
| rand | auroc | fakebr | 0.981 | 0.980 | 0.738 | 0.729 | 0.001 | 0.009 | -0.008 | -0.009 | -0.008 |
| cond | macro_f1 | fakewhatsapp_br | 0.641 | 0.701 | 0.543 | 0.579 | -0.060 | -0.036 | -0.024 | -0.035 | -0.011 |
| marg | macro_f1 | fakewhatsapp_br | 0.641 | 0.685 | 0.543 | 0.471 | -0.044 | 0.072 | -0.116 | -0.131 | -0.102 |
| rand | macro_f1 | fakewhatsapp_br | 0.641 | 0.645 | 0.543 | 0.544 | -0.004 | -0.001 | -0.003 | -0.008 | 0.002 |
| cond | auroc | fakewhatsapp_br | 0.715 | 0.762 | 0.578 | 0.629 | -0.047 | -0.051 | 0.004 | -0.001 | 0.009 |
| marg | auroc | fakewhatsapp_br | 0.715 | 0.767 | 0.578 | 0.657 | -0.051 | -0.079 | 0.028 | 0.022 | 0.034 |
| rand | auroc | fakewhatsapp_br | 0.715 | 0.714 | 0.578 | 0.578 | 0.002 | -0.000 | 0.002 | 0.000 | 0.003 |
| cond | macro_f1 | llm4br300 | 0.893 | 0.873 | 0.900 | 0.840 | 0.020 | 0.061 | -0.041 | -0.076 | -0.010 |
| marg | macro_f1 | llm4br300 | 0.893 | 0.710 | 0.900 | 0.693 | 0.183 | 0.207 | -0.024 | -0.060 | 0.010 |
| rand | macro_f1 | llm4br300 | 0.893 | 0.896 | 0.900 | 0.874 | -0.004 | 0.026 | -0.030 | -0.049 | -0.015 |
| cond | auroc | llm4br300 | 0.944 | 0.899 | 0.934 | 0.878 | 0.045 | 0.056 | -0.011 | -0.024 | 0.002 |
| marg | auroc | llm4br300 | 0.944 | 0.812 | 0.934 | 0.786 | 0.132 | 0.147 | -0.016 | -0.031 | 0.000 |
| rand | auroc | llm4br300 | 0.944 | 0.944 | 0.934 | 0.925 | -0.001 | 0.009 | -0.009 | -0.015 | -0.004 |
| cond | macro_f1 | selau_pfn | 0.601 | 0.593 | 0.434 | 0.471 | 0.008 | -0.037 | 0.045 | 0.038 | 0.053 |
| marg | macro_f1 | selau_pfn | 0.601 | 0.556 | 0.434 | 0.426 | 0.045 | 0.008 | 0.037 | 0.031 | 0.044 |
| rand | macro_f1 | selau_pfn | 0.601 | 0.599 | 0.434 | 0.431 | 0.002 | 0.002 | -0.000 | -0.003 | 0.003 |
| cond | auroc | selau_pfn | 0.745 | 0.774 | 0.569 | 0.626 | -0.029 | -0.058 | 0.029 | 0.022 | 0.036 |
| marg | auroc | selau_pfn | 0.745 | 0.746 | 0.569 | 0.593 | -0.000 | -0.024 | 0.024 | 0.019 | 0.028 |
| rand | auroc | selau_pfn | 0.745 | 0.743 | 0.569 | 0.568 | 0.003 | 0.001 | 0.002 | -0.000 | 0.003 |

## RG agrupado (AUROC total, dentro e entre fontes)

| variant | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| orig | auroc | 0.851 | 0.847 | 0.855 |
| orig | auc_within | 0.781 | 0.774 | 0.788 |
| orig | auc_between | 0.874 | 0.870 | 0.878 |
| orig | macro_f1 | 0.742 | 0.738 | 0.746 |
| cond | auroc | 0.808 | 0.803 | 0.813 |
| cond | auc_within | 0.801 | 0.794 | 0.807 |
| cond | auc_between | 0.810 | 0.805 | 0.815 |
| cond | macro_f1 | 0.714 | 0.710 | 0.719 |
| marg | auroc | 0.791 | 0.786 | 0.796 |
| marg | auc_within | 0.790 | 0.782 | 0.796 |
| marg | auc_between | 0.791 | 0.786 | 0.796 |
| marg | macro_f1 | 0.688 | 0.683 | 0.692 |
| rand0 | auroc | 0.849 | 0.845 | 0.853 |
| rand0 | auc_within | 0.778 | 0.771 | 0.785 |
| rand0 | auc_between | 0.872 | 0.868 | 0.876 |
| rand0 | macro_f1 | 0.741 | 0.736 | 0.745 |

## LODO por fold

| fold | variant | n | auroc | macro_f1 |
|---|---|---|---|---|
| covid19br | orig | 2215 | 0.627 | 0.550 |
| covid19br | cond | 2215 | 0.757 | 0.626 |
| covid19br | marg | 2215 | 0.777 | 0.634 |
| fakebr | orig | 7199 | 0.738 | 0.605 |
| fakebr | cond | 7199 | 0.771 | 0.700 |
| fakebr | marg | 7199 | 0.801 | 0.725 |
| fakewhatsapp_br | orig | 6088 | 0.578 | 0.543 |
| fakewhatsapp_br | cond | 6088 | 0.629 | 0.579 |
| fakewhatsapp_br | marg | 6088 | 0.657 | 0.471 |
| llm4br300 | orig | 294 | 0.934 | 0.900 |
| llm4br300 | cond | 294 | 0.878 | 0.840 |
| llm4br300 | marg | 294 | 0.786 | 0.693 |
| mumin_pt | orig | 1366 | 0.773 | 0.543 |
| mumin_pt | cond | 1366 | 0.825 | 0.558 |
| mumin_pt | marg | 1366 | 0.762 | 0.503 |
| selau_pfn | orig | 22765 | 0.569 | 0.434 |
| selau_pfn | cond | 22765 | 0.626 | 0.471 |
| selau_pfn | marg | 22765 | 0.593 | 0.426 |
