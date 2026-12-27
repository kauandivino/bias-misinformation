# A2 / E4.3 — apagamento linear da fonte (LEACE)

`diff` = (queda ID no RG) − (queda OOD no LODO), mesmos itens, média sobre as fontes elegíveis do H3a.

## Média sobre as fontes

| variant | metric | sources | drop_id | drop_ood | diff | ci_low | ci_high |
|---|---|---|---|---|---|---|---|
| cond | macro_f1 | 5 | 0.003 | -0.006 | 0.008 | 0.003 | 0.014 |
| cond | auroc | 5 | 0.013 | -0.002 | 0.015 | 0.010 | 0.021 |
| marg | macro_f1 | 5 | 0.012 | 0.004 | 0.008 | -0.000 | 0.016 |
| marg | auroc | 5 | 0.011 | -0.034 | 0.045 | 0.037 | 0.053 |
| rand | macro_f1 | 5 | 0.001 | -0.002 | 0.003 | -0.000 | 0.006 |
| rand | auroc | 5 | 0.005 | 0.012 | -0.007 | -0.009 | -0.004 |

## Por fonte

| variant | metric | source | id_orig | id_erased | ood_orig | ood_erased | drop_id | drop_ood | diff | ci_low | ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cond | macro_f1 | covid19br | 0.743 | 0.738 | 0.449 | 0.455 | 0.005 | -0.006 | 0.011 | -0.004 | 0.025 |
| marg | macro_f1 | covid19br | 0.743 | 0.721 | 0.449 | 0.463 | 0.022 | -0.013 | 0.035 | 0.016 | 0.055 |
| rand | macro_f1 | covid19br | 0.743 | 0.740 | 0.449 | 0.447 | 0.003 | 0.003 | 0.000 | -0.007 | 0.009 |
| cond | auroc | covid19br | 0.821 | 0.821 | 0.658 | 0.713 | 0.000 | -0.055 | 0.055 | 0.039 | 0.070 |
| marg | auroc | covid19br | 0.821 | 0.843 | 0.658 | 0.800 | -0.021 | -0.142 | 0.121 | 0.100 | 0.141 |
| rand | auroc | covid19br | 0.821 | 0.816 | 0.658 | 0.626 | 0.006 | 0.031 | -0.026 | -0.033 | -0.019 |
| cond | macro_f1 | fakebr | 0.987 | 0.986 | 0.585 | 0.603 | 0.001 | -0.017 | 0.018 | 0.013 | 0.024 |
| marg | macro_f1 | fakebr | 0.987 | 0.986 | 0.585 | 0.675 | 0.001 | -0.090 | 0.091 | 0.081 | 0.101 |
| rand | macro_f1 | fakebr | 0.987 | 0.987 | 0.585 | 0.586 | 0.000 | -0.001 | 0.001 | -0.002 | 0.004 |
| cond | auroc | fakebr | 0.999 | 0.995 | 0.741 | 0.699 | 0.004 | 0.042 | -0.038 | -0.043 | -0.033 |
| marg | auroc | fakebr | 0.999 | 0.997 | 0.741 | 0.692 | 0.002 | 0.049 | -0.047 | -0.055 | -0.038 |
| rand | auroc | fakebr | 0.999 | 0.998 | 0.741 | 0.736 | 0.001 | 0.005 | -0.004 | -0.005 | -0.003 |
| cond | macro_f1 | fakewhatsapp_br | 0.743 | 0.742 | 0.455 | 0.462 | 0.002 | -0.007 | 0.009 | 0.001 | 0.016 |
| marg | macro_f1 | fakewhatsapp_br | 0.743 | 0.749 | 0.455 | 0.422 | -0.005 | 0.033 | -0.038 | -0.048 | -0.029 |
| rand | macro_f1 | fakewhatsapp_br | 0.743 | 0.741 | 0.455 | 0.468 | 0.002 | -0.013 | 0.016 | 0.010 | 0.020 |
| cond | auroc | fakewhatsapp_br | 0.809 | 0.797 | 0.627 | 0.601 | 0.012 | 0.027 | -0.015 | -0.024 | -0.006 |
| marg | auroc | fakewhatsapp_br | 0.809 | 0.822 | 0.627 | 0.706 | -0.013 | -0.079 | 0.066 | 0.053 | 0.080 |
| rand | auroc | fakewhatsapp_br | 0.809 | 0.803 | 0.627 | 0.607 | 0.006 | 0.021 | -0.014 | -0.019 | -0.009 |
| cond | macro_f1 | llm4br300 | 0.952 | 0.949 | 0.942 | 0.935 | 0.003 | 0.007 | -0.003 | -0.024 | 0.017 |
| marg | macro_f1 | llm4br300 | 0.952 | 0.912 | 0.942 | 0.915 | 0.041 | 0.027 | 0.014 | -0.017 | 0.044 |
| rand | macro_f1 | llm4br300 | 0.952 | 0.954 | 0.942 | 0.939 | -0.001 | 0.003 | -0.004 | -0.017 | 0.008 |
| cond | auroc | llm4br300 | 0.991 | 0.980 | 0.979 | 0.969 | 0.011 | 0.010 | 0.002 | -0.015 | 0.017 |
| marg | auroc | llm4br300 | 0.991 | 0.946 | 0.979 | 0.938 | 0.045 | 0.041 | 0.004 | -0.026 | 0.035 |
| rand | auroc | llm4br300 | 0.991 | 0.991 | 0.979 | 0.974 | -0.000 | 0.004 | -0.005 | -0.011 | 0.000 |
| cond | macro_f1 | selau_pfn | 0.662 | 0.660 | 0.463 | 0.469 | 0.001 | -0.006 | 0.007 | 0.002 | 0.013 |
| marg | macro_f1 | selau_pfn | 0.662 | 0.660 | 0.463 | 0.397 | 0.002 | 0.066 | -0.064 | -0.071 | -0.057 |
| rand | macro_f1 | selau_pfn | 0.662 | 0.660 | 0.463 | 0.463 | 0.002 | -0.000 | 0.002 | -0.002 | 0.006 |
| cond | auroc | selau_pfn | 0.816 | 0.779 | 0.615 | 0.650 | 0.036 | -0.035 | 0.072 | 0.066 | 0.078 |
| marg | auroc | selau_pfn | 0.816 | 0.774 | 0.615 | 0.651 | 0.041 | -0.037 | 0.078 | 0.071 | 0.086 |
| rand | auroc | selau_pfn | 0.816 | 0.801 | 0.615 | 0.616 | 0.015 | -0.001 | 0.016 | 0.013 | 0.019 |

## RG agrupado (AUROC total, dentro e entre fontes)

| variant | metric | point | ci_low | ci_high |
|---|---|---|---|---|
| orig | auroc | 0.911 | 0.907 | 0.914 |
| orig | auc_within | 0.846 | 0.840 | 0.852 |
| orig | auc_between | 0.932 | 0.929 | 0.934 |
| orig | macro_f1 | 0.818 | 0.814 | 0.822 |
| cond | auroc | 0.878 | 0.874 | 0.882 |
| cond | auc_within | 0.818 | 0.810 | 0.825 |
| cond | auc_between | 0.898 | 0.894 | 0.901 |
| cond | macro_f1 | 0.813 | 0.809 | 0.817 |
| marg | auroc | 0.862 | 0.858 | 0.867 |
| marg | auc_within | 0.818 | 0.811 | 0.825 |
| marg | auc_between | 0.876 | 0.872 | 0.881 |
| marg | macro_f1 | 0.806 | 0.802 | 0.811 |
| rand0 | auroc | 0.905 | 0.901 | 0.908 |
| rand0 | auc_within | 0.838 | 0.832 | 0.845 |
| rand0 | auc_between | 0.926 | 0.923 | 0.929 |
| rand0 | macro_f1 | 0.815 | 0.811 | 0.819 |

## LODO por fold

| fold | variant | n | auroc | macro_f1 |
|---|---|---|---|---|
| covid19br | orig | 2215 | 0.658 | 0.449 |
| covid19br | cond | 2215 | 0.713 | 0.455 |
| covid19br | marg | 2215 | 0.800 | 0.463 |
| fakebr | orig | 7199 | 0.741 | 0.585 |
| fakebr | cond | 7199 | 0.699 | 0.603 |
| fakebr | marg | 7199 | 0.692 | 0.675 |
| fakewhatsapp_br | orig | 6088 | 0.627 | 0.455 |
| fakewhatsapp_br | cond | 6088 | 0.601 | 0.462 |
| fakewhatsapp_br | marg | 6088 | 0.706 | 0.422 |
| llm4br300 | orig | 294 | 0.979 | 0.942 |
| llm4br300 | cond | 294 | 0.969 | 0.935 |
| llm4br300 | marg | 294 | 0.938 | 0.915 |
| mumin_pt | orig | 1366 | 0.805 | 0.624 |
| mumin_pt | cond | 1366 | 0.759 | 0.631 |
| mumin_pt | marg | 1366 | 0.737 | 0.584 |
| selau_pfn | orig | 22765 | 0.615 | 0.463 |
| selau_pfn | cond | 22765 | 0.650 | 0.469 |
| selau_pfn | marg | 22765 | 0.651 | 0.397 |
