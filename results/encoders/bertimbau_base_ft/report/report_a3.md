# Adendo A3 — decisões e leituras (ajuste fino)

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H2·F | 0.553 | [0.544, 0.562] | PSR(B4,auroc) >= 0.5 e IC inf >= 0.35; refutação < 0.2 | suportada |
| H3A·F | 0.240 | por fonte em h3a_per_source | média de Δmacro_f1 (RG−LODO) >= 0.15; refutação < 0.05; fontes: covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn | suportada |
| H5a·F | 0.513 | [0.508, 0.518] (camada 11) | máx. seletividade >= 0.3; refutação < 0.05; validade: controle <= 0.25 (obs. 0.104) | suportada |
| H5b·F | 0.008 | [0.003, 0.014] | queda ID − queda OOD >= 0.02 e IC inf > 0; refutação se IC sup < 0.02; validade: controle aleatório 0.003 [-0.000, 0.006] | refutada |
| H5·F |  |  | H5a·F e H5b·F | refutada |

## Leituras pré-registradas

- **R1 ajuste fino aumenta a fonte codificada (src6, última camada)**: aumenta
- **R1b idem prov5**: aumenta
- **R2 PSR(B4, AUROC) ajustado − congelado**: menor com ajuste fino
- **R2b PSR(B4, AUROC) ajustado − TF-IDF**: maior com ajuste fino
- **R3 AUROC por fold do LODO ajustado − congelado**: melhor com ajuste fino
- **R3b AUROC por fold do LODO ajustado − TF-IDF**: melhor com ajuste fino

DP entre sementes (RG fold 0, detector): {'auroc': 0.0020866115841257737, 'intra_auroc_weighted': 0.0015631727285917742, 'macro_f1': 0.003565604353107278}

## PSR no RG agrupado

| b_prov | metric | psr_tfidf | psr_frozen | psr_ft | ft_minus_frozen | ft_minus_frozen_ci_low | ft_minus_frozen_ci_high | ft_minus_tfidf | ft_minus_tfidf_ci_low | ft_minus_tfidf_ci_high | frozen_minus_tfidf | frozen_minus_tfidf_ci_low | frozen_minus_tfidf_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | auroc | 0.719 | 0.729 | 0.626 | -0.104 | -0.111 | -0.096 | -0.093 | -0.100 | -0.085 | 0.011 | 0.002 | 0.019 |
| B1 | macro_f1 | 0.677 | 0.726 | 0.587 | -0.139 | -0.149 | -0.130 | -0.090 | -0.098 | -0.081 | 0.049 | 0.039 | 0.060 |
| B4 | auroc | 0.521 | 0.583 | 0.553 | -0.029 | -0.039 | -0.019 | 0.033 | 0.022 | 0.044 | 0.062 | 0.052 | 0.072 |
| B4 | macro_f1 | 0.645 | 0.706 | 0.644 | -0.062 | -0.073 | -0.051 | -0.001 | -0.013 | 0.011 | 0.061 | 0.047 | 0.074 |

## Detector e B4 no RG agrupado (AUROC total, dentro e entre fontes)

| model | measure | tfidf | frozen | ft | ft_minus_frozen | ft_minus_frozen_ci_low | ft_minus_frozen_ci_high | ft_minus_tfidf | ft_minus_tfidf_ci_low | ft_minus_tfidf_ci_high | frozen_minus_tfidf | frozen_minus_tfidf_ci_low | frozen_minus_tfidf_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | auroc | 0.857 | 0.851 | 0.910 | 0.058 | 0.055 | 0.062 | 0.053 | 0.049 | 0.057 | -0.005 | -0.009 | -0.001 |
| F1 | auc_within | 0.786 | 0.781 | 0.858 | 0.076 | 0.070 | 0.083 | 0.072 | 0.065 | 0.078 | -0.005 | -0.013 | 0.002 |
| F1 | auc_between | 0.879 | 0.874 | 0.926 | 0.052 | 0.049 | 0.056 | 0.047 | 0.043 | 0.051 | -0.005 | -0.009 | -0.001 |
| F1 | macro_f1 | 0.766 | 0.742 | 0.819 | 0.077 | 0.072 | 0.081 | 0.053 | 0.048 | 0.058 | -0.024 | -0.028 | -0.019 |
| B4 | auroc | 0.686 | 0.705 | 0.727 | 0.022 | 0.019 | 0.025 | 0.041 | 0.037 | 0.045 | 0.019 | 0.015 | 0.023 |
| B4 | auc_within | 0.428 | 0.437 | 0.483 | 0.046 | 0.037 | 0.055 | 0.054 | 0.045 | 0.064 | 0.009 | -0.001 | 0.018 |
| B4 | auc_between | 0.768 | 0.791 | 0.805 | 0.014 | 0.012 | 0.017 | 0.037 | 0.034 | 0.040 | 0.022 | 0.019 | 0.025 |

## LODO por fold

| fold | metric | n | minority | eligible | tfidf | frozen | ft | ft_minus_frozen | ft_minus_frozen_ci_low | ft_minus_frozen_ci_high | ft_minus_tfidf | ft_minus_tfidf_ci_low | ft_minus_tfidf_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| covid19br | auroc | 2215 | 851 | True | 0.675 | 0.627 | 0.744 | 0.117 | 0.093 | 0.143 | 0.068 | 0.043 | 0.093 |
| covid19br | macro_f1 | 2215 | 851 | True | 0.442 | 0.550 | 0.419 | -0.131 | -0.152 | -0.111 | -0.023 | -0.044 | -0.002 |
| fakebr | auroc | 7199 | 3599 | True | 0.735 | 0.738 | 0.752 | 0.014 | 0.005 | 0.024 | 0.018 | 0.005 | 0.030 |
| fakebr | macro_f1 | 7199 | 3599 | True | 0.673 | 0.605 | 0.624 | 0.019 | 0.006 | 0.032 | -0.049 | -0.063 | -0.035 |
| fakewhatsapp_br | auroc | 6088 | 2905 | True | 0.599 | 0.578 | 0.696 | 0.118 | 0.101 | 0.134 | 0.096 | 0.080 | 0.115 |
| fakewhatsapp_br | macro_f1 | 6088 | 2905 | True | 0.472 | 0.543 | 0.424 | -0.119 | -0.133 | -0.104 | -0.048 | -0.061 | -0.035 |
| llm4br300 | auroc | 294 | 143 | True | 0.987 | 0.934 | 0.976 | 0.042 | 0.009 | 0.080 | -0.011 | -0.033 | 0.006 |
| llm4br300 | macro_f1 | 294 | 143 | True | 0.939 | 0.900 | 0.939 | 0.038 | 0.004 | 0.070 | 0.000 | -0.031 | 0.034 |
| mumin_pt | auroc | 1366 | 49 | False | 0.757 | 0.773 | 0.874 | 0.101 | 0.043 | 0.164 | 0.117 | 0.055 | 0.186 |
| mumin_pt | macro_f1 | 1366 | 49 | False | 0.553 | 0.543 | 0.648 | 0.104 | 0.057 | 0.154 | 0.094 | 0.043 | 0.149 |
| selau_pfn | auroc | 22765 | 2701 | True | 0.624 | 0.569 | 0.611 | 0.042 | 0.031 | 0.053 | -0.014 | -0.024 | -0.002 |
| selau_pfn | macro_f1 | 22765 | 2701 | True | 0.408 | 0.434 | 0.473 | 0.039 | 0.033 | 0.045 | 0.065 | 0.058 | 0.071 |

| metric | contrast | folds | ft | frozen | diff | ci_low | ci_high | tfidf |
|---|---|---|---|---|---|---|---|---|
| auroc | ft − frozen | 5 | 0.756 | 0.689 | 0.067 | 0.057 | 0.076 |  |
| auroc | ft − tfidf | 5 | 0.756 |  | 0.032 | 0.023 | 0.039 | 0.724 |
| macro_f1 | ft − frozen | 5 | 0.576 | 0.606 | -0.031 | -0.040 | -0.023 |  |
| macro_f1 | ft − tfidf | 5 | 0.576 |  | -0.011 | -0.020 | -0.002 | 0.587 |

## Quedas do H3a por fonte

| source | drop_tfidf | drop_frozen | drop_ft | ft_minus_frozen | ft_minus_frozen_ci_low | ft_minus_frozen_ci_high | ft_minus_tfidf | ft_minus_tfidf_ci_low | ft_minus_tfidf_ci_high |
|---|---|---|---|---|---|---|---|---|---|
| covid19br | 0.253 | 0.116 | 0.315 | 0.199 | 0.173 | 0.224 | 0.062 | 0.037 | 0.086 |
| fakebr | 0.207 | 0.300 | 0.362 | 0.062 | 0.049 | 0.076 | 0.155 | 0.141 | 0.171 |
| fakewhatsapp_br | 0.207 | 0.098 | 0.314 | 0.216 | 0.200 | 0.233 | 0.107 | 0.090 | 0.123 |
| llm4br300 | 0.020 | -0.008 | 0.017 | 0.025 | -0.003 | 0.053 | -0.003 | -0.027 | 0.021 |
| selau_pfn | 0.206 | 0.168 | 0.193 | 0.025 | 0.015 | 0.035 | -0.013 | -0.024 | -0.001 |

## Sondas: ajustado − congelado por camada (L0)

| layer | task | metric | frozen | ft | diff | ci_low | ci_high |
|---|---|---|---|---|---|---|---|
| 0 | src6 | macro_f1 | 0.520 | 0.521 | 0.001 | -0.001 | 0.002 |
| 0 | prov5 | macro_f1 | 0.616 | 0.617 | 0.001 | -0.000 | 0.002 |
| 0 | genre3 | macro_f1 | 0.868 | 0.868 | 0.000 | -0.001 | 0.001 |
| 0 | pair | macro_f1 | 0.888 | 0.889 | 0.001 | -0.001 | 0.002 |
| 0 | veracity | auroc | 0.792 | 0.796 | 0.004 | 0.003 | 0.005 |
| 0 | b4r | auroc | 0.685 | 0.688 | 0.003 | 0.003 | 0.003 |
| 1 | src6 | macro_f1 | 0.533 | 0.538 | 0.006 | 0.004 | 0.008 |
| 1 | prov5 | macro_f1 | 0.632 | 0.632 | -0.001 | -0.003 | 0.002 |
| 1 | genre3 | macro_f1 | 0.879 | 0.880 | 0.001 | -0.000 | 0.003 |
| 1 | pair | macro_f1 | 0.892 | 0.893 | 0.001 | -0.002 | 0.005 |
| 1 | veracity | auroc | 0.804 | 0.811 | 0.006 | 0.005 | 0.008 |
| 1 | b4r | auroc | 0.685 | 0.691 | 0.006 | 0.006 | 0.007 |
| 2 | src6 | macro_f1 | 0.551 | 0.556 | 0.005 | 0.002 | 0.008 |
| 2 | prov5 | macro_f1 | 0.653 | 0.658 | 0.005 | 0.002 | 0.007 |
| 2 | genre3 | macro_f1 | 0.889 | 0.891 | 0.002 | 0.001 | 0.004 |
| 2 | pair | macro_f1 | 0.893 | 0.896 | 0.003 | -0.001 | 0.007 |
| 2 | veracity | auroc | 0.818 | 0.828 | 0.011 | 0.009 | 0.012 |
| 2 | b4r | auroc | 0.688 | 0.699 | 0.011 | 0.010 | 0.012 |
| 3 | src6 | macro_f1 | 0.561 | 0.563 | 0.002 | -0.000 | 0.005 |
| 3 | prov5 | macro_f1 | 0.654 | 0.662 | 0.008 | 0.006 | 0.011 |
| 3 | genre3 | macro_f1 | 0.894 | 0.897 | 0.003 | 0.001 | 0.005 |
| 3 | pair | macro_f1 | 0.889 | 0.891 | 0.002 | -0.002 | 0.007 |
| 3 | veracity | auroc | 0.825 | 0.839 | 0.015 | 0.013 | 0.016 |
| 3 | b4r | auroc | 0.691 | 0.705 | 0.013 | 0.012 | 0.014 |
| 4 | src6 | macro_f1 | 0.566 | 0.579 | 0.013 | 0.009 | 0.016 |
| 4 | prov5 | macro_f1 | 0.665 | 0.678 | 0.013 | 0.010 | 0.016 |
| 4 | genre3 | macro_f1 | 0.898 | 0.905 | 0.007 | 0.005 | 0.009 |
| 4 | pair | macro_f1 | 0.895 | 0.897 | 0.001 | -0.005 | 0.007 |
| 4 | veracity | auroc | 0.829 | 0.852 | 0.023 | 0.020 | 0.025 |
| 4 | b4r | auroc | 0.695 | 0.715 | 0.020 | 0.019 | 0.021 |
| 5 | src6 | macro_f1 | 0.570 | 0.583 | 0.012 | 0.009 | 0.015 |
| 5 | prov5 | macro_f1 | 0.659 | 0.679 | 0.020 | 0.016 | 0.024 |
| 5 | genre3 | macro_f1 | 0.900 | 0.909 | 0.010 | 0.008 | 0.012 |
| 5 | pair | macro_f1 | 0.897 | 0.901 | 0.004 | -0.001 | 0.009 |
| 5 | veracity | auroc | 0.834 | 0.868 | 0.033 | 0.030 | 0.036 |
| 5 | b4r | auroc | 0.692 | 0.720 | 0.028 | 0.026 | 0.029 |
| 6 | src6 | macro_f1 | 0.573 | 0.581 | 0.007 | 0.003 | 0.011 |
| 6 | prov5 | macro_f1 | 0.667 | 0.684 | 0.017 | 0.013 | 0.022 |
| 6 | genre3 | macro_f1 | 0.898 | 0.911 | 0.012 | 0.010 | 0.014 |
| 6 | pair | macro_f1 | 0.897 | 0.902 | 0.006 | -0.001 | 0.012 |
| 6 | veracity | auroc | 0.835 | 0.876 | 0.041 | 0.038 | 0.044 |
| 6 | b4r | auroc | 0.693 | 0.727 | 0.033 | 0.032 | 0.035 |
| 7 | src6 | macro_f1 | 0.573 | 0.587 | 0.014 | 0.010 | 0.018 |
| 7 | prov5 | macro_f1 | 0.667 | 0.696 | 0.029 | 0.024 | 0.034 |
| 7 | genre3 | macro_f1 | 0.898 | 0.917 | 0.018 | 0.016 | 0.021 |
| 7 | pair | macro_f1 | 0.905 | 0.903 | -0.002 | -0.007 | 0.003 |
| 7 | veracity | auroc | 0.839 | 0.886 | 0.047 | 0.044 | 0.049 |
| 7 | b4r | auroc | 0.696 | 0.734 | 0.038 | 0.036 | 0.040 |
| 8 | src6 | macro_f1 | 0.580 | 0.600 | 0.019 | 0.015 | 0.023 |
| 8 | prov5 | macro_f1 | 0.670 | 0.706 | 0.036 | 0.031 | 0.040 |
| 8 | genre3 | macro_f1 | 0.905 | 0.925 | 0.020 | 0.018 | 0.022 |
| 8 | pair | macro_f1 | 0.907 | 0.911 | 0.004 | -0.002 | 0.010 |
| 8 | veracity | auroc | 0.850 | 0.902 | 0.051 | 0.048 | 0.054 |
| 8 | b4r | auroc | 0.698 | 0.737 | 0.039 | 0.037 | 0.041 |
| 9 | src6 | macro_f1 | 0.579 | 0.602 | 0.023 | 0.018 | 0.027 |
| 9 | prov5 | macro_f1 | 0.678 | 0.708 | 0.030 | 0.025 | 0.034 |
| 9 | genre3 | macro_f1 | 0.905 | 0.929 | 0.024 | 0.021 | 0.026 |
| 9 | pair | macro_f1 | 0.909 | 0.914 | 0.005 | -0.001 | 0.011 |
| 9 | veracity | auroc | 0.853 | 0.909 | 0.056 | 0.053 | 0.059 |
| 9 | b4r | auroc | 0.696 | 0.732 | 0.036 | 0.034 | 0.038 |
| 10 | src6 | macro_f1 | 0.587 | 0.608 | 0.020 | 0.016 | 0.025 |
| 10 | prov5 | macro_f1 | 0.679 | 0.714 | 0.034 | 0.029 | 0.040 |
| 10 | genre3 | macro_f1 | 0.906 | 0.933 | 0.027 | 0.025 | 0.030 |
| 10 | pair | macro_f1 | 0.915 | 0.913 | -0.001 | -0.008 | 0.006 |
| 10 | veracity | auroc | 0.856 | 0.915 | 0.058 | 0.055 | 0.061 |
| 10 | b4r | auroc | 0.697 | 0.735 | 0.038 | 0.036 | 0.040 |
| 11 | src6 | macro_f1 | 0.589 | 0.612 | 0.023 | 0.019 | 0.028 |
| 11 | prov5 | macro_f1 | 0.682 | 0.717 | 0.035 | 0.029 | 0.040 |
| 11 | genre3 | macro_f1 | 0.910 | 0.934 | 0.023 | 0.021 | 0.026 |
| 11 | pair | macro_f1 | 0.924 | 0.919 | -0.005 | -0.011 | 0.001 |
| 11 | veracity | auroc | 0.857 | 0.915 | 0.058 | 0.055 | 0.061 |
| 11 | b4r | auroc | 0.699 | 0.739 | 0.040 | 0.038 | 0.043 |
| 12 | src6 | macro_f1 | 0.584 | 0.602 | 0.018 | 0.013 | 0.023 |
| 12 | prov5 | macro_f1 | 0.682 | 0.712 | 0.030 | 0.025 | 0.035 |
| 12 | genre3 | macro_f1 | 0.908 | 0.931 | 0.023 | 0.021 | 0.026 |
| 12 | pair | macro_f1 | 0.924 | 0.906 | -0.018 | -0.025 | -0.011 |
| 12 | veracity | auroc | 0.853 | 0.917 | 0.064 | 0.061 | 0.067 |
| 12 | b4r | auroc | 0.701 | 0.751 | 0.049 | 0.046 | 0.052 |
