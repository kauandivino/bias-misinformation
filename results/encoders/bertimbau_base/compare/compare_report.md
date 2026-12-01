# Comparação TF-IDF × bertimbau_base (congelado) — R1, descritiva

Valores: `emb − tfidf`; IC 95% por bootstrap pareado (mesmos itens, mesmas reamostras).

## E1 — macro-F1 de identificação da fonte

| task | variant | level | tfidf | emb | diff_mean | diff_min | diff_max | folds_emb_higher | folds |
|---|---|---|---|---|---|---|---|---|---|
| pair:covid19br\|fakewhatsapp_br | all | L0 | 0.977 | 0.913 | -0.064 | -0.106 | -0.040 | 0 | 5 |
| pair:covid19br\|fakewhatsapp_br | all | L4 | 0.975 | 0.921 | -0.054 | -0.068 | -0.033 | 0 | 5 |
| pair:covid19br\|fakewhatsapp_br | all | L5 | 0.821 | 0.747 | -0.074 | -0.085 | -0.062 | 0 | 5 |
| pair:mumin_pt\|selau_pfn | all | L0 | 0.653 | 0.554 | -0.098 | -0.110 | -0.084 | 0 | 5 |
| pair:mumin_pt\|selau_pfn | all | L4 | 0.635 | 0.535 | -0.100 | -0.114 | -0.084 | 0 | 5 |
| prov5 | all | L0 | 0.820 | 0.758 | -0.062 | -0.090 | -0.038 | 0 | 5 |
| prov5 | all | L4 | 0.792 | 0.699 | -0.093 | -0.109 | -0.083 | 0 | 5 |
| prov5 | all | L5 | 0.494 | 0.454 | -0.040 | -0.050 | -0.031 | 0 | 5 |
| prov5 | all | L6 | 0.448 | 0.428 | -0.020 | -0.026 | -0.012 | 0 | 5 |
| prov5 | fake_only | L0 | 0.717 | 0.692 | -0.025 | -0.034 | -0.012 | 0 | 5 |
| prov5 | fake_only | L4 | 0.704 | 0.646 | -0.059 | -0.080 | -0.044 | 0 | 5 |
| prov5 | true_only | L0 | 0.935 | 0.924 | -0.012 | -0.028 | 0.010 | 2 | 5 |
| prov5 | true_only | L4 | 0.911 | 0.865 | -0.045 | -0.058 | -0.025 | 0 | 5 |
| src6 | all | L0 | 0.720 | 0.662 | -0.059 | -0.073 | -0.045 | 0 | 5 |
| src6 | all | L4 | 0.690 | 0.609 | -0.081 | -0.100 | -0.068 | 0 | 5 |

## E2 — PSR no RG agrupado

| b_prov | metric | psr_tfidf | tfidf_ci_low | tfidf_ci_high | psr_emb | emb_ci_low | emb_ci_high | diff | diff_ci_low | diff_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 | auroc | 0.719 | 0.710 | 0.728 | 0.729 | 0.720 | 0.739 | 0.011 | 0.002 | 0.019 |
| B1 | macro_f1 | 0.677 | 0.669 | 0.686 | 0.726 | 0.717 | 0.736 | 0.049 | 0.039 | 0.060 |
| B2 | auroc | 0.570 | 0.558 | 0.582 | 0.622 | 0.611 | 0.633 | 0.052 | 0.043 | 0.063 |
| B2 | macro_f1 | 0.431 | 0.419 | 0.444 | 0.637 | 0.626 | 0.651 | 0.206 | 0.190 | 0.221 |
| B4 | auroc | 0.521 | 0.508 | 0.533 | 0.583 | 0.572 | 0.594 | 0.062 | 0.051 | 0.073 |
| B4 | macro_f1 | 0.645 | 0.634 | 0.657 | 0.706 | 0.694 | 0.718 | 0.061 | 0.046 | 0.074 |

## E2 — desempenho

| protocol | model | metric | tfidf | emb | diff | diff_ci_low | diff_ci_high |
|---|---|---|---|---|---|---|---|
| RG | F1 | auroc | 0.857 | 0.851 | -0.005 | -0.009 | -0.001 |
| RG | F1 | macro_f1 | 0.766 | 0.742 | -0.024 | -0.028 | -0.018 |
| RG | B2 | auroc | 0.703 | 0.719 | 0.015 | 0.012 | 0.019 |
| RG | B2 | macro_f1 | 0.569 | 0.625 | 0.056 | 0.051 | 0.061 |
| RG | B4 | auroc | 0.686 | 0.705 | 0.019 | 0.015 | 0.023 |
| RG | B4 | macro_f1 | 0.643 | 0.647 | 0.004 | 0.001 | 0.008 |
| LODO | F1 | auroc | 0.508 | 0.574 | 0.066 | 0.060 | 0.072 |
| LODO | F1 | macro_f1 | 0.490 | 0.530 | 0.040 | 0.035 | 0.045 |

## E2 — queda RG → LODO (H3a)

| source | metric | drop_tfidf | drop_emb | diff | diff_ci_low | diff_ci_high |
|---|---|---|---|---|---|---|
| covid19br | macro_f1 | 0.253 | 0.116 | -0.137 | -0.163 | -0.111 |
| fakebr | macro_f1 | 0.207 | 0.300 | 0.093 | 0.080 | 0.106 |
| fakewhatsapp_br | macro_f1 | 0.207 | 0.098 | -0.109 | -0.127 | -0.093 |
| llm4br300 | macro_f1 | 0.020 | -0.008 | -0.028 | -0.056 | -0.001 |
| selau_pfn | macro_f1 | 0.206 | 0.168 | -0.038 | -0.048 | -0.027 |
| MÉDIA | macro_f1 | 0.179 | 0.135 | -0.044 | -0.053 | -0.035 |
