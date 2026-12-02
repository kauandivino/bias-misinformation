# A2 — tensão E1 × E2 e brechas do A1

## T1 — custo de rótulo dos erros de identificação (emb − tfidf)

| level | measure | tfidf | emb | diff | ci_low | ci_high |
|---|---|---|---|---|---|---|
| L0 | bal_error | 0.216 | 0.211 | -0.005 | -0.021 | 0.012 |
| L0 | bal_cost | 0.065 | 0.057 | -0.008 | -0.014 | -0.001 |
| L0 | kappa | 0.299 | 0.270 | -0.029 | -0.051 | -0.004 |
| L0 | error | 0.067 | 0.093 | 0.026 | 0.023 | 0.030 |
| L0 | cost | 0.025 | 0.033 | 0.008 | 0.007 | 0.010 |
| L4 | bal_error | 0.244 | 0.265 | 0.022 | 0.004 | 0.038 |
| L4 | bal_cost | 0.073 | 0.071 | -0.003 | -0.009 | 0.004 |
| L4 | kappa | 0.301 | 0.267 | -0.034 | -0.055 | -0.014 |
| L4 | error | 0.093 | 0.131 | 0.039 | 0.034 | 0.043 |
| L4 | cost | 0.035 | 0.047 | 0.013 | 0.011 | 0.015 |

## T2 — AUROC em pares dentro/entre fontes

| model | rep | measure | point | ci_low | ci_high |
|---|---|---|---|---|---|
| F1 | tfidf | auroc | 0.857 | 0.853 | 0.861 |
| F1 | tfidf | auc_within | 0.786 | 0.779 | 0.793 |
| F1 | tfidf | auc_between | 0.879 | 0.876 | 0.883 |
| F1 | emb | auroc | 0.851 | 0.848 | 0.855 |
| F1 | emb | auc_within | 0.781 | 0.774 | 0.787 |
| F1 | emb | auc_between | 0.874 | 0.871 | 0.878 |
| B1 | tfidf | auroc | 0.756 | 0.755 | 0.758 |
| B1 | tfidf | auc_within | 0.500 | 0.492 | 0.507 |
| B1 | tfidf | auc_between | 0.839 | 0.839 | 0.839 |
| B1 | emb | auroc | 0.756 | 0.755 | 0.758 |
| B1 | emb | auc_within | 0.500 | 0.492 | 0.507 |
| B1 | emb | auc_between | 0.839 | 0.839 | 0.839 |
| B2 | tfidf | auroc | 0.703 | 0.700 | 0.706 |
| B2 | tfidf | auc_within | 0.424 | 0.417 | 0.431 |
| B2 | tfidf | auc_between | 0.793 | 0.790 | 0.796 |
| B2 | emb | auroc | 0.719 | 0.715 | 0.722 |
| B2 | emb | auc_within | 0.505 | 0.498 | 0.511 |
| B2 | emb | auc_between | 0.787 | 0.784 | 0.791 |
| B4 | tfidf | auroc | 0.686 | 0.682 | 0.689 |
| B4 | tfidf | auc_within | 0.428 | 0.421 | 0.436 |
| B4 | tfidf | auc_between | 0.768 | 0.765 | 0.772 |
| B4 | emb | auroc | 0.705 | 0.701 | 0.708 |
| B4 | emb | auc_within | 0.437 | 0.429 | 0.445 |
| B4 | emb | auc_between | 0.791 | 0.788 | 0.793 |

### Diferenças (emb − tfidf)

| model | measure | tfidf | emb | diff | ci_low | ci_high |
|---|---|---|---|---|---|---|
| F1 | auroc | 0.857 | 0.851 | -0.005 | -0.009 | -0.001 |
| F1 | auc_within | 0.786 | 0.781 | -0.005 | -0.012 | 0.002 |
| F1 | auc_between | 0.879 | 0.874 | -0.005 | -0.009 | -0.002 |
| F1 | share_between |  |  | 0.774 |  |  |
| B1 | auroc | 0.756 | 0.756 | 0.000 | 0.000 | 0.000 |
| B1 | auc_within | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 |
| B1 | auc_between | 0.839 | 0.839 | 0.000 | 0.000 | 0.000 |
| B1 | share_between |  |  |  |  |  |
| B2 | auroc | 0.703 | 0.719 | 0.015 | 0.012 | 0.019 |
| B2 | auc_within | 0.424 | 0.505 | 0.081 | 0.071 | 0.090 |
| B2 | auc_between | 0.793 | 0.787 | -0.006 | -0.009 | -0.002 |
| B2 | share_between |  |  | -0.273 |  |  |
| B4 | auroc | 0.686 | 0.705 | 0.019 | 0.016 | 0.023 |
| B4 | auc_within | 0.428 | 0.437 | 0.009 | -0.001 | 0.019 |
| B4 | auc_between | 0.768 | 0.791 | 0.022 | 0.019 | 0.025 |
| B4 | share_between |  |  | 0.887 |  |  |

## G2 — LODO por fold (AUROC = intrafonte)

| fold | metric | n | minority | eligible | tfidf | emb | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|---|---|---|
| covid19br | auroc | 2215 | 851 | True | 0.675 | 0.627 | -0.049 | -0.072 | -0.024 | 0.000 |
| covid19br | macro_f1 | 2215 | 851 | True | 0.442 | 0.550 | 0.108 | 0.087 | 0.130 | 0.000 |
| fakebr | auroc | 7199 | 3599 | True | 0.735 | 0.738 | 0.004 | -0.008 | 0.016 | 0.584 |
| fakebr | macro_f1 | 7199 | 3599 | True | 0.673 | 0.605 | -0.067 | -0.080 | -0.054 | 0.000 |
| fakewhatsapp_br | auroc | 6088 | 2905 | True | 0.599 | 0.578 | -0.021 | -0.036 | -0.007 | 0.000 |
| fakewhatsapp_br | macro_f1 | 6088 | 2905 | True | 0.472 | 0.543 | 0.071 | 0.057 | 0.085 | 0.000 |
| llm4br300 | auroc | 294 | 143 | True | 0.987 | 0.934 | -0.053 | -0.083 | -0.024 | 0.000 |
| llm4br300 | macro_f1 | 294 | 143 | True | 0.939 | 0.900 | -0.038 | -0.080 | 0.000 | 0.052 |
| mumin_pt | auroc | 1366 | 49 | False | 0.757 | 0.773 | 0.016 | -0.056 | 0.086 | 0.636 |
| mumin_pt | macro_f1 | 1366 | 49 | False | 0.553 | 0.543 | -0.010 | -0.052 | 0.031 | 0.646 |
| selau_pfn | auroc | 22765 | 2701 | True | 0.624 | 0.569 | -0.056 | -0.068 | -0.042 | 0.000 |
| selau_pfn | macro_f1 | 22765 | 2701 | True | 0.408 | 0.434 | 0.026 | 0.019 | 0.032 | 0.000 |

| metric | folds | tfidf | emb | diff | ci_low | ci_high |
|---|---|---|---|---|---|---|
| auroc | 5 | 0.724 | 0.689 | -0.035 | -0.043 | -0.026 |
| macro_f1 | 5 | 0.587 | 0.606 | 0.020 | 0.010 | 0.029 |

## G3 — decisões sem os textos truncados

| rep | hipotese | estimativa | ic95 | decisao | n_items_rg |
|---|---|---|---|---|---|
| tfidf | H2 | 0.534 | [0.520, 0.547] | suportada | 38469 |
| tfidf | H3A | 0.194 | por fonte em h3a_per_source | suportada | 38469 |
| tfidf | H3B | 0.588 | por fold em h3b_folds | não suportada | 38469 |
| tfidf | H3C | 0.028 | [0.024, 0.031] | descritiva | 38469 |
| emb | H2 | 0.587 | [0.574, 0.600] | suportada | 38469 |
| emb | H3A | 0.138 | por fonte em h3a_per_source | inconclusiva | 38469 |
| emb | H3B | 0.569 | por fold em h3b_folds | não suportada | 38469 |
| emb | H3C | 0.004 | [0.002, 0.007] | descritiva | 38469 |

## Leituras pré-registradas

```
{'P1': {'L0': 'favorável forte', 'L4': 'favorável'}, 'P2': {'B2': {'P2': 'contrária', 'within_tfidf': 'abaixo do acaso', 'within_emb': 'compatível com 0,5'}, 'B4': {'P2': 'favorável', 'within_tfidf': 'abaixo do acaso', 'within_emb': 'abaixo do acaso'}}}
```
