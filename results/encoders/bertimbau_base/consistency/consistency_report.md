# Consistência do adendo A1 (TF-IDF × família)

Todas as verificações: **OK**.

## E2: pareamento e baselines

| scenario | n_pred_tfidf | n_pred_emb | same_keys | max_abs_diff_B0 | max_abs_diff_B1 | max_abs_diff_B3 | n_metric_rows_compared | max_abs_diff_metrics_and_ci | ok |
|---|---|---|---|---|---|---|---|---|---|
| main | 241748 | 241748 | True | 0.000 | 0.000 | 0.000 | 168 | 0.000 | True |
| S1 | 66152 | 66152 | True | 0.000 | 0.000 |  | 22 | 0.000 | True |
| S2 | 79266 | 79266 | True | 0.000 | 0.000 |  | 20 | 0.000 | True |
| S3 | 79854 | 79854 | True | 0.000 | 0.000 |  | 22 | 0.000 | True |
| S4 | 75236 | 75236 | True | 0.000 | 0.000 |  | 22 | 0.000 | True |

## Diagnósticos — E1

| level | task | variant | fits | folds_with_warning | warnings | c_selected | study |
|---|---|---|---|---|---|---|---|
| L0 | pair:covid19br\|fakewhatsapp_br | all | 5 | 0 | 0 | 0.01×4, 0.1×1 | E1 |
| L0 | pair:mumin_pt\|selau_pfn | all | 5 | 0 | 0 | 0.01×3, 0.1×1, 1×1 | E1 |
| L0 | prov5 | all | 5 | 3 | 3 | 0.01×3, 0.1×2 | E1 |
| L0 | prov5 | fake_only | 5 | 5 | 5 | 0.01×5 | E1 |
| L0 | prov5 | true_only | 5 | 2 | 2 | 0.01×4, 0.1×1 | E1 |
| L0 | src6 | all | 5 | 1 | 1 | 0.01×4, 0.1×1 | E1 |
| L4 | pair:covid19br\|fakewhatsapp_br | all | 5 | 0 | 0 | 0.01×5 | E1 |
| L4 | pair:mumin_pt\|selau_pfn | all | 5 | 0 | 0 | 0.01×2, 0.1×1, 1×2 | E1 |
| L4 | prov5 | all | 5 | 0 | 0 | 0.01×4, 0.1×1 | E1 |
| L4 | prov5 | fake_only | 5 | 4 | 4 | 0.01×4, 0.1×1 | E1 |
| L4 | prov5 | true_only | 5 | 2 | 2 | 0.01×5 | E1 |
| L4 | src6 | all | 5 | 1 | 1 | 0.01×4, 0.1×1 | E1 |
| L5 | pair:covid19br\|fakewhatsapp_br | all | 5 | 0 | 0 | 0.01×4, 0.1×1 | E1 |
| L5 | prov5 | all | 5 | 0 | 0 | 0.01×4, 1×1 | E1 |
| L6 | prov5 | all | 5 | 0 | 0 | 0.01×4, 1×1 | E1 |

## Diagnósticos — E2

| scenario | model | fits | folds_with_warning | warnings | c_selected | study |
|---|---|---|---|---|---|---|
| S1 | B4 | 11 | 0 | 0 | 0.01×9, 1×2 | E2 |
| S1 | F1 | 11 | 0 | 0 | 0.01×6, 0.1×3, 1×2 | E2 |
| S2 | B4 | 10 | 0 | 0 | 0.01×10 | E2 |
| S2 | F1 | 10 | 0 | 0 | 0.01×5, 0.1×1, 1×4 | E2 |
| S3 | B4 | 11 | 0 | 0 | 0.01×9, 0.1×1, 1×1 | E2 |
| S3 | F1 | 11 | 0 | 0 | 0.01×4, 0.1×3, 1×4 | E2 |
| S4 | B4 | 11 | 0 | 0 | 0.01×10, 1×1 | E2 |
| S4 | F1 | 11 | 0 | 0 | 0.01×5, 0.1×2, 1×4 | E2 |
| main | B2 | 19 | 0 | 0 | 0.01×3, 0.1×11, 1×5 | E2 |
| main | B4 | 56 | 0 | 0 | 0.01×27, 0.1×12, 1×17 | E2 |
| main | F1 | 56 | 0 | 0 | 0.01×36, 0.1×14, 1×6 | E2 |
