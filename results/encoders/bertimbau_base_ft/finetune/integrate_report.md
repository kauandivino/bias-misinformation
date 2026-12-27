# A3 — importação do ajuste fino

## Treino

| job | protocol | fold | model | replicate | attempts | degenerate | best_epoch | best_val_macro_f1 | val_f1@e1 | val_f1@e2 | val_f1@e3 | train_min | infer_min | n_train | gpu | torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RG_0_F1_r0 | RG | 0 | F1 | 0 | 1 | False | 3 | 0.821 | 0.789 | 0.818 | 0.821 | 14.593 | 1.399 | 28747 | Tesla T4 | 2.11.0+cu130 |
| RG_1_F1_r0 | RG | 1 | F1 | 0 | 1 | False | 3 | 0.832 | 0.818 | 0.828 | 0.832 | 14.776 | 1.391 | 28746 | Tesla T4 | 2.11.0+cu130 |
| RG_2_F1_r0 | RG | 2 | F1 | 0 | 1 | False | 2 | 0.847 | 0.838 | 0.847 | 0.842 | 14.863 | 1.381 | 28747 | Tesla T4 | 2.11.0+cu130 |
| RG_3_F1_r0 | RG | 3 | F1 | 0 | 1 | False | 3 | 0.827 | 0.814 | 0.825 | 0.827 | 14.795 | 1.388 | 28745 | Tesla T4 | 2.11.0+cu130 |
| RG_4_F1_r0 | RG | 4 | F1 | 0 | 1 | False | 2 | 0.830 | 0.826 | 0.830 | 0.826 | 14.771 | 1.396 | 28748 | Tesla T4 | 2.11.0+cu130 |
| RG_0_B4_r0 | RG | 0 | B4 | 0 | 1 | False | 1 | 0.690 | 0.690 | 0.685 | 0.676 | 14.812 | 0.231 | 28747 | Tesla T4 | 2.11.0+cu130 |
| RG_1_B4_r0 | RG | 1 | B4 | 0 | 1 | False | 2 | 0.695 | 0.690 | 0.695 | 0.681 | 14.884 | 0.223 | 28746 | Tesla T4 | 2.11.0+cu130 |
| RG_2_B4_r0 | RG | 2 | B4 | 0 | 1 | False | 2 | 0.681 | 0.678 | 0.681 | 0.664 | 14.934 | 0.217 | 28747 | Tesla T4 | 2.11.0+cu130 |
| RG_3_B4_r0 | RG | 3 | B4 | 0 | 1 | False | 2 | 0.690 | 0.663 | 0.690 | 0.679 | 14.845 | 0.225 | 28745 | Tesla T4 | 2.11.0+cu130 |
| RG_4_B4_r0 | RG | 4 | B4 | 0 | 1 | False | 1 | 0.687 | 0.687 | 0.675 | 0.674 | 14.846 | 0.226 | 28748 | Tesla T4 | 2.11.0+cu130 |
| LODO_covid19br_F1_r0 | LODO | covid19br | F1 | 0 | 1 | False | 2 | 0.828 | 0.814 | 0.828 | 0.825 | 17.122 | 1.185 | 33923 | Tesla T4 | 2.11.0+cu130 |
| LODO_fakebr_F1_r0 | LODO | fakebr | F1 | 0 | 1 | False | 3 | 0.759 | 0.737 | 0.755 | 0.759 | 12.981 | 1.591 | 29455 | Tesla T4 | 2.11.0+cu130 |
| LODO_fakewhatsapp_br_F1_r0 | LODO | fakewhatsapp_br | F1 | 0 | 1 | False | 3 | 0.836 | 0.812 | 0.809 | 0.836 | 14.848 | 1.364 | 30429 | Tesla T4 | 2.11.0+cu130 |
| LODO_llm4br300_F1_r0 | LODO | llm4br300 | F1 | 0 | 1 | False | 3 | 0.818 | 0.787 | 0.816 | 0.818 | 18.179 | 1.108 | 35661 | Tesla T4 | 2.11.0+cu130 |
| LODO_mumin_pt_F1_r0 | LODO | mumin_pt | F1 | 0 | 1 | False | 3 | 0.817 | 0.782 | 0.807 | 0.817 | 17.607 | 1.100 | 33615 | Tesla T4 | 2.11.0+cu130 |
| LODO_selau_pfn_F1_r0 | LODO | selau_pfn | F1 | 0 | 1 | False | 3 | 0.874 | 0.854 | 0.867 | 0.874 | 10.563 | 1.279 | 14305 | Tesla T4 | 2.11.0+cu130 |
| RG_0_F1_r1 | RG | 0 | F1 | 1 | 1 | False | 3 | 0.828 | 0.800 | 0.821 | 0.828 | 14.615 | 0.232 | 28747 | Tesla T4 | 2.11.0+cu130 |
| RG_0_F1_r2 | RG | 0 | F1 | 2 | 1 | False | 3 | 0.821 | 0.804 | 0.820 | 0.821 | 14.703 | 0.231 | 28747 | Tesla T4 | 2.11.0+cu130 |

## Variabilidade entre sementes (RG fold 0, detector)

| replicate | seed | auroc | macro_f1 | intra_auroc_weighted | best_epoch |
|---|---|---|---|---|---|
| 0 | 3380958370 | 0.913 | 0.818 | 0.875 | 3 |
| 1 | 1492280205 | 0.918 | 0.823 | 0.875 | 3 |
| 2 | 1095370497 | 0.916 | 0.825 | 0.872 | 3 |

DP entre sementes: {'auroc': 0.0020866115841257737, 'macro_f1': 0.003565604353107278, 'intra_auroc_weighted': 0.0015631727285917742}

## Decisões (avaliador congelado)

{'H2': 'suportada', 'H3A': 'suportada'}
