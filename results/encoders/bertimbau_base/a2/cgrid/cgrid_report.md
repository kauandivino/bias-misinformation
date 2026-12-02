# A2 / G1 — grade de C estendida (sensibilidade do A1)

Grade: [0.0001, 0.001, 0.01, 0.1, 1.0] (A1: [0.01, 0.1, 1.0]).

## E1 — C escolhido × A1

| task | variant | level | fold | C | C_a1 | macro_f1 | macro_f1_a1 |
|---|---|---|---|---|---|---|---|
| prov5 | all | L4 | 0 | 0.001 | 0.010 | 0.690 | 0.694 |
| prov5 | fake_only | L4 | 0 | 0.001 | 0.010 | 0.643 | 0.627 |
| prov5 | true_only | L4 | 0 | 0.010 | 0.010 | 0.877 | 0.877 |
| pair:covid19br\|fakewhatsapp_br | all | L4 | 0 | 0.001 | 0.010 | 0.909 | 0.909 |
| pair:mumin_pt\|selau_pfn | all | L4 | 0 | 0.010 | 0.010 | 0.538 | 0.538 |
| prov5 | all | L4 | 1 | 0.001 | 0.010 | 0.702 | 0.701 |
| prov5 | fake_only | L4 | 1 | 0.001 | 0.010 | 0.665 | 0.665 |
| prov5 | true_only | L4 | 1 | 0.010 | 0.010 | 0.879 | 0.879 |
| pair:covid19br\|fakewhatsapp_br | all | L4 | 1 | 0.010 | 0.010 | 0.935 | 0.935 |
| pair:mumin_pt\|selau_pfn | all | L4 | 1 | 0.001 | 1.000 | 0.541 | 0.539 |
| prov5 | all | L4 | 2 | 0.010 | 0.010 | 0.715 | 0.715 |
| prov5 | fake_only | L4 | 2 | 0.010 | 0.010 | 0.660 | 0.660 |
| prov5 | true_only | L4 | 2 | 0.010 | 0.010 | 0.872 | 0.872 |
| pair:covid19br\|fakewhatsapp_br | all | L4 | 2 | 0.010 | 0.010 | 0.923 | 0.923 |
| pair:mumin_pt\|selau_pfn | all | L4 | 2 | 1.000 | 1.000 | 0.525 | 0.525 |
| prov5 | all | L4 | 3 | 0.100 | 0.100 | 0.695 | 0.695 |
| prov5 | fake_only | L4 | 3 | 0.001 | 0.100 | 0.662 | 0.647 |
| prov5 | true_only | L4 | 3 | 0.010 | 0.010 | 0.853 | 0.853 |
| pair:covid19br\|fakewhatsapp_br | all | L4 | 3 | 0.001 | 0.010 | 0.933 | 0.937 |
| pair:mumin_pt\|selau_pfn | all | L4 | 3 | 0.100 | 0.100 | 0.536 | 0.536 |
| prov5 | all | L4 | 4 | 0.001 | 0.010 | 0.681 | 0.689 |
| prov5 | fake_only | L4 | 4 | 0.010 | 0.010 | 0.629 | 0.629 |
| prov5 | true_only | L4 | 4 | 0.001 | 0.010 | 0.840 | 0.846 |
| pair:covid19br\|fakewhatsapp_br | all | L4 | 4 | 0.010 | 0.010 | 0.901 | 0.901 |
| pair:mumin_pt\|selau_pfn | all | L4 | 4 | 0.010 | 0.010 | 0.540 | 0.540 |
| prov5 | all | L5 | 0 | 0.000 | 0.010 | 0.463 | 0.447 |
| prov5 | all | L5 | 1 | 0.000 | 0.010 | 0.463 | 0.464 |
| prov5 | all | L5 | 2 | 0.000 | 1.000 | 0.466 | 0.457 |
| prov5 | all | L5 | 3 | 0.000 | 0.010 | 0.459 | 0.454 |
| prov5 | all | L5 | 4 | 0.000 | 0.010 | 0.465 | 0.449 |

## E2 — C escolhido × A1

| protocol | fold | model | C | convergence_warnings | C_a1 |
|---|---|---|---|---|---|
| RG | 0 | F1 | 1.000 | 0 | 1.000 |
| RG | 0 | B2 | 0.100 | 0 | 0.100 |
| RG | 0 | B4 | 0.001 | 0 | 0.010 |
| RG | 1 | F1 | 1.000 | 0 | 1.000 |
| RG | 1 | B2 | 0.100 | 0 | 0.100 |
| RG | 1 | B4 | 0.001 | 0 | 0.010 |
| RG | 2 | F1 | 1.000 | 0 | 1.000 |
| RG | 2 | B2 | 0.100 | 0 | 0.100 |
| RG | 2 | B4 | 0.001 | 0 | 0.010 |
| RG | 3 | F1 | 0.010 | 0 | 0.010 |
| RG | 3 | B2 | 0.100 | 0 | 0.100 |
| RG | 3 | B4 | 0.001 | 0 | 0.010 |
| RG | 4 | F1 | 0.100 | 0 | 0.100 |
| RG | 4 | B2 | 0.100 | 0 | 0.100 |
| RG | 4 | B4 | 0.001 | 0 | 0.010 |
| LODO | covid19br | F1 | 0.010 | 0 | 0.010 |
| LODO | covid19br | B2 | 1.000 | 0 | 1.000 |
| LODO | covid19br | B4 | 0.010 | 0 | 0.010 |
| LODO | fakebr | F1 | 0.010 | 0 | 0.010 |
| LODO | fakebr | B2 | 1.000 | 0 | 0.010 |
| LODO | fakebr | B4 | 0.001 | 0 | 0.010 |
| LODO | fakewhatsapp_br | F1 | 0.010 | 0 | 0.010 |
| LODO | fakewhatsapp_br | B2 | 0.100 | 0 | 0.100 |
| LODO | fakewhatsapp_br | B4 | 0.001 | 0 | 0.010 |
| LODO | llm4br300 | F1 | 0.010 | 0 | 0.010 |
| LODO | llm4br300 | B2 | 0.100 | 0 | 0.100 |
| LODO | llm4br300 | B4 | 0.001 | 0 | 0.010 |
| LODO | mumin_pt | F1 | 0.010 | 0 | 0.010 |
| LODO | mumin_pt | B2 | 0.100 | 0 | 0.100 |
| LODO | mumin_pt | B4 | 0.001 | 0 | 0.010 |
| LODO | selau_pfn | F1 | 0.010 | 0 | 0.010 |
| LODO | selau_pfn | B2 | 0.010 | 0 | 0.010 |
| LODO | selau_pfn | B4 | 0.001 | 0 | 1.000 |

## Resumo

```
{'e1': {'decisions': {'H1A': 'inconclusiva', 'H1B': 'inconclusiva', 'H1C': 'suportada', 'H1D': 'exploratória', 'H1E': 'inconclusiva'}, 'v3_max_abs_diff_same_c': 0.0, 'share_c_outside_a1_grid': 0.5, 'c_counts': {0.0001: 5, 0.001: 10, 0.01: 12, 0.1: 2, 1.0: 1}, 'convergence_warnings': 6}, 'e2': {'decisions': {'H2': 'suportada', 'H3A': 'inconclusiva'}, 'v3_max_abs_diff_same_c': 0.37240437100644896, 'share_c_outside_a1_grid': 0.30303030303030304, 'c_counts': {'B2': {0.01: 1, 0.1: 8, 1.0: 2}, 'B4': {0.001: 10, 0.01: 1}, 'F1': {0.01: 7, 0.1: 1, 1.0: 3}}, 'convergence_warnings': 0}}
```
