# Adendo A2 — decisões (aplicação mecânica dos critérios congelados)

| hipotese | estimativa | ic95 | criterio | decisao |
|---|---|---|---|---|
| H5a·C | 0.492 | [0.486, 0.497] (camada 10) | máx. seletividade >= 0.3; refutação < 0.05; validade: controle <= 0.25 (obs. 0.103) | suportada |
| H5b·C | 0.028 | [0.019, 0.036] | queda ID − queda OOD >= 0.02 e IC inf > 0; refutação se IC sup < 0.02; validade: controle aleatório -0.007 [-0.012, -0.003] | suportada |
| H5·C |  |  | H5a·C e H5b·C suportadas; refutada se alguma for refutada | suportada |

## Leituras pré-registradas da tensão E1 × E2

- **P1**: {'L0': 'favorável forte', 'L4': 'favorável'}
- **P2**: {'B2': {'P2': 'contrária', 'within_emb': 'compatível com 0,5', 'within_tfidf': 'abaixo do acaso'}, 'B4': {'P2': 'favorável', 'within_emb': 'abaixo do acaso', 'within_tfidf': 'abaixo do acaso'}}
- **P3**: mista

## Brechas do A1 — as decisões mudam?

| analise | hipotese | a1 | a2 | mudou |
|---|---|---|---|---|
| G1 grade estendida | H1A·B | inconclusiva | inconclusiva | False |
| G1 grade estendida | H1B·B | inconclusiva | inconclusiva | False |
| G1 grade estendida | H1C·B | suportada | suportada | False |
| G1 grade estendida | H1D·B | exploratória | exploratória | False |
| G1 grade estendida | H1E·B | inconclusiva | inconclusiva | False |
| G1 grade estendida | H2·B | suportada | suportada | False |
| G1 grade estendida | H3A·B | inconclusiva | inconclusiva | False |
| G3 sem truncados (BERT) | H2·B | suportada | suportada | False |
| G3 sem truncados (BERT) | H3A·B | inconclusiva | inconclusiva | False |
| G3 sem truncados (BERT) | H3B·B | não suportada | não suportada | False |
| G3 sem truncados (BERT) | H3C·B | descritiva | descritiva | False |

## Ponte com o A1 (descritiva)

| medida | sonda_ultima_camada | a1 |
|---|---|---|
| AUROC RG agrupado: sonda veracity × A1 F1 | 0.853 | 0.851 |
| AUROC RG agrupado: sonda b4r × A1 B4 | 0.701 | 0.705 |
| AUROC RG agrupado: sonda b2r × A1 B2 | 0.707 | 0.719 |
| macro-F1 prov5 L0: sonda (agrupado) × A1 E1 (média dos folds, LinearSVC) | 0.682 | 0.758 |
| macro-F1 src6 L0: sonda (agrupado) × A1 E1 (média dos folds, LinearSVC) | 0.584 | 0.662 |

## Verificações

```
cgrid: {'e1': {'c_counts': {'0.0001': 5, '0.001': 10, '0.01': 12, '0.1': 2, '1.0': 1}, 'convergence_warnings': 6, 'decisions': {'H1A': 'inconclusiva', 'H1B': 'inconclusiva', 'H1C': 'suportada', 'H1D': 'exploratória', 'H1E': 'inconclusiva'}, 'share_c_outside_a1_grid': 0.5, 'v3_max_abs_diff_same_c': 0.0}, 'e2': {'c_counts': {'B2': {'0.01': 1, '0.1': 8, '1.0': 2}, 'B4': {'0.001': 10, '0.01': 1}, 'F1': {'0.01': 7, '0.1': 1, '1.0': 3}}, 'convergence_warnings': 0, 'decisions': {'H2': 'suportada', 'H3A': 'inconclusiva'}, 'share_c_outside_a1_grid': 0.30303030303030304, 'v3_max_abs_diff_same_c': 0.37240437100644896}}
tension: {'B1:emb:auroc_identity': 0.0, 'B1:emb:sum_identity': 0.0, 'B1:tfidf:auroc_identity': 0.0, 'B1:tfidf:sum_identity': 0.0, 'B1_within_minus_half': 0.00015934516709470437, 'B2:emb:auroc_identity': 0.0, 'B2:emb:sum_identity': 0.0, 'B2:tfidf:auroc_identity': 0.0, 'B2:tfidf:sum_identity': 0.0, 'B4:emb:auroc_identity': 0.0, 'B4:emb:sum_identity': 0.0, 'B4:tfidf:auroc_identity': 0.0, 'B4:tfidf:sum_identity': 0.0, 'F1:emb:auroc_identity': 0.0, 'F1:emb:sum_identity': 0.0, 'F1:tfidf:auroc_identity': 0.0, 'F1:tfidf:sum_identity': 0.0, 'w_within': 0.2433657581670059}
```
