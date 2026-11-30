"""Permutação condicional de rótulos (pré-projeto §9.5.3 — contribuição metodológica central).

Permutar os rótulos DENTRO de cada estrato (ex.: fonte) preserva exatamente P(y | estrato) e
destrói qualquer relação entre o conteúdo e o rótulo dentro do estrato. Um modelo treinado com
esses rótulos só pode aprender a identificar o estrato a partir do texto; seu desempenho no teste
(com rótulos verdadeiros) estima o quanto é alcançável SÓ com proveniência.

Estratos compostos (ex.: fonte × faixa de comprimento) estimam o alcançável com proveniência +
o artefato usado na estratificação.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def permute_within(labels, strata, rng: np.random.Generator) -> np.ndarray:
    labels = np.asarray(labels).copy()
    strata = np.asarray(strata)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        labels[idx] = labels[rng.permutation(idx)]
    return labels


def length_bins(n_tokens, n_bins: int = 5) -> np.ndarray:
    """Faixas de comprimento por quantis globais (para estratos fonte × comprimento)."""
    s = pd.Series(np.asarray(n_tokens, dtype=float))
    return pd.qcut(s.rank(method="first"), q=n_bins, labels=False).to_numpy()
