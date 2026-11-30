"""Testes estatísticos e correção para comparações múltiplas (pré-projeto §10.2)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def holm(pvalues) -> np.ndarray:
    """Correção de Holm–Bonferroni (controle do FWER). Mantém a ordem de entrada."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def mcnemar(y, pred_a, pred_b) -> dict[str, float]:
    """McNemar para dois classificadores sobre as mesmas instâncias.

    Exato (binomial) quando há < 25 pares discordantes; caso contrário qui-quadrado com correção.
    """
    y, a, b = (np.asarray(v).astype(int) for v in (y, pred_a, pred_b))
    ca, cb = a == y, b == y
    n01 = int((ca & ~cb).sum())  # a acerta, b erra
    n10 = int((~ca & cb).sum())
    n = n01 + n10
    if n == 0:
        return {"n01": n01, "n10": n10, "statistic": 0.0, "p_value": 1.0, "method": "none"}
    if n < 25:
        p = float(stats.binomtest(n01, n, 0.5).pvalue)
        return {"n01": n01, "n10": n10, "statistic": float(n01), "p_value": p, "method": "exact"}
    chi2 = (abs(n01 - n10) - 1) ** 2 / n
    return {"n01": n01, "n10": n10, "statistic": float(chi2), "p_value": float(stats.chi2.sf(chi2, 1)),
            "method": "chi2_cc"}


def wilcoxon_paired(a, b) -> dict[str, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return {"statistic": 0.0, "p_value": 1.0}
    r = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(r.statistic), "p_value": float(r.pvalue)}


def cliffs_delta(a, b) -> float:
    """Tamanho de efeito não paramétrico: P(a > b) - P(a < b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = (a[:, None] > b[None, :]).mean()
    lt = (a[:, None] < b[None, :]).mean()
    return float(gt - lt)
