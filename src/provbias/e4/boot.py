"""Bootstrap por pesos para o A2: macro-F1 multiclasse e AUROC decomposto em pares dentro/entre fontes.

Mesma ideia de ``provbias.eval.fast_bootstrap``: cada reamostra é um vetor de contagens ``w`` (quantas
vezes o item foi sorteado), e a métrica ponderada por ``w`` é idêntica à métrica na amostra
reamostrada explicitamente (testado em tests/test_e4.py).

Decomposição do AUROC. Para um escore ``s`` com rótulo binário ``y`` e grupo (fonte) ``g``, o AUROC é a
fração de pares (falsa, verdadeira) ordenados corretamente (empates valem 1/2). Separando os pares
em mesma fonte e fontes diferentes:

    AUROC = w_dentro · AUC_dentro + w_entre · AUC_entre,

com ``w_dentro = sum_g n1_g n0_g / (N1 N0)``. ``AUC_dentro`` é o AUROC intrafonte agregado (pesos
n1_g n0_g) e ``AUC_entre`` mede só a ordenação ENTRE fontes. Um escore constante dentro de cada fonte
(B1) tem ``AUC_dentro = 0,5`` exatamente.
"""

from __future__ import annotations

import numpy as np

NAN = float("nan")


# ---------------------------------------------------------------------- macro-F1 multiclasse
def macro_f1_replicates(t: np.ndarray, p: np.ndarray, classes, W: np.ndarray) -> np.ndarray:
    """macro-F1 (média sobre ``classes``) para cada linha de ``W`` (n_boot × n)."""
    t, p = np.asarray(t), np.asarray(p)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    f = []
    for c in classes:
        tc, pc = (t == c), (p == c)
        tp = W @ (tc & pc).astype(float)
        fp = W @ (~tc & pc).astype(float)
        fn = W @ (tc & ~pc).astype(float)
        den = 2 * tp + fp + fn
        with np.errstate(divide="ignore", invalid="ignore"):
            f.append(np.where(den > 0, 2 * tp / den, 0.0))
    return np.mean(f, axis=0)


def macro_f1_point(t, p, classes) -> float:
    return float(macro_f1_replicates(t, p, classes, np.ones((1, len(t))))[0])


# ---------------------------------------------------------------------- pares do AUROC
class _Pairs:
    """Contagem ponderada de pares (positivo, negativo) bem ordenados, com empates = 1/2."""

    def __init__(self, y: np.ndarray, s: np.ndarray) -> None:
        self.order = np.argsort(s, kind="mergesort")
        ss = np.asarray(s, dtype=float)[self.order]
        self.y = np.asarray(y, dtype=float)[self.order]
        _, self.grp = np.unique(ss, return_inverse=True)
        self.k = int(self.grp.max()) + 1 if ss.size else 0

    def counts(self, w: np.ndarray) -> tuple[float, float]:
        """(pares bem ordenados ponderados, total de pares ponderado)."""
        w = np.asarray(w, dtype=float)[self.order]
        wp = np.bincount(self.grp, weights=w * self.y, minlength=self.k)
        wn = np.bincount(self.grp, weights=w * (1 - self.y), minlength=self.k)
        below = np.cumsum(wn) - wn
        return float(np.sum(wp * (below + 0.5 * wn))), float(wp.sum() * wn.sum())


class AucDecomposition:
    """AUROC total, dentro e entre grupos, para um escore; avalia muitos vetores de pesos."""

    def __init__(self, y, s, groups) -> None:
        y, s, g = np.asarray(y), np.asarray(s, dtype=float), np.asarray(groups)
        self.total = _Pairs(y, s)
        self.parts = [(np.flatnonzero(g == k), _Pairs(y[g == k], s[g == k])) for k in np.unique(g)]

    def evaluate(self, w: np.ndarray) -> dict[str, float]:
        num, den = self.total.counts(w)
        wn = wd = 0.0
        for idx, pr in self.parts:
            a, b = pr.counts(np.asarray(w)[idx])
            wn += a
            wd += b
        out = {"auroc": num / den if den > 0 else NAN,
               "auc_within": wn / wd if wd > 0 else NAN,
               "auc_between": (num - wn) / (den - wd) if den - wd > 0 else NAN,
               "w_within": wd / den if den > 0 else NAN}
        return out

    def replicates(self, W: np.ndarray) -> dict[str, np.ndarray]:
        rows = [self.evaluate(w) for w in np.atleast_2d(W)]
        return {k: np.array([r[k] for r in rows]) for k in rows[0]}

    def point(self) -> dict[str, float]:
        return self.evaluate(np.ones(self.total.y.size))


def ci(v: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if not v.size:
        return NAN, NAN
    lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
