"""Bootstrap estratificado RÁPIDO por pesos (exatamente equivalente à reamostragem explícita).

Cada reamostra é representada por pesos inteiros w_i = nº de vezes que o item i foi sorteado
(sorteio com reposição DENTRO de cada estrato). Métricas ponderadas por esses pesos são idênticas
às métricas calculadas sobre o vetor reamostrado explicitamente (testado em
tests/test_fast_bootstrap.py). Vantagem: ordena os escores uma única vez e avalia cada reamostra em
O(n), viabilizando 1.000 reamostras para todos os modelos/folds/protocolos.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

NAN = float("nan")


# ----------------------------------------------------------------------------- pesos
def stratified_weights(strata: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Matriz (n_boot, n) de contagens; reamostragem com reposição dentro de cada estrato."""
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    n = strata.size
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    w = np.zeros((n_boot, n), dtype=np.float64)
    for b in range(n_boot):
        for g in groups:
            w[b, g] = np.bincount(rng.integers(0, g.size, g.size), minlength=g.size)
    return w


# ------------------------------------------------------------------------- métricas ponderadas
class _AucPrep:
    """Pré-processamento de AUROC: ordena uma vez e agrupa empates."""

    def __init__(self, y: np.ndarray, score: np.ndarray) -> None:
        self.order = np.argsort(score, kind="mergesort")
        s = np.asarray(score, dtype=float)[self.order]
        self.y = np.asarray(y, dtype=float)[self.order]
        _, self.grp = np.unique(s, return_inverse=True)
        self.n_groups = int(self.grp.max()) + 1 if s.size else 0

    def auc(self, w: np.ndarray) -> float:
        w = w[self.order]
        wp = np.bincount(self.grp, weights=w * self.y, minlength=self.n_groups)
        wn = np.bincount(self.grp, weights=w * (1 - self.y), minlength=self.n_groups)
        p, q = wp.sum(), wn.sum()
        if p <= 0 or q <= 0:
            return NAN
        below = np.cumsum(wn) - wn
        return float(np.sum(wp * (below + 0.5 * wn)) / (p * q))


def weighted_auroc(y: np.ndarray, score: np.ndarray, w: np.ndarray) -> float:
    return _AucPrep(y, score).auc(np.asarray(w, dtype=float))


def weighted_macro_f1(y: np.ndarray, score: np.ndarray, w: np.ndarray, threshold: float = 0.5) -> float:
    y = np.asarray(y, dtype=float)
    p = (np.asarray(score, dtype=float) >= threshold).astype(float)
    w = np.asarray(w, dtype=float)
    tp, fp = np.sum(w * y * p), np.sum(w * (1 - y) * p)
    fn, tn = np.sum(w * y * (1 - p)), np.sum(w * (1 - y) * (1 - p))
    f_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) > 0 else 0.0
    return float((f_pos + f_neg) / 2)


def _batch_macro_f1(y: np.ndarray, score: np.ndarray, W: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    p = (np.asarray(score, dtype=float) >= threshold).astype(float)
    tp, fp = W @ (y * p), W @ ((1 - y) * p)
    fn, tn = W @ (y * (1 - p)), W @ ((1 - y) * (1 - p))
    with np.errstate(divide="ignore", invalid="ignore"):
        f_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    return (f_pos + f_neg) / 2


# ------------------------------------------------------------------------- interface
def metric_replicates(metric: str, y: np.ndarray, score: np.ndarray, W: np.ndarray,
                      threshold: float = 0.5) -> np.ndarray:
    if metric == "auroc":
        prep = _AucPrep(y, score)
        return np.array([prep.auc(w) for w in W])
    if metric == "macro_f1":
        return _batch_macro_f1(y, score, W, threshold)
    raise ValueError(metric)


def point(metric: str, y: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> float:
    ones = np.ones(len(y))
    return weighted_auroc(y, score, ones) if metric == "auroc" else weighted_macro_f1(y, score, ones, threshold)


def _ci(vals: np.ndarray, alpha: float) -> tuple[float, float]:
    vals = vals[~np.isnan(vals)]
    if not vals.size:
        return NAN, NAN
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def ci(metric: str, y, score, W: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    reps = metric_replicates(metric, y, score, W)
    lo, hi = _ci(reps, alpha)
    return {"point": point(metric, y, score), "ci_low": lo, "ci_high": hi,
            "p_below_half": float(np.mean(reps[~np.isnan(reps)] >= 0.5)) if metric == "auroc" else NAN}


def paired_diff(metric: str, y, score_a, score_b, W: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """M(a) − M(b) nas mesmas reamostras; p bilateral pela proporção de diferenças com sinal oposto."""
    y = np.asarray(y)
    ra = metric_replicates(metric, y, np.asarray(score_a, float), W)
    rb = metric_replicates(metric, y, np.asarray(score_b, float), W)
    d = ra - rb
    d = d[~np.isnan(d)]
    pt = point(metric, y, np.asarray(score_a, float)) - point(metric, y, np.asarray(score_b, float))
    lo, hi = _ci(d, alpha)
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0)) if d.size else NAN
    return {"diff": float(pt), "ci_low": lo, "ci_high": hi, "p_value": float(min(1.0, p))}


def psr_ci(metric: str, y, score_model, score_prov, score_triv, W: np.ndarray,
           alpha: float = 0.05) -> dict[str, float]:
    from provbias.eval.metrics import psr

    y = np.asarray(y)
    rm, rp, rt = (metric_replicates(metric, y, np.asarray(s, float), W) for s in (score_model, score_prov, score_triv))
    reps = np.array([psr(a, b, c) for a, b, c in zip(rm, rp, rt, strict=True)])
    pt = psr(*(point(metric, y, np.asarray(s, float)) for s in (score_model, score_prov, score_triv)))
    lo, hi = _ci(reps, alpha)
    return {"point": float(pt), "ci_low": lo, "ci_high": hi}


def explicit_resample_metric(metric_fn: Callable, arrays: Sequence[np.ndarray], counts: np.ndarray) -> float:
    """Referência lenta (para testes): repete cada item ``counts[i]`` vezes e calcula a métrica."""
    rep = [np.repeat(a, counts.astype(int)) for a in arrays]
    return metric_fn(*rep)
