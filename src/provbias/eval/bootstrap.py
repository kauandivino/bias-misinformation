"""Bootstrap estratificado (por fonte × rótulo) para intervalos de confiança e diferenças pareadas.

Estratificar garante que cada reamostra preserva a composição do teste (e que AUROC/macro-F1
permaneçam definidos), em vez de deixar o PortugueseFakeNews/Selau dominar a variância.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

MetricFn = Callable[[np.ndarray, np.ndarray], float]


def stratified_indices(strata: np.ndarray, n_boot: int, rng: np.random.Generator):
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for _ in range(n_boot):
        yield np.concatenate([g[rng.integers(0, g.size, g.size)] for g in groups])


def bootstrap_ci(metric: MetricFn, y: np.ndarray, score: np.ndarray, strata: np.ndarray,
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    point = metric(y, score)
    vals = np.array([metric(y[i], score[i]) for i in stratified_indices(strata, n_boot, rng)])
    vals = vals[~np.isnan(vals)]
    lo, hi = (np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if vals.size else (np.nan, np.nan))
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_boot_valid": int(vals.size)}


def paired_bootstrap_diff(metric: MetricFn, y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
                          strata: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
                          seed: int = 0) -> dict[str, float]:
    """Diferença M(a) - M(b) sobre as MESMAS reamostras; p bilateral pela inversão do IC."""
    rng = np.random.default_rng(seed)
    point = metric(y, score_a) - metric(y, score_b)
    diffs = np.array([metric(y[i], score_a[i]) - metric(y[i], score_b[i])
                      for i in stratified_indices(strata, n_boot, rng)])
    diffs = diffs[~np.isnan(diffs)]
    if not diffs.size:
        return {"diff": float(point), "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan}
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(1.0, p))}


def bootstrap_psr(metric: MetricFn, y: np.ndarray, score_model: np.ndarray, score_prov: np.ndarray,
                  score_triv: np.ndarray, strata: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
                  seed: int = 0) -> dict[str, float]:
    """IC do PSR calculando as três métricas sobre as mesmas reamostras."""
    from provbias.eval.metrics import psr

    rng = np.random.default_rng(seed)

    def one(idx):
        return psr(metric(y[idx], score_model[idx]), metric(y[idx], score_prov[idx]), metric(y[idx], score_triv[idx]))

    full = np.arange(y.size)
    point = one(full)
    vals = np.array([one(i) for i in stratified_indices(strata, n_boot, rng)])
    vals = vals[~np.isnan(vals)]
    lo, hi = (np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if vals.size else (np.nan, np.nan))
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_boot_valid": int(vals.size)}
