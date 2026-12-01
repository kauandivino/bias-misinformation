"""Sonda linear ridge em forma fechada, com todo o caminho de regularização (E4.1).

Por que ridge e não regressão logística/SVM nas sondas por camada:
- solução exata e determinística (sem avisos de convergência);
- o caminho inteiro de ``alpha`` sai de UMA decomposição espectral por (camada, fold, pesos), o que
  permite uma grade larga (17 valores em 8 ordens de grandeza) e elimina o problema de borda de
  grade visto no A1;
- custo baixo o bastante para 13 camadas × 5 folds × 8 tarefas em CPU.

Modelo: minimiza sum_i w_i ||y_i − b − x_i W||² + alpha ||W||² (intercepto sem penalidade), com
``y`` em codificação one-hot (classificação: prediz a classe de maior saída) ou escalar (escore).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def alpha_grid(start: float, stop: float, step: float) -> np.ndarray:
    """Expoentes k em [start, stop] com passo ``step``; alpha = soma dos pesos × 10^k."""
    n = int(round((stop - start) / step)) + 1
    return np.round(start + step * np.arange(n), 10)


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """Pesos ``class_weight='balanced'`` do scikit-learn: n / (K · n_c)."""
    _, inv, counts = np.unique(np.asarray(y), return_inverse=True, return_counts=True)
    return len(y) / (len(counts) * counts[inv].astype(float))


class RidgePath:
    """Ridge ponderado com intercepto para vários ``alpha`` de uma vez (decomposição de X'WX)."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, w: np.ndarray | None = None) -> None:
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[:, None]
        w = np.ones(len(X)) if w is None else np.asarray(w, dtype=np.float64)
        self.sw = float(w.sum())
        self.mu = (w @ X) / self.sw
        self.ybar = (w @ Y) / self.sw
        Xc = X - self.mu
        Xw = Xc * w[:, None]
        lam, V = np.linalg.eigh(Xw.T @ Xc)
        self.lam = np.clip(lam, 0.0, None)
        self.V = V
        self.B = V.T @ (Xw.T @ (Y - self.ybar))

    def coef(self, alpha: float) -> np.ndarray:
        return self.V @ (self.B / (self.lam + alpha)[:, None])

    def predict_path(self, X: np.ndarray, alphas: np.ndarray) -> list[np.ndarray]:
        Z = (np.asarray(X, dtype=np.float64) - self.mu) @ self.V
        return [Z @ (self.B / (self.lam + a)[:, None]) + self.ybar for a in alphas]


def _score(kind: str, y_true, out: np.ndarray, classes=None) -> float:
    if kind == "classify":
        pred = classes[np.argmax(out, axis=1)]
        return float(f1_score(y_true, pred, average="macro", labels=classes, zero_division=0))
    if kind == "auroc":
        y = np.asarray(y_true)
        return float(roc_auc_score(y, out[:, 0])) if 0 < y.sum() < y.size else float("nan")
    if kind == "neg_mse":
        return -float(np.mean((np.asarray(y_true, dtype=float) - out[:, 0]) ** 2))
    raise ValueError(kind)


def fit_select(x_tr, y_tr, x_va, y_va, x_te, kind: str, exponents: np.ndarray, weights: str | None = "balanced"
               ) -> dict:
    """Ajusta o caminho no treino, escolhe ``alpha`` na validação e prediz o teste.

    kind: ``classify`` (alvo categórico; seleção por macro-F1), ``auroc`` (alvo 0/1; escore contínuo;
    seleção por AUROC) ou ``neg_mse`` (alvo contínuo; seleção por erro quadrático médio).
    Empates: o primeiro da grade (menor alpha). Retorna escores de validação de toda a grade.
    """
    y_tr = np.asarray(y_tr)
    if kind == "classify":
        classes = np.unique(y_tr)
        Y = (y_tr[:, None] == classes[None, :]).astype(float)
    else:
        classes = None
        Y = y_tr.astype(float)
    w = balanced_weights(y_tr) if weights == "balanced" else None
    rp = RidgePath(x_tr, Y, w)
    alphas = rp.sw * 10.0 ** np.asarray(exponents, dtype=float)
    val = [_score(kind, y_va, o, classes) for o in rp.predict_path(x_va, alphas)]
    v = np.asarray(val, dtype=float)
    best = int(np.nanargmax(v)) if np.isfinite(v).any() else 0
    out = rp.predict_path(x_te, alphas[best:best + 1])[0]
    pred = classes[np.argmax(out, axis=1)] if kind == "classify" else out[:, 0]
    return {"pred": pred, "best": best, "exponent": float(exponents[best]), "val_scores": val,
            "edge": best in (0, len(exponents) - 1), "classes": classes}
