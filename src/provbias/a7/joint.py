"""Classificador conjunto do adendo A7: embedding congelado + escore do detector, treinado em k rótulos.

É o ridge do controle do A6 (alvos ±1, classes balanceadas, intercepto livre) com um atributo a mais: o
logito do detector, padronizado com os escores sem rótulo da fonte. Na forma dual, o núcleo é

    K = <x_i, x_j> + ρ z_i z_j

com x o embedding (norma ≈ 1) e z o logito (variância 1). ρ controla quanto o detector pesa:
ρ = 0 é EXATAMENTE o controle "só rótulos" do A6; com ρ e a penalidade α grandes, sobra só o detector.
(α, ρ) são escolhidos juntos por validação deixa-um-fora em forma fechada DENTRO dos k rótulos.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from provbias.a4 import methods as M


def standardized_logit(p: np.ndarray, clip: float = M.CLIP) -> np.ndarray:
    z = M.logit(p, clip)
    sd = z.std()
    return (z - z.mean()) / (sd if sd > 1e-12 else 1.0)


@dataclass
class Fit:
    c: np.ndarray            # (k, J) coeficientes duais
    b: np.ndarray            # (J,) interceptos
    alpha: np.ndarray        # (J,)
    rho: np.ndarray          # (J,)
    losses: np.ndarray       # (A, R, J) perda LOO


def joint_loo(K: np.ndarray, y: np.ndarray, Z: np.ndarray, alphas: np.ndarray, rhos: np.ndarray) -> Fit:
    """``K`` = Gram (k×k) dos embeddings rotulados; ``y`` em {0, 1} com as duas classes; ``Z`` (k×J) = um
    detector por coluna, cada coluna um problema independente. ``alphas`` e ``rhos`` crescentes.

    Uma decomposição de K serve a todos: o termo ρ z zᵀ entra por Sherman–Morrison. Perda LOO e pesos
    como em ``a6.control.ridge_loo`` (equivalência testada). Empate: maior α; depois, menor ρ."""
    y = np.asarray(y, dtype=float)
    n, n1 = y.size, y.sum()
    w = np.where(y == 1, n / (2 * n1), n / (2 * (n - n1)))
    t = 2 * y - 1
    p, r = w / w.sum(), np.sqrt(w)
    tbar = float(p @ t)
    Kp = K @ p
    Kc = K - Kp[:, None] - Kp[None, :] + float(p @ Kp)
    lam, Q = np.linalg.eigh(r[:, None] * Kc * r[None, :])
    lam = np.clip(lam, 0.0, None)
    V = r[:, None] * (Z - p @ Z)
    qy, qV = Q.T @ (r * (t - tbar)), Q.T @ V
    Q2 = Q ** 2
    J = Z.shape[1]

    def solve(al: float, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(γ, diag da inversa) de (K̃ + α I + ρ v vᵀ), por coluna; ``rho`` tem forma (J,)."""
        d = 1 / (lam + al)
        PV = Q @ (d[:, None] * qV)
        f = rho / (1 + rho * np.sum(qV ** 2 * d[:, None], axis=0))
        g = (Q @ (d * qy))[:, None] - PV * (f * (qV.T @ (d * qy)))
        return g, (Q2 @ d)[:, None] - PV ** 2 * f

    losses = np.empty((len(alphas), len(rhos), J))
    for i, al in enumerate(alphas):
        for j, rho in enumerate(rhos):
            g, dg = solve(al, np.full(J, rho))
            e = al * g / np.maximum(al * dg - p[:, None], 1e-12) / r[:, None]
            losses[i, j] = np.sum(w[:, None] * e ** 2, axis=0)
    c, al_s, rho_s = np.empty((n, J)), np.empty(J), np.empty(J)
    for m in range(J):
        L = losses[:, :, m]
        ii, jj = np.nonzero(L <= L.min() * (1 + 1e-12))
        i = int(ii.max())
        j = int(jj[ii == i].min())
        al_s[m], rho_s[m] = alphas[i], rhos[j]
        g = solve(alphas[i], np.full(J, rhos[j]))[0][:, m]
        c[:, m] = r * g - p * float(np.sum(r * g))
    b = tbar - Kp @ c - rho_s * (p @ Z) * np.sum(Z * c, axis=0)
    return Fit(c, b, al_s, rho_s, losses)


class Joint:
    """Escores conjuntos de TODOS os itens da fonte, para vários detectores, a partir de k rótulos."""

    def __init__(self, X, alphas, rhos):
        self.X = X
        self.alphas = np.sort(np.asarray(alphas, dtype=float))
        self.rhos = np.sort(np.asarray(rhos, dtype=float))
        self.sparse = sparse.issparse(X)

    def scores(self, items: np.ndarray, y: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, Fit, np.ndarray]:
        """``Z`` (n×J): logitos padronizados de todos os itens. Devolve (escores n×J, ajuste, fração da
        variância do escore que vem do detector). Exige as duas classes em ``y``."""
        xc = self.X[items]
        K = np.asarray((xc @ xc.T).todense() if self.sparse else xc.astype(np.float64) @ xc.astype(np.float64).T, dtype=np.float64)
        f = joint_loo(K, y, Z[items], self.alphas, self.rhos)
        W = np.asarray(xc.T @ f.c)
        emb = np.asarray(self.X @ W.astype(self.X.dtype), dtype=np.float64)
        det = f.rho * np.sum(Z[items] * f.c, axis=0) * Z
        ve, vd = emb.var(axis=0), det.var(axis=0)
        return emb + det + f.b, f, vd / np.maximum(ve + vd, 1e-300)
