"""Controle "só rótulos" do adendo A6: classificador treinado APENAS nos k itens rotulados da fonte nova.

Ridge ponderado (alvos ±1, classes balanceadas, intercepto livre) na forma dual, com a penalidade
escolhida por validação deixa-um-fora em forma fechada DENTRO dos k rótulos. É rápido, determinístico e
não tem hiperparâmetro escolhido por mim: o controle recebe a chance de se ajustar.

Representações (nenhuma usa rótulos):
    bert    média da última camada do BERTimbau congelado (a do A1), padronizada com os textos (sem
            rótulo) da própria fonte e dividida por raiz(d), para norma ≈ 1
    tfidf   TF-IDF word12 do projeto, vocabulário e idf dos textos (sem rótulo) da própria fonte
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def standardize(emb: np.ndarray) -> np.ndarray:
    x = np.asarray(emb, dtype=np.float64)
    sd = x.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return ((x - x.mean(axis=0)) / sd / np.sqrt(x.shape[1])).astype(np.float32)


def tfidf_features(texts: pd.Series) -> sparse.csr_matrix:
    from provbias.models.linear import vectorize

    return vectorize("word12", texts)[0].tocsr()


def ridge_loo(K: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Ridge dual com intercepto e pesos balanceados. ``K`` = Gram (k×k) dos itens rotulados, ``y`` em
    {0, 1} com as duas classes. Devolve (c, b, alpha, perdas): escore de x = Σ_i c_i <x_i, x> + b.

    Perda LOO = Σ w_i e_i², com e_i o erro do modelo ajustado sem o item i (pesos fixos). Empate:
    maior penalidade."""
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
    qy = Q.T @ (r * (t - tbar))
    losses, gammas = [], []
    for al in alphas:
        g = Q @ (qy / (lam + al))
        one_minus_h = al * ((Q ** 2) @ (1 / (lam + al))) - p          # p_i = u_i² (intercepto)
        e = al * g / np.maximum(one_minus_h, 1e-12) / r
        losses.append(float(np.sum(w * e ** 2)))
        gammas.append(g)
    losses = np.asarray(losses)
    j = int(np.flatnonzero(losses <= losses.min() * (1 + 1e-12))[-1])  # alphas em ordem crescente
    a = r * gammas[j]
    c = a - p * a.sum()
    return c, tbar - float(Kp @ c), float(alphas[j]), losses


class FewShot:
    """Escores de TODOS os itens da fonte a partir de k rótulos (quantis precisam dos não rotulados)."""

    def __init__(self, X, alphas):
        self.X = X
        self.alphas = np.sort(np.asarray(alphas, dtype=float))
        self.sparse = sparse.issparse(X)

    def scores(self, items: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        """(escores, penalidade). Uma classe só nos k: escore constante (+1 fake, −1 verdadeira)."""
        n = self.X.shape[0]
        if y.min() == y.max():
            return np.full(n, 1.0 if y[0] == 1 else -1.0), np.nan
        xc = self.X[items]
        K = np.asarray((xc @ xc.T).todense() if self.sparse else xc.astype(np.float64) @ xc.astype(np.float64).T, dtype=np.float64)
        c, b, al, _ = ridge_loo(K, y, self.alphas)
        v = np.asarray(xc.T @ c).ravel()
        return np.asarray(self.X @ v.astype(self.X.dtype), dtype=np.float64).ravel() + b, al
