"""Objetivos de treino do adendo A5 (pré-registro A5 §2.2). As partes numéricas (pesos, prior,
cronograma) são NumPy puro e testadas sem PyTorch; as partes de PyTorch são importadas sob demanda.

Notação: ``s`` = código da fonte no treino (0..K−1), ``y`` = rótulo (1 = falsa), ``n_{s,y}`` = contagem
no TREINO do fold (validação e teste nunca entram nos pesos nem no prior).
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------------- rw
def source_label_weights(s: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Peso por item ``n_s / (2 n_{s,y})``: dentro de cada fonte, as duas classes somam ``n_s/2`` cada, e a
    massa total da fonte (``n_s``) fica igual. No conjunto ponderado P(y | s) = 1/2 em toda fonte, logo a
    fonte não informa o rótulo; no agregado, as classes ficam balanceadas. Fonte com uma só classe no
    treino recebe peso 1 (não há o que balancear; o caso é registrado pelo chamador)."""
    s, y = np.asarray(s), np.asarray(y)
    w = np.ones(len(s), dtype=np.float64)
    for k in np.unique(s):
        m = s == k
        n1 = int(y[m].sum())
        n0 = int(m.sum()) - n1
        if n0 == 0 or n1 == 0:
            continue
        w[m & (y == 1)] = m.sum() / (2.0 * n1)
        w[m & (y == 0)] = m.sum() / (2.0 * n0)
    return w


# ----------------------------------------------------------------------------------- poe
def source_prior_logp(s: np.ndarray, y: np.ndarray, n_sources: int, smoothing: float = 1.0) -> np.ndarray:
    """log P(y | s) com suavização de Laplace: ``(n_{s,y} + a) / (n_s + 2a)``. Matriz (K, 2)."""
    s, y = np.asarray(s), np.asarray(y)
    c = np.zeros((n_sources, 2), dtype=np.float64)
    np.add.at(c, (s, y), 1.0)
    p = (c + smoothing) / (c.sum(1, keepdims=True) + 2.0 * smoothing)
    return np.log(p)


def poe_loss(logits, logprior_rows, y):
    """Produto de especialistas (Clark et al., 2019; He et al., 2019): entropia cruzada de
    ``log_softmax(principal) + log P(y | s)``; o gradiente só atualiza o modelo principal (prior fixo).
    No teste usa-se só o principal."""
    import torch.nn.functional as F

    return F.cross_entropy(F.log_softmax(logits, dim=-1) + logprior_rows, y)


# ----------------------------------------------------------------------------------- adv
def ganin_lambda(p: float, lambda_max: float = 1.0, gamma: float = 10.0) -> float:
    """Cronograma de Ganin & Lempitsky (2015): 0 no início, → ``lambda_max`` no fim (p = progresso 0..1)."""
    return float(lambda_max * (2.0 / (1.0 + np.exp(-gamma * p)) - 1.0))


def balanced_class_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """``n / (K_presentes · n_k)``; classe ausente recebe 0."""
    c = np.bincount(np.asarray(labels), minlength=n_classes).astype(np.float64)
    k = int((c > 0).sum())
    return np.where(c > 0, c.sum() / (k * np.maximum(c, 1.0)), 0.0)


def grad_reverse(x, lam: float):
    """Identidade na ida; gradiente multiplicado por ``−lam`` na volta."""
    import torch

    class _GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp, lam_):
            ctx.lam = lam_
            return inp.view_as(inp)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lam * g, None

    return _GRL.apply(x, float(lam))


def build_adversary(in_dim: int, n_sources: int, hidden: int, dropout: float):
    from torch import nn

    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_sources))


# ----------------------------------------------------------------------------------- dro
def dro_update(q: np.ndarray, group_loss: np.ndarray, eta: float) -> np.ndarray:
    """Passo da Group DRO online (Sagawa et al., 2020, alg. 1 e código de referência):
    ``q_g ← q_g · exp(η · ℓ_g)`` e normalização; grupos ausentes do lote têm ℓ_g = 0."""
    q = np.asarray(q, dtype=np.float64) * np.exp(eta * np.asarray(group_loss, dtype=np.float64))
    return q / q.sum()


class GroupDRO:
    """Estado da Group DRO em PyTorch (mesmas contas de ``dro_update``)."""

    def __init__(self, n_groups: int, eta: float, device) -> None:
        import torch

        self.n = n_groups
        self.eta = float(eta)
        self.q = torch.full((n_groups,), 1.0 / n_groups, dtype=torch.float32, device=device)

    def loss(self, per_item, g):
        import torch

        onehot = torch.nn.functional.one_hot(g, self.n).to(per_item.dtype)      # (b, G)
        cnt = onehot.sum(0)
        gl = (onehot * per_item.unsqueeze(1)).sum(0) / torch.clamp(cnt, min=1.0)  # média por grupo; 0 se ausente
        with torch.no_grad():
            q = self.q * torch.exp(self.eta * gl.detach())
            self.q = q / q.sum()
        return (gl * self.q).sum()
