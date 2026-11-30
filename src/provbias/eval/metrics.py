"""Métricas (pré-projeto §7.4).

Desempenho: macro-F1 e AUROC (principais); acurácia balanceada, MCC, recall/precisão por classe,
AUPRC para cada classe, ECE.
Dependência de proveniência: AUROC intrafonte, PSR, gap absoluto/relativo.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

NAN = float("nan")


def to_binary(labels) -> np.ndarray:
    """'fake' -> 1, 'true' -> 0 (aceita também 0/1)."""
    arr = np.asarray(labels)
    if arr.dtype.kind in "iub":
        return arr.astype(int)
    out = np.where(arr == "fake", 1, np.where(arr == "true", 0, -1))
    if (out < 0).any():
        raise ValueError("rótulos devem ser 'fake'/'true'")
    return out


def _both_classes(y: np.ndarray) -> bool:
    return y.size > 0 and 0 < y.sum() < y.size


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if _both_classes(y) else NAN


def macro_f1(y: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> float:
    return float(f1_score(y, (score >= threshold).astype(int), average="macro", labels=[0, 1], zero_division=0))


def expected_calibration_error(y: np.ndarray, score: np.ndarray, n_bins: int = 15) -> float:
    """ECE com bins de largura igual sobre P(fake)."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    if y.size == 0:
        return NAN
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(score, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(score[m].mean() - y[m].mean())
    return float(ece)


def binary_metrics(y, score, threshold: float = 0.5) -> dict[str, float]:
    y = to_binary(y)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    both = _both_classes(y)
    return {
        "n": int(y.size),
        "pct_fake": float(y.mean()) if y.size else NAN,
        "macro_f1": macro_f1(y, score, threshold),
        "auroc": auroc(y, score),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if both else NAN,
        "mcc": float(matthews_corrcoef(y, pred)) if both else NAN,
        "accuracy": float((pred == y).mean()) if y.size else NAN,
        "recall_fake": float(recall_score(y, pred, pos_label=1, zero_division=0)) if y.sum() else NAN,
        "recall_true": float(recall_score(y, pred, pos_label=0, zero_division=0)) if (y == 0).any() else NAN,
        "precision_fake": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "precision_true": float(precision_score(y, pred, pos_label=0, zero_division=0)),
        "auprc_fake": float(average_precision_score(y, score)) if both else NAN,
        "auprc_true": float(average_precision_score(1 - y, 1 - score)) if both else NAN,
        "ece": expected_calibration_error(y, score),
    }


def intra_source_auroc(y, score, sources, min_per_class: int = 10) -> dict[str, float]:
    """AUROC calculado DENTRO de cada fonte; remove a contribuição de ordenar fontes inteiras.

    Fontes sem ``min_per_class`` itens de cada classe ficam de fora (NaN). Retorna o AUROC por
    fonte e as médias ponderada (por n) e simples sobre as fontes válidas.
    """
    y = to_binary(y)
    score = np.asarray(score, dtype=float)
    sources = np.asarray(sources)
    out: dict[str, float] = {}
    vals, weights = [], []
    for s in sorted(set(sources.tolist())):
        m = sources == s
        ys = y[m]
        if ys.sum() >= min_per_class and (ys.size - ys.sum()) >= min_per_class:
            a = auroc(ys, score[m])
            out[f"auroc@{s}"] = a
            vals.append(a)
            weights.append(m.sum())
        else:
            out[f"auroc@{s}"] = NAN
    out["intra_auroc_weighted"] = float(np.average(vals, weights=weights)) if vals else NAN
    out["intra_auroc_macro"] = float(np.mean(vals)) if vals else NAN
    return out


def psr(m_model: float, m_provenance: float, m_trivial: float, eps: float = 1e-6) -> float:
    """Índice de atalho de proveniência (pré-projeto §7.4):

        PSR = (M(b_prov) - M(b_triv)) / (M(f) - M(b_triv))

    Fração do ganho do detector sobre o trivial alcançável só com proveniência. Indefinido (NaN)
    quando o detector não supera o trivial.
    """
    if any(math.isnan(v) for v in (m_model, m_provenance, m_trivial)):
        return NAN
    denom = m_model - m_trivial
    return NAN if denom <= eps else (m_provenance - m_trivial) / denom


def gap(m_id: float, m_ood: float, m_trivial: float | None = None) -> dict[str, float]:
    out = {"gap_abs": m_id - m_ood}
    if m_trivial is not None:
        denom = m_id - m_trivial
        out["gap_rel"] = (m_id - m_ood) / denom if denom > 1e-6 else NAN
    return out
