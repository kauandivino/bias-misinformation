"""Métodos de limiar e calibração do adendo A4 (funções puras, sem E/S; testadas em tests/test_a4.py).

Convenção: ``y`` = 1 para 'fake', escore ``s`` = P(fake) do detector; decisão "fake" se ``s >= t``.
Os detectores foram treinados com pesos de classe balanceados, então a priori implícita no
treino é 0,5 (``pi_train``).

Métodos (pré-registro A4 §2.3); todos dão um limiar ``t`` sobre o escore original (monótonos):
    FIX      t = 0,5 (como no E2/A1/A3)
    O1       quantil com a prevalência VERDADEIRA da fonte (oráculo; só decomposição)
    O2       limiar que maximiza o macro-F1 na fonte, com ajuste cruzado em metades (oráculo/teto)
    U1       EM de Saerens et al. (2002) -> posterior ajustada à priori estimada, limiar 0,5
    U2       quantil com a priori estimada pelo EM (prevalência prevista = estimada)
    K1(k)    limiar que maximiza o macro-F1 em k itens rotulados da fonte
    K2(k)    quantil com a prevalência dos k itens (suavizada: (n_fake+1)/(k+2))
    K3(k)    Platt balanceado e penalizado rumo à identidade (a=1, b=0), limiar 0,5
Calibração (descritiva): temperatura (TS) e Platt sem pesos em k itens; ECE e Brier.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

CLIP = 1e-12


def logit(p: np.ndarray, clip: float = CLIP) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), clip, 1 - clip)
    return np.log(p) - np.log1p(-p)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


# --------------------------------------------------------------------------- métricas de decisão
def _f1_from_counts(tp, fp, fn, tn):
    tp, fp, fn, tn = (np.asarray(v, dtype=float) for v in (tp, fp, fn, tn))
    dp, dn = 2 * tp + fp + fn, 2 * tn + fn + fp
    f1p = np.divide(2 * tp, dp, out=np.zeros_like(dp), where=dp > 0)
    f1n = np.divide(2 * tn, dn, out=np.zeros_like(dn), where=dn > 0)
    return (f1p + f1n) / 2


def macro_f1_at(y: np.ndarray, s: np.ndarray, t: float) -> float:
    """Macro-F1 (rótulos 0 e 1; zero_division=0), idêntico ao sklearn."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(s, dtype=float) >= t
    tp = np.count_nonzero(pred & y)
    fp = np.count_nonzero(pred & ~y)
    fn = np.count_nonzero(~pred & y)
    tn = y.size - tp - fp - fn
    return float(_f1_from_counts(tp, fp, fn, tn))


def best_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """Limiar que maximiza o macro-F1 em (y, s). Considera cortes só entre valores DISTINTOS de escore
    (empates ficam do mesmo lado), mais "nenhum fake" e "todos fake". Empate no máximo: corte mediano
    entre os ótimos (determinístico). O limiar devolvido fica no ponto médio entre o menor escore
    incluído e o maior excluído. Devolve (t, macro-F1 no próprio conjunto)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    u, inv = np.unique(s, return_inverse=True)           # crescente
    pos = np.bincount(inv, weights=y, minlength=u.size)[::-1]
    neg = np.bincount(inv, weights=1 - y, minlength=u.size)[::-1]
    P, N = y.sum(), y.size - y.sum()
    tp = np.concatenate([[0.0], np.cumsum(pos)])          # j = nº de valores distintos incluídos (desc.)
    fp = np.concatenate([[0.0], np.cumsum(neg)])
    f = _f1_from_counts(tp, fp, P - tp, N - fp)
    best = np.flatnonzero(f >= f.max() - 1e-15)
    j = int(best[(best.size - 1) // 2])
    ud = u[::-1]
    if j == 0:
        t = float(np.inf)
    elif j == u.size:
        t = float(-np.inf)
    else:
        t = float((ud[j - 1] + ud[j]) / 2)
    return t, float(f[j])


def quantile_threshold(s: np.ndarray, prevalence: float) -> float:
    """Limiar tal que a fração prevista como fake ≈ ``prevalence`` (quantil 1 − prevalência)."""
    s = np.asarray(s, dtype=float)
    q = float(np.clip(prevalence, 1.0 / s.size, 1 - 1.0 / s.size))
    return float(np.quantile(s, 1 - q))


# --------------------------------------------------------------------------- mudança de priori
def prior_ratio_threshold(pi_new: float, pi_train: float = 0.5) -> float:
    """Limiar no escore ORIGINAL equivalente a "posterior ajustada à priori ``pi_new`` >= 0,5"."""
    r = (pi_train / (1 - pi_train)) / (pi_new / (1 - pi_new))
    return float(r / (1 + r))


def adjust_posterior(p: np.ndarray, pi_new: float, pi_train: float = 0.5, clip: float = CLIP) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), clip, 1 - clip)
    a = p * (pi_new / pi_train)
    b = (1 - p) * ((1 - pi_new) / (1 - pi_train))
    return a / (a + b)


def em_prior(p: np.ndarray, pi_train: float = 0.5, tol: float = 1e-10, clip: float = CLIP) -> tuple[float, bool]:
    """Priori da fonte nova pelo método de Saerens, Latinne e Decaestecker (2002), que supõe mudança SÓ
    de priori e posteriores calibradas. O EM converge para o máximo da verossimilhança (côncava em pi)
    L(pi) = sum log(pi·p/pi_train + (1−pi)(1−p)/(1−pi_train)); aqui o máximo é achado DIRETAMENTE
    (raiz de L' por Brent), o que dá o mesmo ponto fixo sem milhares de iterações (equivalência testada
    contra ``em_prior_iterative``). Devolve (pi, interior); interior=False se o máximo está na borda."""
    from scipy.optimize import brentq

    p = np.clip(np.asarray(p, dtype=float), clip, 1 - clip)
    a, b = p / pi_train, (1 - p) / (1 - pi_train)

    def dl(pi):
        return float(np.sum((a - b) / (pi * a + (1 - pi) * b)))

    lo, hi = clip, 1 - clip
    if dl(lo) <= 0:
        return lo, False
    if dl(hi) >= 0:
        return hi, False
    return float(brentq(dl, lo, hi, xtol=tol)), True


def em_prior_iterative(p: np.ndarray, pi_train: float = 0.5, tol: float = 1e-12, max_iter: int = 200000,
                       clip: float = CLIP) -> float:
    """EM original (iterativo), só para conferir ``em_prior`` nos testes."""
    pi = pi_train
    for _ in range(max_iter):
        new = float(np.mean(adjust_posterior(p, pi, pi_train, clip)))
        if abs(new - pi) < tol:
            return new
        pi = new
    return pi


# --------------------------------------------------------------------------- Platt / temperatura
def platt_fit(z: np.ndarray, y: np.ndarray, lam: float = 1.0, balanced: bool = True,
              max_iter: int = 200, tol: float = 1e-10) -> tuple[float, float]:
    """Regressão logística em 1 variável (a·z + b), com penalidade (lam/2)[(a−1)² + b²] (encolhe rumo
    ao modelo original). Newton AMORTECIDO (busca em linha com retrocesso: a perda penalizada nunca
    sobe), convexo, então converge para o mínimo único. Pesos balanceados somam n. Devolve (a, b)."""
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    n = y.size
    if balanced:
        n1 = y.sum()
        n0 = n - n1
        w = np.where(y == 1, n / (2 * n1), n / (2 * n0))
    else:
        w = np.ones(n)
    sgn = 2 * y - 1

    def loss(a, b):
        return float(np.sum(w * np.logaddexp(0.0, -sgn * (a * z + b))) + lam / 2 * ((a - 1) ** 2 + b ** 2))

    a, b = 1.0, 0.0
    cur = loss(a, b)
    for _ in range(max_iter):
        p = sigmoid(a * z + b)
        g = np.array([np.sum(w * (p - y) * z) + lam * (a - 1), np.sum(w * (p - y)) + lam * b])
        h = w * p * (1 - p)
        H = np.array([[np.sum(h * z * z) + lam, np.sum(h * z)], [np.sum(h * z), np.sum(h) + lam]])
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            na, nb = a - t * step[0], b - t * step[1]
            new = loss(na, nb)
            if new <= cur + 1e-12 or t < 1e-10:
                break
            t /= 2
        a, b, prev, cur = na, nb, cur, new
        if np.max(np.abs(t * step)) < tol or abs(prev - cur) < tol * max(1.0, abs(cur)):
            break
    return float(a), float(b)


def temperature_fit(z: np.ndarray, y: np.ndarray) -> float:
    """Temperatura T > 0 que minimiza a log-verossimilhança negativa de sigmoid(z/T) (sem viés)."""
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)

    def nll(log_t):
        q = np.clip(sigmoid(z / np.exp(log_t)), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    r = minimize_scalar(nll, bounds=(-5.0, 5.0), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(r.x))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """ECE com bins de largura igual (= provbias.eval.metrics.expected_calibration_error)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))
