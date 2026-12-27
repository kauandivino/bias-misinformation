"""Cálculo por fonte do adendo A4: estimativas pontuais e réplicas de bootstrap (pré-registro A4 §4).

Unidade: uma fonte ``s`` e seus itens, cada um com o escore ID (RG: modelo treinado COM a fonte) e o
OOD (LODO: modelo treinado SEM a fonte), para cada um dos três modelos. É o mesmo pareamento do H3a.

Aleatoriedade (sementes derivadas por nome; COMPARTILHADAS entre modelos, para pares exatos):
    halvings do O2 (pontual)       ("a4", "point", "O2", s, r)
    sorteios de k rótulos (pontual) ("a4", "point", "K", s, k, r)
    reamostras do bootstrap        ("a4", "boot", s)          estratificadas por rótulo
    halving/sorteios na réplica b  ("a4", "boot", s, b)
Na réplica b, o sorteio de k itens usa itens DISTINTOS da reamostra e avalia nas posições cujos itens
não foram sorteados (sem vazamento por duplicata).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from provbias.a4 import methods as M
from provbias.utils.seeds import derive_seed


@dataclass(frozen=True)
class Cfg:
    k_grid: tuple[int, ...]
    k_main: int
    pi_train: float
    em_tol: float
    clip: float
    platt_lambda: float
    ece_bins: int
    n_point_draws: int
    n_point_splits: int
    n_boot: int
    master: int

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> Cfg:
        a = params["a4"]
        return cls(tuple(int(k) for k in a["k_grid"]), int(a["k_main"]), float(a["pi_train"]), float(a["em"]["tol"]),
                   float(a["em"]["clip"]), float(a["platt"]["lambda"]), int(a["ece_bins"]),
                   int(a["n_point_draws"]), int(a["n_point_splits"]), int(a["n_boot"]), int(params["seed"]))


# ------------------------------------------------------------------------------- sorteios
def halving(y_items: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Divide ITENS em duas metades estratificadas por rótulo; devolve máscara booleana (metade A)."""
    a = np.zeros(y_items.size, dtype=bool)
    for c in (0, 1):
        idx = np.flatnonzero(y_items == c)
        idx = idx[rng.permutation(idx.size)]
        a[idx[: idx.size // 2]] = True
    return a


def o2_crossfit(y: np.ndarray, s: np.ndarray, ids: np.ndarray, half_a_items: np.ndarray) -> float:
    """Limiar ótimo escolhido numa metade (por item) e avaliado na outra, nos dois sentidos; média."""
    in_a = half_a_items[ids]
    out = []
    for fit, ev in ((in_a, ~in_a), (~in_a, in_a)):
        t, _ = M.best_threshold(y[fit], s[fit])
        out.append(M.macro_f1_at(y[ev], s[ev], t))
    return float(np.mean(out))


@dataclass
class Draw:
    cal_pos: np.ndarray      # posições (uma por item sorteado) usadas para ajustar
    eval_mask: np.ndarray    # posições avaliadas (itens não sorteados)


def kdraw(ids: np.ndarray, k: int, rng: np.random.Generator) -> Draw:
    uniq, first = np.unique(ids, return_index=True)
    pick = rng.choice(uniq.size, size=k, replace=False)
    cal_items = uniq[pick]
    return Draw(first[pick], ~np.isin(ids, cal_items))


# ------------------------------------------------------------------------------- métodos
def kshot(y: np.ndarray, s: np.ndarray, d: Draw, cfg: Cfg) -> dict[str, Any]:
    """K1, K2 e K3 para um sorteio; ganhos pareados contra FIX nas MESMAS posições avaliadas."""
    yc, sc = y[d.cal_pos], s[d.cal_pos]
    ye, se = y[d.eval_mask], s[d.eval_mask]
    fix = M.macro_f1_at(ye, se, 0.5)
    single = yc.min() == yc.max()
    t1 = 0.5 if single else M.best_threshold(yc, sc)[0]
    pi_k = (yc.sum() + 1) / (yc.size + 2)
    t2 = M.quantile_threshold(s, pi_k)                     # escores não rotulados da fonte (todas as posições)
    fb3 = single
    t3 = 0.5
    if not single:
        a, b = M.platt_fit(M.logit(sc, cfg.clip), yc, lam=cfg.platt_lambda, balanced=True)
        if a > 0:
            t3 = float(M.sigmoid(-b / a))
        else:
            fb3 = True
    f = {"K1": M.macro_f1_at(ye, se, t1), "K2": M.macro_f1_at(ye, se, t2), "K3": M.macro_f1_at(ye, se, t3)}
    return {"fix_sub": fix, **f, **{f"G{m}": v - fix for m, v in f.items()}, "fb1": float(single), "fb3": float(fb3)}


def calib(y: np.ndarray, s: np.ndarray, d: Draw, cfg: Cfg) -> dict[str, float]:
    """Calibração (descritiva) com k_main rótulos: bruto, temperatura e Platt sem pesos, nas posições avaliadas."""
    yc, zc = y[d.cal_pos], M.logit(s[d.cal_pos], cfg.clip)
    ye, se = y[d.eval_mask], s[d.eval_mask]
    ze = M.logit(se, cfg.clip)
    out = {"ece_raw": M.ece(ye, se, cfg.ece_bins), "brier_raw": M.brier(ye, se)}
    T = M.temperature_fit(zc, yc)
    pt = M.sigmoid(ze / T)
    out.update({"T": T, "ece_ts": M.ece(ye, pt, cfg.ece_bins), "brier_ts": M.brier(ye, pt)})
    if yc.min() != yc.max():
        a, b = M.platt_fit(zc, yc, lam=cfg.platt_lambda, balanced=False)
        pp = M.sigmoid(a * ze + b)
        out.update({"ece_platt": M.ece(ye, pp, cfg.ece_bins), "brier_platt": M.brier(ye, pp)})
    else:
        out.update({"ece_platt": np.nan, "brier_platt": np.nan})
    return out


def unlabeled(y: np.ndarray, s: np.ndarray, cfg: Cfg) -> dict[str, float]:
    """FIX, O1, U1 e U2 (todas as posições); diagnóstico do EM e calibração das posteriores ajustadas."""
    pi_em, interior = M.em_prior(s, cfg.pi_train, cfg.em_tol, cfg.clip)
    pi_true = float(y.mean())
    p_adj = M.adjust_posterior(s, pi_em, cfg.pi_train, cfg.clip)
    return {
        "FIX": M.macro_f1_at(y, s, 0.5),
        "O1": M.macro_f1_at(y, s, M.quantile_threshold(s, pi_true)),
        "U1": M.macro_f1_at(y, s, M.prior_ratio_threshold(pi_em, cfg.pi_train)),
        "U2": M.macro_f1_at(y, s, M.quantile_threshold(s, pi_em)),
        "pi_em": pi_em, "pi_true": pi_true, "em_interior": float(interior),
        "pred_rate_fix": float(np.mean(s >= 0.5)),
        "ece_raw_all": M.ece(y, s, cfg.ece_bins), "brier_raw_all": M.brier(y, s),
        "ece_em_all": M.ece(y, p_adj, cfg.ece_bins), "brier_em_all": M.brier(y, p_adj),
    }


# ------------------------------------------------------------------------------- uma réplica
def replicate(y: np.ndarray, scores: dict[str, tuple[np.ndarray, np.ndarray]], ids: np.ndarray,
              halves: list[np.ndarray], draws: dict[int, list[Draw]], cfg: Cfg) -> dict[str, dict[str, float]]:
    """Todas as quantidades de uma réplica (pontual: várias metades/sorteios, média; bootstrap: um de
    cada). ``scores[model] = (s_id, s_ood)`` alinhados a ``y``/``ids``. Devolve {modelo: {métrica: valor}}."""
    out: dict[str, dict[str, float]] = {}
    for m, (s_id, s_ood) in scores.items():
        r: dict[str, float] = {"ID_FIX": M.macro_f1_at(y, s_id, 0.5)}
        r["ID_O2"] = float(np.mean([o2_crossfit(y, s_id, ids, h) for h in halves]))
        r["OOD_O2"] = float(np.mean([o2_crossfit(y, s_ood, ids, h) for h in halves]))
        u = unlabeled(y, s_ood, cfg)
        r.update({("OOD_" + k if k in ("FIX", "O1", "U1", "U2") else k): v for k, v in u.items()})
        for k, ds in draws.items():
            acc: dict[str, list[float]] = {}
            for d in ds:
                for key, v in kshot(y, s_ood, d, cfg).items():
                    acc.setdefault(key, []).append(v)
                if k == cfg.k_main:
                    for key, v in calib(y, s_ood, d, cfg).items():
                        acc.setdefault(key, []).append(v)
            for key, vals in acc.items():
                v = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else np.nan
                name = key if key in ("T",) or key.startswith(("ece_", "brier_")) else f"{key}@{k}"
                r[("OOD_" + name) if key in ("K1", "K2", "K3", "GK1", "GK2", "GK3", "fix_sub") else name] = v
        out[m] = r
    return out


def run_source(y: np.ndarray, scores: dict[str, tuple[np.ndarray, np.ndarray]], source: str,
               cfg: Cfg) -> list[dict[str, Any]]:
    """Linhas longas (modelo, métrica, rep, valor) de uma fonte: rep = −1 (pontual) e 0..B−1 (bootstrap)."""
    n = y.size
    ids = np.arange(n)
    rows: list[dict[str, Any]] = []

    def emit(rep: int, res: dict[str, dict[str, float]]):
        for m, r in res.items():
            for metric, v in r.items():
                rows.append({"source": source, "model": m, "metric": metric, "rep": rep, "value": v})

    halves = [halving(y, np.random.default_rng(derive_seed(cfg.master, "a4", "point", "O2", source, r)))
              for r in range(cfg.n_point_splits)]
    draws = {k: [kdraw(ids, k, np.random.default_rng(derive_seed(cfg.master, "a4", "point", "K", source, k, r)))
                 for r in range(cfg.n_point_draws)] for k in cfg.k_grid}
    emit(-1, replicate(y, scores, ids, halves, draws, cfg))

    rng_b = np.random.default_rng(derive_seed(cfg.master, "a4", "boot", source))
    groups = [np.flatnonzero(y == c) for c in (0, 1)]
    for b in range(cfg.n_boot):
        pos = np.concatenate([g[rng_b.integers(0, g.size, g.size)] for g in groups])
        rb = np.random.default_rng(derive_seed(cfg.master, "a4", "boot", source, b))
        h = halving(y, rb)                                   # por item (indexado pelo id original)
        dr = {k: [kdraw(pos, k, rb)] for k in cfg.k_grid}
        sc = {m: (si[pos], so[pos]) for m, (si, so) in scores.items()}
        emit(b, replicate(y[pos], sc, pos, [h], dr, cfg))
    return rows
