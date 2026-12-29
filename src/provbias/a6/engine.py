"""Sorteios e réplicas do adendo A6 (pré-registro A6 §2 e §4).

O limiar com k rótulos é o do A4 (``a4.engine.kshot``, importado sem mudança) e as sementes são as do
A4: as reamostras, as metades do oráculo e os sorteios de k são EXATAMENTE os do A4 e da leitura R3 do
A5 (verificação V2, contra as réplicas gravadas pelo A5). O A6 acrescenta, nos mesmos sorteios:

- as sementes r1 e r2 do ERM;
- o controle treinado só nos k rótulos (``a6.control``), com o mesmo limiar por quantil (K2);
- a avaliação sem os itens quase duplicados dos k rotulados (sufixo ``x``; sensibilidade S5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from provbias.a4 import methods as M
from provbias.a4.engine import Cfg as Cfg4
from provbias.a4.engine import Draw, halving, kdraw, kshot, o2_crossfit
from provbias.a6.common import Source
from provbias.a6.control import FewShot, standardize, tfidf_features
from provbias.eval.metrics import auroc
from provbias.utils.seeds import derive_seed

KEEP = ("fix_sub", "K1", "K2", "K3", "fb1", "fb3")


@dataclass(frozen=True)
class Cfg:
    a4: Cfg4
    n_boot: int
    alphas: tuple[float, ...]
    controls_all_k: tuple[str, ...]     # controles em toda a grade de k
    controls_k_main: tuple[str, ...]    # controles só em k_main (sensibilidade)

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> Cfg:
        a = params["a6"]
        g = a["control"]["alphas"]
        return cls(Cfg4.from_params(params), int(a["n_boot"]),
                   tuple(np.logspace(float(g["log10_min"]), float(g["log10_max"]), int(g["n"]))),
                   (a["control"]["primary"],), tuple(a["control"]["sensitivity"]))


def controls(src: Source, cfg: Cfg) -> dict[str, FewShot]:
    build = {"bert": lambda: standardize(src.emb), "tfidf": lambda: tfidf_features(src.texts)}
    return {n: FewShot(build[n](), cfg.alphas) for n in (*cfg.controls_all_k, *cfg.controls_k_main)}


def _k2_on(y: np.ndarray, s: np.ndarray, d: Draw, mask: np.ndarray) -> float:
    """Macro-F1 do K2 (quantil com a prevalência suavizada dos k), avaliado em ``mask``."""
    yc = y[d.cal_pos]
    t = M.quantile_threshold(s, (yc.sum() + 1) / (yc.size + 2))
    return M.macro_f1_at(y[mask], s[mask], t)


def one_draw(src: Source, pos: np.ndarray, d: Draw, k: int, ctl: dict[str, FewShot], cfg: Cfg) -> list[dict[str, Any]]:
    """Todos os modelos e controles num sorteio de k rótulos, nas mesmas posições avaliadas."""
    y = src.y[pos]
    main = k == cfg.a4.k_main
    cal_items = pos[d.cal_pos]
    mask_x = d.eval_mask & ~np.isin(src.clusters[pos], src.clusters[cal_items]) if main else None
    rows = []
    for m, s_all in src.ood.items():
        s = s_all[pos]
        r = kshot(y, s, d, cfg.a4)
        row = {"model": m, **{q: r[q] for q in KEEP}}
        if main:
            row["K2x"] = _k2_on(y, s, d, mask_x)
        rows.append(row)
    for name in (*cfg.controls_all_k, *(cfg.controls_k_main if main else ())):
        w, al = ctl[name].scores(cal_items, src.y[cal_items])
        s = w[pos]
        single = float(np.isnan(al))
        if single:                                   # sem ordenação possível: prevê a classe observada
            t = -np.inf if src.y[cal_items[0]] == 1 else np.inf
            row = {"K2": M.macro_f1_at(y[d.eval_mask], s[d.eval_mask], t)}
            if main:
                row["K2x"] = M.macro_f1_at(y[mask_x], s[mask_x], t)
        else:
            row = {"K2": _k2_on(y, s, d, d.eval_mask)}
            if main:
                row["K2x"] = _k2_on(y, s, d, mask_x)
        if main:
            row["auc"] = auroc(y[d.eval_mask], s[d.eval_mask])
        rows.append({"model": f"only_{name}", **row, "fb1": single, "alpha": al})
    return rows


def _base(src: Source, pos: np.ndarray, halves: list[np.ndarray], first_erm: str) -> list[dict[str, Any]]:
    """Quantidades sem rótulos da fonte: limiar fixo, oráculo O2 e, no ERM r0, o desempenho DENTRO da fonte."""
    y = src.y[pos]
    out = []
    for m, s_all in src.ood.items():
        s = s_all[pos]
        r = {"model": m, "FIX": M.macro_f1_at(y, s, 0.5),
             "O2": float(np.mean([o2_crossfit(y, s, pos, h) for h in halves]))}
        if m == first_erm:
            r["ID_FIX"] = M.macro_f1_at(y, src.id_erm[pos], 0.5)
        out.append(r)
    return out


def run_chunk(src: Source, cfg: Cfg, kind: str, lo: int, hi: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bloco [lo, hi) de sorteios (``point``) ou de réplicas de bootstrap (``boot``) de uma fonte.
    O resultado não depende de como os blocos são divididos (testado). Devolve (draws, base):
    draws = uma linha por (k, rep, modelo); base = uma linha por (rep, modelo), rep −1 = pontual."""
    c4, name = cfg.a4, src.name
    ctl = controls(src, cfg)
    n = src.y.size
    ids = np.arange(n)
    first = next(iter(src.ood))
    draws, base = [], []
    if kind == "point":
        if lo == 0:
            halves = [halving(src.y, np.random.default_rng(derive_seed(c4.master, "a4", "point", "O2", name, r)))
                      for r in range(c4.n_point_splits)]
            base += [{"rep": -1, **r} for r in _base(src, ids, halves, first)]
        for k in c4.k_grid:
            for r in range(lo, hi):
                d = kdraw(ids, k, np.random.default_rng(derive_seed(c4.master, "a4", "point", "K", name, k, r)))
                draws += [{"k": k, "rep": r, **row} for row in one_draw(src, ids, d, k, ctl, cfg)]
    else:
        rng_b = np.random.default_rng(derive_seed(c4.master, "a4", "boot", name))
        groups = [np.flatnonzero(src.y == c) for c in (0, 1)]
        for b in range(hi):
            pos = np.concatenate([g[rng_b.integers(0, g.size, g.size)] for g in groups])
            if b < lo:
                continue
            rb = np.random.default_rng(derive_seed(c4.master, "a4", "boot", name, b))
            h = halving(src.y, rb)
            ds = {k: kdraw(pos, k, rb) for k in c4.k_grid}
            base += [{"rep": b, **r} for r in _base(src, pos, [h], first)]
            for k, d in ds.items():
                draws += [{"k": k, "rep": b, **row} for row in one_draw(src, pos, d, k, ctl, cfg)]
    D, B = pd.DataFrame(draws), pd.DataFrame(base)
    for t in (D, B):
        t.insert(0, "kind", kind)
        t.insert(0, "source", name)
    return D, B


def run_all(sources: dict[str, Source], cfg: Cfg, n_jobs: int, chunk: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from joblib import Parallel, delayed

    tasks = []
    for s in sorted(sources, key=lambda n: -sources[n].y.size):     # maiores primeiro (só tempo)
        for kind, total in (("point", cfg.a4.n_point_draws), ("boot", cfg.n_boot)):
            tasks += [(s, kind, lo, min(lo + chunk, total)) for lo in range(0, total, chunk)]
    res = Parallel(n_jobs=n_jobs)(delayed(run_chunk)(sources[s], cfg, kind, lo, hi) for s, kind, lo, hi in tasks)
    key = ["source", "kind", "k", "rep", "model"]
    D = pd.concat([d for d, _ in res], ignore_index=True).sort_values(key, kind="mergesort", ignore_index=True)
    B = pd.concat([b for _, b in res if len(b)], ignore_index=True)
    B = B.sort_values(["source", "rep", "model"], kind="mergesort", ignore_index=True)
    return D, B
