"""Sorteios e réplicas do adendo A8 (pré-registro A8 §2.4 e §2.5); o mesmo motor serve às partes L e G.

Em cada sorteio de k rótulos da fonte nova, todas as receitas veem os mesmos k itens e são avaliadas nos
mesmos itens restantes, com a regra K2 do A4 (limiar = quantil com a prevalência suavizada dos k):

    only|<local>   classificador treinado só nos k rótulos, sobre o encoder congelado (controle do A6)
    det|<det>      escore do detector
    sum|<det>      logito padronizado do detector + escore padronizado do classificador local (= S2 do A7)
    rep|<det>      o mesmo classificador do ``only``, sobre a representação INTERNA do detector (só G)
    plc|<det>      soma com o escore do detector EMBARALHADO entre os itens (N1)

Pontual: média de ``n_point_draws`` sorteios (os do A4–A7). Bootstrap: itens reamostrados por rótulo e
média de ``draws_per_boot`` sorteios em cada réplica; ``f1_first`` guarda o primeiro (S3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from provbias.a4 import methods as M
from provbias.a4.engine import Draw, kdraw
from provbias.a6.control import FewShot
from provbias.a7.joint import standardized_logit
from provbias.eval.metrics import auroc
from provbias.utils.seeds import derive_seed


@dataclass(frozen=True)
class Cfg:
    k_grid: tuple[int, ...]
    k_main: int
    n_point: int
    n_boot: int
    m: int
    alphas: tuple[float, ...]
    master: int

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> Cfg:
        a, g = params["a8"], params["a6"]["control"]["alphas"]
        return cls(tuple(int(k) for k in a["k_grid"]), int(a["k_main"]), int(a["n_point_draws"]), int(a["n_boot"]),
                   int(a["draws_per_boot"]), tuple(np.logspace(float(g["log10_min"]), float(g["log10_max"]), int(g["n"]))),
                   int(params["seed"]))


@dataclass
class Det:
    """Um detector: ``member`` = representação/encoder da família; ``local`` = classificador local somado."""

    member: str
    method: str                       # erm | poe
    replicate: int
    local: str
    p: np.ndarray                     # P(falsa) nos itens da fonte (ordem de rid)
    rep: np.ndarray | None = None     # representação interna, já padronizada
    role: str = "decision"            # decision | optional | check

    @property
    def name(self) -> str:
        return f"{self.member}_{self.method}_r{self.replicate}"


@dataclass
class PartSource:
    name: str
    y: np.ndarray
    clusters: np.ndarray
    locals: dict[str, np.ndarray]     # encoder congelado -> matriz padronizada
    dets: list[Det] = field(default_factory=list)


class Models:
    def __init__(self, s: PartSource, cfg: Cfg):
        self.only = {n: FewShot(X, cfg.alphas) for n, X in s.locals.items()}
        self.rep = {d.name: FewShot(d.rep, cfg.alphas) for d in s.dets if d.rep is not None}
        self.z = {d.name: standardized_logit(d.p) for d in s.dets}
        self.plc = {}
        for d in s.dets:
            if d.method == "poe" and d.role == "decision":
                rng = np.random.default_rng(derive_seed(cfg.master, "a8", "placebo", s.name, d.name))
                self.plc[d.name] = self.z[d.name][rng.permutation(s.y.size)]


def zscore(v: np.ndarray) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


def one_draw(s: PartSource, pos: np.ndarray, d: Draw, k: int, mod: Models, cfg: Cfg, with_auc: bool) -> dict[str, tuple[float, float, float]]:
    """modelo -> (macro-F1, macro-F1 sem quase-duplicatas dos rotulados, AUROC); os dois últimos só em k_main."""
    cal = pos[d.cal_pos]
    yc, mask = s.y[cal], d.eval_mask
    ye, main = s.y[pos][mask], k == cfg.k_main
    single = bool(yc.min() == yc.max())
    prev = (yc.sum() + 1) / (yc.size + 2)
    keep = ~np.isin(s.clusters[pos][mask], s.clusters[cal]) if main else None
    out: dict[str, tuple[float, float, float]] = {}

    def emit(name: str, v: np.ndarray, constant: bool = False) -> None:
        v = v[pos]
        t = (-np.inf if yc[0] == 1 else np.inf) if constant else M.quantile_threshold(v, prev)
        ve = v[mask]
        out[name] = (M.macro_f1_at(ye, ve, t), M.macro_f1_at(ye[keep], ve[keep], t) if main else np.nan,
                     auroc(ye, ve) if main and with_auc else np.nan)

    z_only = {}
    for n, fs in mod.only.items():
        v = fs.scores(cal, yc)[0]
        z_only[n] = np.zeros_like(v) if single else zscore(v)
        emit(f"only|{n}", v, constant=single)
    for t in s.dets:
        emit(f"det|{t.name}", t.p)
        emit(f"sum|{t.name}", mod.z[t.name] + z_only[t.local])
        if t.name in mod.plc:
            emit(f"plc|{t.name}", mod.plc[t.name] + z_only[t.local])
        if t.name in mod.rep:
            emit(f"rep|{t.name}", mod.rep[t.name].scores(cal, yc)[0], constant=single)
    return out


def run_chunk(s: PartSource, cfg: Cfg, kind: str, lo: int, hi: int) -> pd.DataFrame:
    """Bloco [lo, hi) de sorteios (``point``) ou réplicas (``boot``). Cada réplica tem a própria semente: o
    resultado não depende da divisão em blocos."""
    mod, ids, rows = Models(s, cfg), np.arange(s.y.size), []
    groups = [np.flatnonzero(s.y == c) for c in (0, 1)]
    for r in range(lo, hi):
        if kind == "boot":
            rng = np.random.default_rng(derive_seed(cfg.master, "a8", "boot", s.name, r))
            pos = np.concatenate([g[rng.integers(0, g.size, g.size)] for g in groups])
        for k in cfg.k_grid:
            if kind == "point":
                rng = np.random.default_rng(derive_seed(cfg.master, "a4", "point", "K", s.name, k, r))
                res = [one_draw(s, ids, kdraw(ids, k, rng), k, mod, cfg, True)]
            else:
                res = [one_draw(s, pos, kdraw(pos, k, rng), k, mod, cfg, j == 0) for j in range(cfg.m)]
            for name in res[0]:
                v = np.array([q[name] for q in res])
                rows.append((k, r, name, v[:, 0].mean(), v[0, 0], v[:, 1].mean(), v[0, 2]))
    D = pd.DataFrame(rows, columns=["k", "rep", "model", "f1", "f1_first", "f1x", "auc"])
    D.insert(0, "kind", kind)
    D.insert(0, "source", s.name)
    return D


def run_all(sources: list[PartSource], cfg: Cfg, n_jobs: int, chunk: int) -> pd.DataFrame:
    from joblib import Parallel, delayed

    tasks = [(s, kind, lo, min(lo + chunk, total)) for s in sorted(sources, key=lambda s: -s.y.size)
             for kind, total in (("point", cfg.n_point), ("boot", cfg.n_boot)) for lo in range(0, total, chunk)]
    res = Parallel(n_jobs=n_jobs)(delayed(run_chunk)(s, cfg, kind, lo, hi) for s, kind, lo, hi in tasks)
    return pd.concat(res, ignore_index=True).sort_values(["source", "kind", "k", "rep", "model"], kind="mergesort", ignore_index=True)
