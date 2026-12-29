"""Sorteios e réplicas do adendo A7 (pré-registro A7 §2 e §4).

Mesmas reamostras, mesmos sorteios de k e mesmos itens avaliados do A4/A5/A6 (mesmas sementes); as
receitas do A6 são recalculadas aqui e conferidas contra as gravadas (V2). Todas usam a regra K2:
limiar = quantil com a prevalência suavizada dos k rótulos.

Modelos na coluna ``model``:
    <detector>            escore do detector (A6)
    only_bert             treinado só nos k rótulos (controle do A6)
    joint_<detector>      embedding + escore do detector, treinado nos k rótulos
    avg_<detector>        soma dos escores padronizados do detector e do controle (S2; nada aprendido)
    only_tfidf, tjoint_*  o mesmo com TF-IDF no lugar do embedding (S4; só em k_main)
    joint_placebo         joint com o escore do detector EMBARALHADO entre os itens (N1; só em k_main)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from provbias.a4 import methods as M
from provbias.a4.engine import Cfg as Cfg4
from provbias.a4.engine import Draw, halving, kdraw
from provbias.a6.common import Source
from provbias.a6.control import FewShot, standardize, tfidf_features
from provbias.a7.joint import Joint, standardized_logit
from provbias.eval.metrics import auroc
from provbias.utils.seeds import derive_seed


@dataclass(frozen=True)
class Cfg:
    a4: Cfg4
    n_boot: int
    alphas: tuple[float, ...]
    rhos: tuple[float, ...]
    core: tuple[str, ...]          # detectores em toda a grade de k (sementes do ERM + métodos com decisão)
    extra: tuple[str, ...]         # detectores só em k_main (leitura)
    placebo_of: str

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> Cfg:
        a6, a7 = params["a6"], params["a7"]
        g = a6["control"]["alphas"]
        return cls(Cfg4.from_params(params), int(a6["n_boot"]),
                   tuple(np.logspace(float(g["log10_min"]), float(g["log10_max"]), int(g["n"]))),
                   tuple(float(r) for r in a7["rhos"]), (*a6["erm_seeds"], *a7["methods"]), tuple(a7["descriptive_methods"]),
                   a7["placebo_of"])


class Models:
    """Estruturas fixas de uma fonte (não dependem de rótulos nem do sorteio)."""

    def __init__(self, src: Source, cfg: Cfg):
        X, T = standardize(src.emb), tfidf_features(src.texts)
        self.only = {"bert": FewShot(X, cfg.alphas), "tfidf": FewShot(T, cfg.alphas)}
        self.joint = {"bert": Joint(X, cfg.alphas, cfg.rhos), "tfidf": Joint(T, cfg.alphas, cfg.rhos)}
        self.z = {m: standardized_logit(src.ood[m]) for m in (*cfg.core, *cfg.extra)}
        rng = np.random.default_rng(derive_seed(cfg.a4.master, "a7", "placebo", src.name))
        self.placebo = self.z[cfg.placebo_of][rng.permutation(src.y.size)]


def one_draw(src: Source, pos: np.ndarray, d: Draw, k: int, mod: Models, cfg: Cfg) -> list[dict[str, Any]]:
    y = src.y[pos]
    main = k == cfg.a4.k_main
    cal = pos[d.cal_pos]
    yc = src.y[cal]
    single = bool(yc.min() == yc.max())
    prev = (yc.sum() + 1) / (yc.size + 2)
    mask = d.eval_mask
    mask_x = mask & ~np.isin(src.clusters[pos], src.clusters[cal]) if main else None
    rows = []

    def emit(model: str, items_score: np.ndarray, **kw):
        s = items_score[pos]
        if single and model.startswith("only_"):     # sem ordenação possível: prevê a classe observada (A6)
            t = -np.inf if yc[0] == 1 else np.inf
        else:
            t = M.quantile_threshold(s, prev)
        r = {"model": model, "K2": M.macro_f1_at(y[mask], s[mask], t), **kw}
        if main:
            r["K2x"] = M.macro_f1_at(y[mask_x], s[mask_x], t)
            r["auc"] = auroc(y[mask], s[mask])
        rows.append(r)

    def emit_joint(rep: str, prefix: str, names: tuple[str, ...], Z: np.ndarray):
        if single:                                   # nada a aprender: fica o detector (o placebo, ao acaso)
            for j, n in enumerate(names):
                emit(prefix + n, Z[:, j], fallback=1.0)
            return
        S, f, share = mod.joint[rep].scores(cal, yc, Z)
        for j, n in enumerate(names):
            emit(prefix + n, S[:, j], fallback=0.0, alpha=f.alpha[j], rho=f.rho[j], rho_zero=float(f.rho[j] == 0),
                 det_share=share[j])

    dets = (*cfg.core, *cfg.extra) if main else cfg.core
    for m in dets:
        emit(m, src.ood[m])
    only, _ = mod.only["bert"].scores(cal, yc)
    emit("only_bert", only)
    Z = np.column_stack([mod.z[m] for m in dets] + ([mod.placebo] if main else []))
    emit_joint("bert", "joint_", (*dets, *(("placebo",) if main else ())), Z)
    sd = only.std()
    oz = np.zeros_like(only) if single or sd <= 1e-12 else (only - only.mean()) / sd
    for m in cfg.core:
        emit(f"avg_{m}", mod.z[m] + oz)
    if main:
        emit("only_tfidf", mod.only["tfidf"].scores(cal, yc)[0])
        emit_joint("tfidf", "tjoint_", cfg.core, np.column_stack([mod.z[m] for m in cfg.core]))
    return rows


def run_chunk(src: Source, cfg: Cfg, kind: str, lo: int, hi: int) -> pd.DataFrame:
    """Bloco [lo, hi) de sorteios (``point``) ou réplicas (``boot``) de uma fonte; a sequência de números
    aleatórios é a do A6 e não depende da divisão em blocos (testado)."""
    c4, name = cfg.a4, src.name
    mod = Models(src, cfg)
    ids = np.arange(src.y.size)
    out = []
    if kind == "point":
        for k in c4.k_grid:
            for r in range(lo, hi):
                d = kdraw(ids, k, np.random.default_rng(derive_seed(c4.master, "a4", "point", "K", name, k, r)))
                out += [{"k": k, "rep": r, **row} for row in one_draw(src, ids, d, k, mod, cfg)]
    else:
        rng_b = np.random.default_rng(derive_seed(c4.master, "a4", "boot", name))
        groups = [np.flatnonzero(src.y == c) for c in (0, 1)]
        for b in range(hi):
            pos = np.concatenate([g[rng_b.integers(0, g.size, g.size)] for g in groups])
            if b < lo:
                continue
            rb = np.random.default_rng(derive_seed(c4.master, "a4", "boot", name, b))
            halving(src.y, rb)                       # consome os mesmos números que o A4/A6 (oráculo O2)
            for k in c4.k_grid:
                d = kdraw(pos, k, rb)
                out += [{"k": k, "rep": b, **row} for row in one_draw(src, pos, d, k, mod, cfg)]
    D = pd.DataFrame(out)
    D.insert(0, "kind", kind)
    D.insert(0, "source", name)
    return D


def run_all(sources: dict[str, Source], cfg: Cfg, n_jobs: int, chunk: int) -> pd.DataFrame:
    from joblib import Parallel, delayed

    tasks = []
    for s in sorted(sources, key=lambda n: -sources[n].y.size):
        for kind, total in (("point", cfg.a4.n_point_draws), ("boot", cfg.n_boot)):
            tasks += [(s, kind, lo, min(lo + chunk, total)) for lo in range(0, total, chunk)]
    res = Parallel(n_jobs=n_jobs)(delayed(run_chunk)(sources[s], cfg, kind, lo, hi) for s, kind, lo, hi in tasks)
    return pd.concat(res, ignore_index=True).sort_values(["source", "kind", "k", "rep", "model"], kind="mergesort", ignore_index=True)
