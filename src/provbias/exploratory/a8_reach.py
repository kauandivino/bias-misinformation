"""Alcance do desenho do A8, calculado ANTES do congelamento e só com quantidades já conhecidas.

Usa o detector PoE r0 do A5 (cuja soma já foi vista no A7, exploratório) e um escore SINTÉTICO com o mesmo
AUROC do PoE e independente do texto dado o rótulo: o caso favorável à soma. Responde:
(1) qual ganho é alcançável em k = 10 e k = 20; (2) quanto o número de sorteios por réplica reduz o erro;
(3) qual o poder da regra de decisão (IC de 99%). Nenhum detector do A8 é usado.

Uso: python -m provbias.exploratory.a8_reach [réplicas por bloco] -> results/a8_exploratory/
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

from provbias.a4 import methods as M
from provbias.a4.engine import kdraw
from provbias.a6.common import load_sources
from provbias.a6.control import FewShot, standardize
from provbias.a7.engine import Cfg
from provbias.a7.joint import standardized_logit
from provbias.config import load_params
from provbias.eval.metrics import auroc
from provbias.paths import Paths
from provbias.utils.io import write_table
from provbias.utils.manifest import RunManifest

KS, DRAWS, BLOCKS = (10, 20), 10, 4
COLS = ["so_rotulos", "poe", "sintetico", "soma_poe", "soma_sintetico"]
PAIRS = {"soma(PoE) − só os rótulos": ("soma_poe", "so_rotulos"), "soma(PoE) − PoE com limiar": ("soma_poe", "poe"),
         "teto: soma(sintético) − só os rótulos": ("soma_sintetico", "so_rotulos"),
         "teto: soma(sintético) − sintético com limiar": ("soma_sintetico", "sintetico")}


def _z(v: np.ndarray) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


def _one(s, fs, zp, zq, pos, rng, k) -> list[float]:
    d = kdraw(pos, k, rng)
    c, y, m = pos[d.cal_pos], s.y[pos], d.eval_mask
    yc = s.y[c]
    q = (yc.sum() + 1) / (k + 2)
    if yc.min() == yc.max():
        o = np.zeros(s.y.size)
        out = [M.macro_f1_at(y[m], o[pos][m], -np.inf if yc[0] else np.inf)]
    else:
        o = _z(fs.scores(c, yc)[0])
        out = [M.macro_f1_at(y[m], o[pos][m], M.quantile_threshold(o[pos], q))]
    return out + [M.macro_f1_at(y[m], v[pos][m], M.quantile_threshold(v[pos], q)) for v in (zp, zq, o + zp, o + zq)]


def _run(s, alphas, n: int, block: int) -> list[tuple]:
    rng = np.random.default_rng([8, block])
    fs, zp = FewShot(standardize(s.emb), alphas), standardized_logit(s.ood["poe"])
    delta = np.sqrt(2) * norm.ppf(auroc(s.y, zp))
    groups, ids, out = [np.flatnonzero(s.y == c) for c in (0, 1)], np.arange(s.y.size), []
    for b in range(n):
        zq = _z(delta * s.y + rng.normal(size=s.y.size))
        for kind, pos in (("point", ids), ("boot", np.concatenate([g[rng.integers(0, g.size, g.size)] for g in groups]))):
            out += [(s.name, kind, k, block * 1000 + b, j, *_one(s, fs, zp, zq, pos, rng, k)) for k in KS for j in range(DRAWS)]
    return out


def _table(D: pd.DataFrame) -> pd.DataFrame:
    z975, zdec, noise = norm.ppf(0.975), norm.ppf(0.995), np.random.default_rng(0).normal(size=200_000)
    rows = []
    for k in KS:
        d = D[D["k"] == k]
        pt = d[d["kind"] == "point"].groupby("source")[COLS].mean().mean()
        bo = d[d["kind"] == "boot"]
        for name, (a, b) in PAIRS.items():
            x = bo[["source", "b", "j"]].assign(v=bo[a] - bo[b])
            se = {m: float(x[x["j"] < m].groupby(["source", "b"])["v"].mean().unstack("source").mean(axis=1).std(ddof=1)) for m in (1, 5, 10)}
            r = {"k": k, "contraste": name, "diferenca": pt[a] - pt[b], **{f"erro_padrao_m{m}": v for m, v in se.items()}}
            for sesoi in (0.02, 0.03):
                for true, tag in ((0.025, "efeito_0025"), (r["diferenca"], "efeito_observado")):
                    e = true + se[10] * noise
                    r[f"poder_sesoi{sesoi:.2f}_{tag}"] = float(((e >= sesoi) & (e - zdec * se[10] > 0)).mean())
            r["ic95_m10"] = z975 * se[10]
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    paths = Paths.discover()
    params = load_params(paths)
    src, alphas = load_sources(paths, params), Cfg.from_params(params).alphas
    out = paths.root / "results" / "a8_exploratory"
    with RunManifest(paths.root, "a8_reach:exploratory", out / "_run.json", params={"replicas": n * BLOCKS, "draws": DRAWS},
                     inputs=[paths.corpus]) as rm:
        res = Parallel(n_jobs=4)(delayed(_run)(s, alphas, n, i) for s in sorted(src.values(), key=lambda s: -s.y.size) for i in range(BLOCKS))
        D = pd.DataFrame(sum(res, []), columns=["source", "kind", "k", "b", "j", *COLS])
        rm.add_outputs(write_table(_table(D), out / "reach"))


if __name__ == "__main__":
    main()
