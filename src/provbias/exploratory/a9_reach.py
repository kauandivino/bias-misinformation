"""Alcance do desenho do A9, medido ANTES e só com dados já conhecidos (exploratório).

As fontes do A8 são reduzidas ao tamanho e à prevalência das fontes novas do A9, e o motor do A8 roda com o
detector PoE r1 de cada encoder. Interessa a LARGURA do IC da média das 4 fontes, não a estimativa.
Nenhuma fonte nova é lida aqui.

Uso:  python -m provbias.exploratory.a9_reach
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from provbias.a6.common import load_sources
from provbias.a6.control import standardize
from provbias.a8.common import Job
from provbias.a8.engine import Cfg, Det, PartSource, run_all
from provbias.a8.run import GpuOutputs
from provbias.config import load_params
from provbias.paths import Paths
from provbias.utils.io import write_table
from provbias.utils.seeds import derive_seed

# fonte conhecida -> (fonte nova que ela imita, itens, fração de falsas), pelos tamanhos da auditoria
MIMIC = {"covid19br": ("whavax", 810, 0.33), "fakewhatsapp_br": ("faketweet_br", 296, 0.67),
         "fakebr": ("faketrue_br", 3100, 0.57), "selau_pfn": ("brace_br", 5000, 0.50)}
LEVEL = 0.9875


def main() -> None:
    paths = Paths.discover()
    params = load_params(paths)
    master, enc = int(params["seed"]), "bertimbau_base"
    G, src = GpuOutputs(paths.root / params["a8"]["gpu_src"]), load_sources(paths, params)
    parts = []
    for s, (new, n, f) in MIMIC.items():
        S = src[s]
        rng = np.random.default_rng(derive_seed(master, "a9", "reach", s))
        n1 = round(n * f)
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(S.y == c), m, replace=False) for c, m in ((1, n1), (0, n - n1))
                                      if (S.y == c).sum() >= m]))
        p = {m: G.fit(Job("fit", enc, "poe", s, 1), S.rids)[0] if m == "poe" else S.ood["erm_r1"] for m in ("poe", "erm")}
        parts.append(PartSource(new, S.y[idx], S.clusters[idx], {"bert": standardize(S.emb[idx])},
                                [Det(enc, m, 1, "bert", p[m][idx]) for m in ("poe", "erm")]))
    base = Cfg.from_params(params)
    cfg = Cfg((20,), 20, 200, 400, base.m, base.alphas, master)
    D = run_all(parts, cfg, 4, 50)
    W = D[D["kind"] == "boot"].set_index(["source", "rep", "model"])
    d = f"{enc}_poe_r1"
    e = f"{enc}_erm_r1"
    z = NormalDist().inv_cdf(0.5 + LEVEL / 2)
    rows = []
    for name, a, b, q, sesoi in (("H12a", f"sum|{d}", "only|bert", "f1", 0.02), ("H12b", f"sum|{d}", f"det|{d}", "f1", 0.02),
                                 ("H12c", f"det|{d}", f"det|{e}", "auc", 0.02)):
        X = W[q].unstack("model")
        by = (X[a] - X[b]).unstack("source")
        se = float(by.mean(axis=1).std(ddof=1))
        r = {"hipotese": name, "medida": q, **{f"ep_{s}": float(by[s].std(ddof=1)) for s in by}, "ep_media": se, "meia_largura_ic": z * se}
        for true in (0.02, 0.025, 0.03, 0.04):
            need = max(sesoi, z * se)                   # suportada: estimativa ≥ critério e IC acima de 0
            r[f"poder_{true}"] = 1 - NormalDist(true, se).cdf(need)
        r["poder_refutar_se_0"] = NormalDist(0.0, se).cdf(sesoi - z * se)
        rows.append(r)
    out = paths.results / "a9_exploratory"
    out.mkdir(parents=True, exist_ok=True)
    T = pd.DataFrame(rows)
    write_table(T, out / "reach")
    print(T.T.to_string())


if __name__ == "__main__":
    main()
