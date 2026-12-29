"""Exploratório (depois dos resultados do A7): quanto o desenho do A7 conseguiria enxergar?

1. Controle positivo. Troca o escore do PoE por um escore sintético com o MESMO AUROC em cada fonte e
   independente do embedding dado o rótulo (z = d·y + ruído gaussiano). É o caso favorável de um detector
   que erra em itens diferentes dos do classificador local. Mesmos sorteios da execução oficial.
2. Soma simples dos escores padronizados (S2) em todos os k e em AUROC, com os IC do A7.

Uso: ``python -m provbias.exploratory.a7_ceiling`` -> ``results/a7_exploratory/``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

from provbias.a4 import methods as M
from provbias.a4.engine import kdraw
from provbias.a6.common import Source, load_sources
from provbias.a6.control import FewShot, standardize
from provbias.a6.report import Estimator, Values, _row
from provbias.a7.engine import Cfg
from provbias.a7.joint import Joint, standardized_logit
from provbias.a7.report import const, pre
from provbias.config import load_params
from provbias.eval.metrics import auroc
from provbias.paths import Paths
from provbias.utils.io import to_markdown, write_table
from provbias.utils.seeds import derive_seed

K = 50
BLOCK = 125


def synthetic_score(y: np.ndarray, auc: float, rng: np.random.Generator) -> np.ndarray:
    """Escore com AUROC esperado ``auc``; dado o rótulo, é ruído puro."""
    z = np.sqrt(2) * norm.ppf(auc) * y + rng.normal(size=y.size)
    return (z - z.mean()) / z.std()


def positive_control(s: Source, cfg: Cfg, lo: int, hi: int) -> list[dict]:
    X = standardize(s.emb)
    joint, few = Joint(X, cfg.alphas, cfg.rhos), FewShot(X, cfg.alphas)
    real = standardized_logit(s.ood["poe"])
    target, out = auroc(s.y, real), []
    for r in range(lo, hi):
        d = kdraw(np.arange(s.y.size), K, np.random.default_rng(derive_seed(cfg.a4.master, "a4", "point", "K", s.name, K, r)))
        yc, ev = s.y[d.cal_pos], d.eval_mask
        if yc.min() == yc.max():
            continue
        syn = synthetic_score(s.y, target, np.random.default_rng(derive_seed(cfg.a4.master, "a7x", "synthetic", s.name, r)))
        J, _, _ = joint.scores(d.cal_pos, yc, np.column_stack([real, syn]))
        only = few.scores(d.cal_pos, yc)[0]
        o = (only - only.mean()) / only.std()
        prev = (yc.sum() + 1) / (yc.size + 2)
        for name, v in {"só os rótulos": only, "PoE": real, "sintético": syn, "conjunto PoE": J[:, 0],
                        "conjunto sintético": J[:, 1], "soma PoE": o + real, "soma sintético": o + syn}.items():
            out.append({"fonte": s.name, "rep": r, "receita": name, "auroc": auroc(s.y[ev], v[ev]),
                        "macro_f1": M.macro_f1_at(s.y[ev], v[ev], M.quantile_threshold(v, prev))})
    return out


def simple_sum(paths: Paths, params: dict) -> pd.DataFrame:
    a, a6 = params["a7"], params["a6"]
    D = pd.read_parquet(paths.root / "data/processed/a7/draws.parquet")
    V = Values(D, pd.read_parquet(paths.root / a["a6_base"]))
    E = Estimator(V, sorted(D["source"].unique()), list(a6["erm_seeds"]), int(params["seed"]))
    rows = []
    for k in Cfg.from_params(params).a4.k_grid:
        for q, name in ((f"K2@{k}", "macro-F1"), *(((f"auc@{k}", "AUROC"),) if k == K else ())):
            avg, joint, det = pre(V, "avg_", q), pre(V, "joint_", q), pre(V, "", q)
            for m in (*a["methods"], "erm"):
                for lab, kw in {"soma − só os rótulos": {"fa": avg, "other": const(V, "only_bert", q)},
                                "soma − detector": {"fa": lambda s, x, f=avg, g=det: f(s, x) - g(s, x)},
                                "soma − conjunto aprendido": {"fa": lambda s, x, f=avg, g=joint: f(s, x) - g(s, x)}}.items():
                    rows.append(_row(E.contrast(f"X|{k}|{name}|{lab}|{m}", m, **kw), k=k, medida=name, contraste=lab, detector=m))
    return pd.DataFrame(rows)


def main() -> None:
    paths = Paths.discover()
    params = load_params(paths)
    cfg, out = Cfg.from_params(params), paths.root / "results" / "a7_exploratory"
    src, n = load_sources(paths, params), cfg.a4.n_point_draws
    res = Parallel(n_jobs=int(params["a7"]["n_jobs"]))(delayed(positive_control)(s, cfg, lo, min(lo + BLOCK, n))
                                                        for s in src.values() for lo in range(0, n, BLOCK))
    P = pd.DataFrame(sum(res, []))
    for q in ("macro_f1", "auroc"):
        T = P.pivot_table(index="fonte", columns="receita", values=q, aggfunc="mean")
        T.loc["média"] = T.mean()
        write_table(T.reset_index(), out / f"positive_control_{q}")
        print(q, to_markdown(T.reset_index()), sep="\n")
    S = simple_sum(paths, params)
    write_table(S, out / "simple_sum")
    print(to_markdown(S))


if __name__ == "__main__":
    main()
