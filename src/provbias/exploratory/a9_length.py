"""Por que o detector ordena ao contrário no FakeTrue.Br? Papel do tamanho do texto (exploratório, A9).

Feito DEPOIS dos resultados do A9; não decide nenhuma hipótese. Quatro tabelas:
    length_sources    direção do tamanho por fonte: AUROC de "texto mais longo = falsa"
    length_detectors  por detector e fonte nova: AUROC, correlação com o tamanho e AUROC entre itens de tamanho parecido
    length_fewshot    k = 20: só o tamanho × só os rótulos (embedding), e o AUROC deste entre tamanhos parecidos
    gain_vs_gap       9 fontes (A8 + A9): ganho da soma × distância entre o detector e só os rótulos

Uso:  python -m provbias.exploratory.a9_length
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from provbias.a4.engine import kdraw
from provbias.a6.control import FewShot, standardize
from provbias.a8.engine import PartSource, run_all
from provbias.a9.common import a9_paths, processed_root
from provbias.a9.linear import JointStore
from provbias.a9.run import config
from provbias.config import load_params
from provbias.eval.metrics import auroc
from provbias.paths import Paths
from provbias.utils.io import write_table
from provbias.utils.seeds import derive_seed

BINS = 20


def strata(n: np.ndarray, bins: int = BINS) -> np.ndarray:
    return np.unique(np.quantile(n, np.linspace(0, 1, bins + 1)[1:-1])).searchsorted(n, side="right")


def matched_auroc(y: np.ndarray, v: np.ndarray, g: np.ndarray) -> float:
    """AUROC só sobre pares falsa × verdadeira da mesma faixa de tamanho (faixas pesadas pelo nº de pares)."""
    num = den = 0.0
    for b in np.unique(g):
        m = g == b
        w = float((y[m] == 1).sum()) * float((y[m] == 0).sum())
        if w:
            num, den = num + w * auroc(y[m], v[m]), den + w
    return num / den


def main() -> None:
    paths = Paths.discover()
    params = load_params(paths)
    out = paths.results / "a9_exploratory"
    n9 = a9_paths(paths)
    c = pd.read_parquet(n9.corpus, columns=["rid", "source", "label", "n_tokens_norm", "cluster_id", "role", "keep"])
    s = pd.read_parquet(n9.splits)
    train = set(s.loc[s["part"] == "train", "rid"])
    c = c.assign(y=(c["label"] == "fake").astype(int), n=c["n_tokens_norm"].astype(float))
    old, new = c[c["rid"].isin(train)], c[(c["role"] == "new") & c["keep"]]

    def desc(name, d, role):
        return {"fonte": name, "papel": role, "itens": len(d), "mediana_falsas": d.loc[d.y == 1, "n"].median(),
                "mediana_verdadeiras": d.loc[d.y == 0, "n"].median(), "auroc_mais_longo_e_falsa": auroc(d.y.to_numpy(), d.n.to_numpy())}

    rows = [desc(k, d, "treino") for k, d in old.groupby("source")] + [desc("todas", old, "treino")]
    write_table(pd.DataFrame(rows + [desc(k, d, "nova") for k, d in new.groupby("source")]), out / "length_sources")

    L = pd.read_parquet(processed_root(paths) / "l" / "predictions.parquet").set_index("rid")
    P = {("linear", k.split("_")[1], k.split("_")[0], 0): L[k] for k in L}
    jobs = paths.root / "data" / "external" / "a9_gpu" / "jobs"
    for f in sorted(jobs.glob("*_new_r*/preds.parquet")):
        enc, met, _, r = f.parent.name.rsplit("_", 3)
        P[("ajustado", enc, met, int(r[1:]))] = pd.read_parquet(f).set_index("rid")["score"]
    rows = []
    for src, d in new.groupby("source"):
        y, n = d.y.to_numpy(), d.n.to_numpy()
        g = strata(n)
        for (kind, m, met, r), p in P.items():
            v = p.loc[d["rid"]].to_numpy(float)
            rows.append({"fonte": src, "tipo": kind, "modelo": m, "metodo": met, "semente": r, "auroc": auroc(y, v),
                         "spearman_com_tamanho": spearmanr(v, n).statistic, "auroc_tamanho_parecido": matched_auroc(y, v, g)})
    T = pd.DataFrame(rows)
    T = T.groupby(["fonte", "tipo", "modelo", "metodo"], as_index=False).agg(
        sementes=("semente", "size"), auroc=("auroc", "mean"), auroc_min=("auroc", "min"), auroc_max=("auroc", "max"),
        spearman_com_tamanho=("spearman_com_tamanho", "mean"), auroc_tamanho_parecido=("auroc_tamanho_parecido", "mean"))
    write_table(T, out / "length_detectors")

    cfg, store = replace(config(params), k_grid=(20,), n_boot=0), JointStore(paths)
    parts, extra = [], []
    for src, d in new.groupby("source"):
        d = d.sort_values("rid", kind="mergesort")
        y, n, X = d.y.to_numpy(), d.n.to_numpy(), standardize(store.rows("L0", d["rid"].to_numpy()))
        parts.append(PartSource(src, y, pd.factorize(d["cluster_id"])[0], {"tamanho": standardize(np.log1p(n)[:, None]), "embedding": X}))
        fs, g, ids, a = FewShot(X, cfg.alphas), strata(n), np.arange(y.size), []
        for r in range(200):
            k = kdraw(ids, 20, np.random.default_rng(derive_seed(cfg.master, "a4", "point", "K", src, 20, r)))
            if y[k.cal_pos].min() != y[k.cal_pos].max():
                m = k.eval_mask
                a.append(matched_auroc(y[m], fs.scores(k.cal_pos, y[k.cal_pos])[0][m], g[m]))
        extra.append({"fonte": src, "auroc_embedding_tamanho_parecido": float(np.mean(a))})
    D = run_all(parts, cfg, 2, 100).groupby(["source", "model"])[["f1", "auc"]].mean().unstack("model")
    D.columns = [f"{'macro_f1' if q == 'f1' else 'auroc'}_{m.split('|')[1]}" for q, m in D.columns]
    write_table(D.rename_axis("fonte").reset_index().merge(pd.DataFrame(extra), on="fonte"), out / "length_fewshot")

    rows = []
    for ad, part in (("a8", "l"), ("a8", "g"), ("a9", "l"), ("a9", "g")):
        R = pd.read_csv(paths.results / ad / part / "r3_sources.csv")
        for f, d in R[R["k"] == 20].groupby("grupo", sort=False):
            e = d.set_index("contraste")["estimativa"]
            a, b = (float(e[[i for i in e.index if i.startswith(w)][0]]) for w in ("soma(PoE) − só os rótulos", "soma(PoE) − detector PoE"))
            rows.append({"estudo": ad.upper(), "parte": part.upper(), "fonte": f, "detector_menos_rotulos": a - b,
                         "soma_menos_rotulos": a, "soma_menos_detector": b, "soma_menos_melhor": min(a, b)})
    G = pd.DataFrame(rows)
    write_table(G, out / "gain_vs_gap")
    for part, d in G.groupby("parte"):
        print(part, "Spearman(detector-rotulos, soma-rotulos) =", round(float(spearmanr(d["detector_menos_rotulos"], d["soma_menos_rotulos"]).statistic), 3),
              "| media soma-melhor =", round(float(d["soma_menos_melhor"].mean()), 4), "| n =", len(d))


if __name__ == "__main__":
    main()
