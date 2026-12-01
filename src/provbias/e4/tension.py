"""Tensão E1 × E2 (T1, T2) e brechas do A1 sobre agregação do LODO (G2) e truncamento (G3).

Só lê saídas já congeladas do E1/E2 (TF-IDF) e do A1 (BERTimbau congelado); nada é reajustado.

T1 — custo de rótulo dos erros de identificação. Na matriz de confusão do E1 (prov5, folds somados),
um erro que troca a fonte ``a`` por ``b`` custa ``|π_a − π_b|``, em que ``π`` é a taxa de falsas da
fonte. Erros entre fontes com a mesma taxa-base (ex.: Fake.br × FakeWhatsApp.BR) não atrapalham um
modelo que só quer prever o rótulo pela proveniência; erros entre "alegações" (π ≈ 0,89) e as demais
(π ≈ 0,4–0,5) atrapalham muito. Medidas balanceadas por classe (como o macro-F1 do E1):
erro ``Ē``, custo ``Γ`` e custo por erro ``κ = Γ / Ē``.

T2 — decomposição do AUROC em pares dentro/entre fontes (``provbias.e4.boot.AucDecomposition``) para
F1, B1, B2 e B4 nas duas representações (RG agrupado, mesmas reamostras).

G2 — LODO por fold: cada fold testa UMA fonte, então o AUROC por fold é intrafonte. Diferença pareada
BERT − TF-IDF por fold e média sobre os folds elegíveis (IC por reamostras combinadas pelo índice).

G3 — truncamento: as decisões de H2 e H3a reavaliadas, pelo avaliador CONGELADO, só nos itens cujo
texto L0 coube inteiro em 512 tokens (as duas representações, mesmo subconjunto).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from provbias.e4 import boot
from provbias.e4.common import a2_results, view
from provbias.encoders.common import FamilyPaths
from provbias.eval import fast_bootstrap as FB
from provbias.experiments.common import load_inputs
from provbias.experiments.hypotheses import evaluate_e2
from provbias.paths import Paths
from provbias.utils.io import read_json, to_markdown, write_json, write_parquet, write_table
from provbias.utils.seeds import derive_seed

REPS = ("tfidf", "emb")


def _pred_paths(paths: Paths, rep: str) -> dict[str, Any]:
    fp = FamilyPaths(paths.root, rep=rep)
    return {"tfidf": paths.processed / "predictions" / "e2.parquet", "emb": fp.processed / "predictions" / "e2.parquet"}


# ----------------------------------------------------------------------------------- T1
def confusion_costs(cm: np.ndarray, pi: np.ndarray) -> dict[str, float]:
    cm = np.asarray(cm, dtype=float)
    D = np.abs(pi[:, None] - pi[None, :])
    n = cm.sum(axis=1)
    err_c = 1 - np.diag(cm) / n
    cost_c = (cm * D).sum(axis=1) / n
    e, g = float(err_c.mean()), float(cost_c.mean())
    tot = cm.sum()
    return {"bal_error": e, "bal_cost": g, "kappa": g / e if e > 0 else np.nan,
            "error": float(1 - np.trace(cm) / tot), "cost": float((cm * D).sum() / tot)}


def confusion_replicates(cm: np.ndarray, pi: np.ndarray, nb: int, seed: int) -> dict[str, np.ndarray]:
    """Bootstrap por linha: cada classe verdadeira reamostrada como multinomial(n_c, linha/n_c)."""
    cm = np.asarray(cm, dtype=np.int64)
    rng = np.random.default_rng(seed)
    n = cm.sum(axis=1)
    rows = [rng.multinomial(n[c], cm[c] / n[c], size=nb) for c in range(len(cm))]
    out = [confusion_costs(np.stack([r[b] for r in rows]), pi) for b in range(nb)]
    return {k: np.array([o[k] for o in out]) for k in out[0]}


def source_fake_rates(corpus: pd.DataFrame, class_map: dict[str, str], labels: list[str]) -> np.ndarray:
    cls = corpus["source"].map(lambda s: class_map.get(s, s))
    r = (corpus["label"] == "fake").groupby(cls).mean()
    return r.reindex(labels).to_numpy(dtype=float)


def t1(paths: Paths, params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    a2 = params["a2"]
    rep, cfg = a2["representation"], a2["tension"]
    master, nb = int(params["seed"]), int(a2["n_boot"])
    corpus, _ = load_inputs(paths)
    files = {"tfidf": paths.root / "results" / "e1" / "e1_details.json",
             "emb": paths.root / "results" / "encoders" / rep / "e1" / "e1_details.json"}
    det = {k: read_json(v)["confusion_matrices"] for k, v in files.items()}
    pts, diffs = [], []
    for level in cfg["t1_levels"]:
        key = f"prov5@{level}"
        labels = det["tfidf"][key]["labels"]
        if det["emb"][key]["labels"] != labels:
            raise RuntimeError(f"{key}: classes diferentes entre representações")
        pi = source_fake_rates(corpus, params["e1"]["class_map"], labels)
        R, P = {}, {}
        for r in REPS:
            cm = np.asarray(det[r][key]["matrix"])
            P[r] = confusion_costs(cm, pi)
            R[r] = confusion_replicates(cm, pi, nb, derive_seed(master, "a2", "t1", r, level))
            for k, v in P[r].items():
                lo, hi = boot.ci(R[r][k])
                pts.append({"level": level, "rep": r, "measure": k, "point": v, "ci_low": lo, "ci_high": hi,
                            "n": int(cm.sum())})
        for k in P["tfidf"]:
            lo, hi = boot.ci(R["emb"][k] - R["tfidf"][k])
            diffs.append({"level": level, "measure": k, "tfidf": P["tfidf"][k], "emb": P["emb"][k],
                          "diff": P["emb"][k] - P["tfidf"][k], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(pts), pd.DataFrame(diffs)


def p1_outcome(diffs: pd.DataFrame, level: str) -> str:
    d = diffs[diffs["level"] == level].set_index("measure")
    if d.loc["bal_cost", "ci_high"] < 0:
        return "favorável forte"
    k = d.loc["kappa"]
    if k["ci_high"] < 0:
        return "favorável"
    if k["ci_low"] > 0:
        return "contrária"
    return "não favorável"


# ----------------------------------------------------------------------------------- T2
def _load(paths: Paths, rep: str, corpus: pd.DataFrame) -> dict[str, pd.DataFrame]:
    c = corpus[["rid", "source", "label"]].reset_index(drop=True)
    return {k: pd.read_parquet(v).merge(c, on="rid", how="left", validate="many_to_one")
            for k, v in _pred_paths(paths, rep).items()}


def t2(paths: Paths, params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    a2 = params["a2"]
    rep = a2["representation"]
    master, nb = int(params["seed"]), int(a2["n_boot"])
    corpus, _ = load_inputs(paths)
    P = _load(paths, rep, corpus)
    rg = {k: v[v["protocol"] == "RG"].set_index("rid") for k, v in P.items()}
    idx = rg["tfidf"].index
    rg["emb"] = rg["emb"].loc[idx]
    y = (rg["tfidf"]["label"] == "fake").astype(int).to_numpy()
    src = rg["tfidf"]["source"].to_numpy()
    W = FB.stratified_weights((rg["tfidf"]["source"] + "|" + rg["tfidf"]["label"]).to_numpy(), nb,
                              derive_seed(master, "a2", "t2", "RG"))
    rows, drows, checks, R = [], [], {}, {}
    for m in a2["tension"]["t2_models"]:
        for r in REPS:
            s = rg[r][f"score_{m}"].to_numpy(float)
            dec = boot.AucDecomposition(y, s, src)
            pt, rv = dec.point(), dec.replicates(W)
            R[(m, r)] = (pt, rv)
            checks[f"{m}:{r}:auroc_identity"] = abs(pt["auroc"] - FB.point("auroc", y, s))
            checks[f"{m}:{r}:sum_identity"] = abs(pt["w_within"] * pt["auc_within"]
                                                  + (1 - pt["w_within"]) * pt["auc_between"] - pt["auroc"])
            for k in ("auroc", "auc_within", "auc_between"):
                lo, hi = boot.ci(rv[k])
                rows.append({"model": m, "rep": r, "measure": k, "point": pt[k], "ci_low": lo, "ci_high": hi})
        (pt_t, rv_t), (pt_e, rv_e) = R[(m, "tfidf")], R[(m, "emb")]
        w_w = pt_t["w_within"]
        for k in ("auroc", "auc_within", "auc_between"):
            lo, hi = boot.ci(rv_e[k] - rv_t[k])
            drows.append({"model": m, "measure": k, "tfidf": pt_t[k], "emb": pt_e[k], "diff": pt_e[k] - pt_t[k],
                          "ci_low": lo, "ci_high": hi})
        dt = pt_e["auroc"] - pt_t["auroc"]
        share = (1 - w_w) * (pt_e["auc_between"] - pt_t["auc_between"]) / dt if abs(dt) > 1e-9 else np.nan
        drows.append({"model": m, "measure": "share_between", "tfidf": np.nan, "emb": np.nan, "diff": share,
                      "ci_low": np.nan, "ci_high": np.nan})
        checks["w_within"] = w_w
    if "B1" in a2["tension"]["t2_models"]:
        checks["B1_within_minus_half"] = max(abs(R[("B1", r)][0]["auc_within"] - 0.5) for r in REPS)
    return pd.DataFrame(rows), pd.DataFrame(drows), checks


def p2_outcome(drows: pd.DataFrame, rows: pd.DataFrame, model: str) -> dict[str, str]:
    d = drows[drows["model"] == model].set_index("measure")
    b, share = d.loc["auc_between"], d.loc["share_between", "diff"]
    if b["ci_low"] > 0 and share >= 0.5:
        main = "favorável"
    elif b["ci_high"] < 0:
        main = "contrária"
    else:
        main = "não favorável"
    w = rows[(rows["model"] == model) & (rows["measure"] == "auc_within")].set_index("rep")
    within = {r: ("acima do acaso" if w.loc[r, "ci_low"] > 0.5 else ("abaixo do acaso" if w.loc[r, "ci_high"] < 0.5
                                                                     else "compatível com 0,5")) for r in REPS}
    return {"P2": main, **{f"within_{r}": v for r, v in within.items()}}


# ----------------------------------------------------------------------------------- G2
def g2(paths: Paths, params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    a2 = params["a2"]
    rep = a2["representation"]
    master, nb = int(params["seed"]), int(a2["n_boot"])
    min_pc = int(params["hypotheses"]["h3b"]["min_per_class"])
    corpus, _ = load_inputs(paths)
    P = _load(paths, rep, corpus)
    lo = {k: v[v["protocol"] == "LODO"].set_index("rid") for k, v in P.items()}
    lo["emb"] = lo["emb"].loc[lo["tfidf"].index]
    rows, reps = [], {"auroc": [], "macro_f1": []}
    for fold, g in lo["tfidf"].groupby("fold"):
        e = lo["emb"].loc[g.index]
        yg = (g["label"] == "fake").astype(int).to_numpy()
        minority = int(min(yg.sum(), len(yg) - yg.sum()))
        Wf = FB.stratified_weights(g["label"].to_numpy(), nb, derive_seed(master, "a2", "g2", fold))
        for met in ("auroc", "macro_f1"):
            r = FB.paired_diff(met, yg, e["score_F1"], g["score_F1"], Wf)
            rows.append({"fold": fold, "metric": met, "n": len(g), "minority": minority,
                         "eligible": minority >= min_pc, "tfidf": FB.point(met, yg, g["score_F1"].to_numpy(float)),
                         "emb": FB.point(met, yg, e["score_F1"].to_numpy(float)), **r})
            if minority >= min_pc:
                reps[met].append(FB.metric_replicates(met, yg, e["score_F1"].to_numpy(float), Wf)
                                 - FB.metric_replicates(met, yg, g["score_F1"].to_numpy(float), Wf))
    per_fold = pd.DataFrame(rows)
    mean_rows = []
    for met, lst in reps.items():
        g = per_fold[(per_fold["metric"] == met) & per_fold["eligible"]]
        lo_, hi_ = boot.ci(np.mean(lst, axis=0))
        mean_rows.append({"metric": met, "folds": len(lst), "tfidf": g["tfidf"].mean(), "emb": g["emb"].mean(),
                          "diff": g["diff"].mean(), "ci_low": lo_, "ci_high": hi_})
    return per_fold, pd.DataFrame(mean_rows)


# ----------------------------------------------------------------------------------- G3
def g3(paths: Paths, params: dict[str, Any], exploratory: bool = False) -> tuple[list, pd.DataFrame]:
    rep = params["a2"]["representation"]
    idx = pd.read_parquet(paths.root / "data" / "processed" / "embeddings" / rep / "L0_index.parquet")
    keep = set(idx.loc[~idx["truncated"], "rid"])
    written, rows = [], []
    for r, f in _pred_paths(paths, rep).items():
        v = view(paths, rep, f"tension/trunc_{r}", exploratory)
        p = pd.read_parquet(f)
        written.append(write_parquet(p[p["rid"].isin(keep)], v.processed / "predictions" / "e2.parquet"))
        w, notes = evaluate_e2(v, params, scenario="main")
        written += w
        t = pd.read_csv(v.results_for("e2") / "main" / "hypotheses_e2.csv")
        for row in t.itertuples():
            rows.append({"rep": r, "hipotese": row.hipotese, "estimativa": row.estimativa, "ic95": row.ic95,
                         "decisao": row.decisao, "n_items_rg": int(p.loc[p["rid"].isin(keep) & (p["protocol"] == "RG")].shape[0])})
    return written, pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- estágio
def run_tension(paths: Paths, params: dict[str, Any], exploratory: bool = False) -> tuple[list, dict]:
    rep = params["a2"]["representation"]
    out = a2_results(paths, rep, "tension", exploratory)
    t1_pts, t1_d = t1(paths, params)
    t2_rows, t2_d, checks = t2(paths, params)
    g2_f, g2_m = g2(paths, params)
    w3, g3_t = g3(paths, params, exploratory)
    written = []
    for name, df in (("t1_confusion_costs", t1_pts), ("t1_diff", t1_d), ("t2_auc_decomposition", t2_rows),
                     ("t2_diff", t2_d), ("g2_lodo_by_fold", g2_f), ("g2_lodo_mean", g2_m),
                     ("g3_truncation_decisions", g3_t)):
        written += write_table(df, out / name)
    written += w3
    outcomes = {"P1": {lv: p1_outcome(t1_d, lv) for lv in params["a2"]["tension"]["t1_levels"]},
                "P2": {m: p2_outcome(t2_d, t2_rows, m) for m in ("B2", "B4")}}
    md = ("# A2 — tensão E1 × E2 e brechas do A1\n\n## T1 — custo de rótulo dos erros de identificação (emb − tfidf)\n\n"
          + to_markdown(t1_d) + "\n## T2 — AUROC em pares dentro/entre fontes\n\n" + to_markdown(t2_rows)
          + "\n### Diferenças (emb − tfidf)\n\n" + to_markdown(t2_d)
          + "\n## G2 — LODO por fold (AUROC = intrafonte)\n\n" + to_markdown(g2_f) + "\n" + to_markdown(g2_m)
          + "\n## G3 — decisões sem os textos truncados\n\n" + to_markdown(g3_t)
          + f"\n## Leituras pré-registradas\n\n```\n{outcomes}\n```\n")
    rp = out / "tension_report.md"
    rp.write_text(md, encoding="utf-8", newline="\n")
    written.append(rp)
    summary = {"outcomes": outcomes, "checks": checks}
    written.append(write_json(summary, out / "tension_summary.json"))
    return written, summary
