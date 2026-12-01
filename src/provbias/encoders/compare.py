"""Comparação pareada TF-IDF × embeddings congelados (adendo A1, análise R1 — DESCRITIVA).

Mesmos itens, mesmos folds e as mesmas reamostras para as duas representações:
- E1: diferença de macro-F1 por (tarefa, variante, nível), pareada por fold;
- E2/H2: PSR(b, métrica) de cada representação nas predições agrupadas do RG e a diferença, com IC
  95% por bootstrap estratificado (fonte × rótulo), mesmas reamostras para tudo;
- E2/H3a: queda RG→LODO por fonte em cada representação e a diferença das quedas (bootstrap por
  fonte; a média sobre as fontes usa reamostras independentes por fonte, combinadas por índice);
- desempenho do detector (AUROC, macro-F1) no RG e no LODO agrupados.
Nenhuma decisão é tomada aqui: R1 é descritiva por pré-registro (adendo A1 §3).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from provbias.encoders.common import FamilyPaths
from provbias.eval import fast_bootstrap as FB
from provbias.eval.metrics import psr, to_binary
from provbias.paths import Paths
from provbias.utils.io import to_markdown, write_json, write_table
from provbias.utils.seeds import derive_seed

REF = "tfidf"


def _ci(v: np.ndarray) -> tuple[float, float]:
    v = v[~np.isnan(v)]
    return (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if v.size else (np.nan, np.nan)


def compare_e1(paths: Paths, fp: FamilyPaths) -> pd.DataFrame:
    keys = ["task", "variant", "level", "fold"]
    a = pd.read_csv(paths.results_for("e1") / "e1_by_fold.csv", dtype={"fold": str})
    b = pd.read_csv(fp.results_for("e1") / "e1_by_fold.csv", dtype={"fold": str})
    m = a[keys + ["macro_f1", "n_test"]].merge(b[keys + ["macro_f1", "n_test"]], on=keys, suffixes=("_tfidf", "_emb"),
                                               validate="one_to_one")
    if not (m["n_test_tfidf"] == m["n_test_emb"]).all():
        raise RuntimeError("E1: itens de teste diferem entre representações")
    m["diff"] = m["macro_f1_emb"] - m["macro_f1_tfidf"]
    return (m.groupby(["task", "variant", "level"])
            .agg(tfidf=("macro_f1_tfidf", "mean"), emb=("macro_f1_emb", "mean"), diff_mean=("diff", "mean"),
                 diff_min=("diff", "min"), diff_max=("diff", "max"), folds_emb_higher=("diff", lambda d: int((d > 0).sum())),
                 folds=("diff", "size"))
            .reset_index())


def _load_preds(path, corpus: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_parquet(path)
    return p.merge(corpus, on="rid", how="left", validate="many_to_one")


def compare_e2(paths: Paths, fp: FamilyPaths, params: dict[str, Any], n_boot: int) -> dict[str, pd.DataFrame]:
    master = int(params["seed"])
    corpus = pd.read_parquet(paths.corpus, columns=["rid", "source", "label", "keep"])
    corpus = corpus.loc[corpus["keep"], ["rid", "source", "label"]]
    P = {REF: _load_preds(paths.processed / "predictions" / "e2.parquet", corpus),
         "emb": _load_preds(fp.processed / "predictions" / "e2.parquet", corpus)}
    out: dict[str, pd.DataFrame] = {}

    # ---- RG agrupado: PSR e desempenho, mesmas reamostras
    rg = {k: v[v["protocol"] == "RG"].set_index("rid") for k, v in P.items()}
    idx = rg[REF].index
    if set(idx) != set(rg["emb"].index):
        raise RuntimeError("RG: itens diferentes entre representações")
    rg["emb"] = rg["emb"].loc[idx]
    base = rg[REF]
    y = to_binary(base["label"].to_numpy())
    W = FB.stratified_weights((base["source"] + "|" + base["label"]).to_numpy(), n_boot,
                              derive_seed(master, "a1", "compare", "RG"))
    reps = {(k, m, met): FB.metric_replicates(met, y, rg[k][f"score_{m}"].to_numpy(float), W)
            for k in rg for m in ("F1", "B0", "B1", "B2", "B4") for met in ("auroc", "macro_f1")}
    pts = {(k, m, met): FB.point(met, y, rg[k][f"score_{m}"].to_numpy(float))
           for k in rg for m in ("F1", "B0", "B1", "B2", "B4") for met in ("auroc", "macro_f1")}
    rows = []
    for prov in ("B1", "B2", "B4"):
        for met in ("auroc", "macro_f1"):
            val, rep_v = {}, {}
            for k in rg:
                val[k] = psr(pts[(k, "F1", met)], pts[(k, prov, met)], pts[(k, "B0", met)])
                rep_v[k] = np.array([psr(a, b, c) for a, b, c in zip(reps[(k, "F1", met)], reps[(k, prov, met)],
                                                                      reps[(k, "B0", met)], strict=True)])
            lo_t, hi_t = _ci(rep_v[REF])
            lo_e, hi_e = _ci(rep_v["emb"])
            lo_d, hi_d = _ci(rep_v["emb"] - rep_v[REF])
            rows.append({"b_prov": prov, "metric": met, "psr_tfidf": val[REF], "tfidf_ci_low": lo_t,
                         "tfidf_ci_high": hi_t, "psr_emb": val["emb"], "emb_ci_low": lo_e, "emb_ci_high": hi_e,
                         "diff": val["emb"] - val[REF], "diff_ci_low": lo_d, "diff_ci_high": hi_d})
    out["psr_rg"] = pd.DataFrame(rows)
    perf = []
    for m in ("F1", "B2", "B4"):
        for met in ("auroc", "macro_f1"):
            lo, hi = _ci(reps[("emb", m, met)] - reps[(REF, m, met)])
            perf.append({"protocol": "RG", "model": m, "metric": met, "tfidf": pts[(REF, m, met)],
                         "emb": pts[("emb", m, met)], "diff": pts[("emb", m, met)] - pts[(REF, m, met)],
                         "diff_ci_low": lo, "diff_ci_high": hi})

    # ---- LODO agrupado: desempenho do detector fora da fonte
    lodo = {k: v[v["protocol"] == "LODO"].set_index("rid") for k, v in P.items()}
    lidx = lodo[REF].index
    if not lidx.is_unique or set(lidx) != set(lodo["emb"].index):
        raise RuntimeError("LODO: itens diferentes entre representações")
    lodo["emb"] = lodo["emb"].loc[lidx]
    yl = to_binary(lodo[REF]["label"].to_numpy())
    Wl = FB.stratified_weights((lodo[REF]["source"] + "|" + lodo[REF]["label"]).to_numpy(), n_boot,
                               derive_seed(master, "a1", "compare", "LODO"))
    for met in ("auroc", "macro_f1"):
        r = FB.paired_diff(met, yl, lodo["emb"]["score_F1"], lodo[REF]["score_F1"], Wl)
        perf.append({"protocol": "LODO", "model": "F1", "metric": met,
                     "tfidf": FB.point(met, yl, lodo[REF]["score_F1"].to_numpy(float)),
                     "emb": FB.point(met, yl, lodo["emb"]["score_F1"].to_numpy(float)),
                     "diff": r["diff"], "diff_ci_low": r["ci_low"], "diff_ci_high": r["ci_high"]})
    out["detector"] = pd.DataFrame(perf)

    # ---- H3a: quedas RG -> LODO nos mesmos itens, por fonte, e diferença entre representações
    h = params["hypotheses"]["h3a"]
    eligible = [s for s, g in corpus.groupby("source")
                if g["label"].value_counts().reindex(["fake", "true"], fill_value=0).min() >= h["min_per_class"]]
    d_rows, drop_reps = [], {REF: [], "emb": []}
    for s in sorted(eligible):
        items = base[base["source"] == s].index
        if not set(items) <= set(lidx):
            continue
        ys = to_binary(base.loc[items, "label"].to_numpy())
        Ws = FB.stratified_weights(base.loc[items, "label"].to_numpy(), n_boot, derive_seed(master, "a1", "compare", "H3a", s))
        drops, drop_pt = {}, {}
        for k in (REF, "emb"):
            a_ = rg[k].loc[items, "score_F1"].to_numpy(float)
            b_ = lodo[k].loc[items, "score_F1"].to_numpy(float)
            drops[k] = FB.metric_replicates(h["metric"], ys, a_, Ws) - FB.metric_replicates(h["metric"], ys, b_, Ws)
            drop_pt[k] = FB.point(h["metric"], ys, a_) - FB.point(h["metric"], ys, b_)
            drop_reps[k].append(drops[k])
        lo, hi = _ci(drops["emb"] - drops[REF])
        d_rows.append({"source": s, "metric": h["metric"], "drop_tfidf": drop_pt[REF], "drop_emb": drop_pt["emb"],
                       "diff": drop_pt["emb"] - drop_pt[REF], "diff_ci_low": lo, "diff_ci_high": hi})
    d_t = pd.DataFrame(d_rows)
    if not d_t.empty:
        mt, me = np.mean(drop_reps[REF], axis=0), np.mean(drop_reps["emb"], axis=0)
        lo, hi = _ci(me - mt)
        d_t = pd.concat([d_t, pd.DataFrame([{"source": "MÉDIA", "metric": h["metric"],
                                             "drop_tfidf": d_t["drop_tfidf"].mean(), "drop_emb": d_t["drop_emb"].mean(),
                                             "diff": d_t["drop_emb"].mean() - d_t["drop_tfidf"].mean(),
                                             "diff_ci_low": lo, "diff_ci_high": hi}])], ignore_index=True)
    out["h3a_drops"] = d_t
    return out


def run_compare(paths: Paths, params: dict[str, Any]) -> tuple[list, dict]:
    a1 = params["a1"]
    fp = FamilyPaths(paths.root, rep=a1["representation"])
    n_boot = int(a1["compare"]["n_boot"])
    out_dir = fp.results_for("compare")
    e1 = compare_e1(paths, fp)
    e2 = compare_e2(paths, fp, params, n_boot)
    written = write_table(e1, out_dir / "compare_e1")
    for k, v in e2.items():
        written += write_table(v, out_dir / f"compare_e2_{k}")
    md = (f"# Comparação TF-IDF × {a1['representation']} (congelado) — R1, descritiva\n\n"
          "Valores: `emb − tfidf`; IC 95% por bootstrap pareado (mesmos itens, mesmas reamostras).\n\n"
          "## E1 — macro-F1 de identificação da fonte\n\n" + to_markdown(e1)
          + "\n## E2 — PSR no RG agrupado\n\n" + to_markdown(e2["psr_rg"])
          + "\n## E2 — desempenho\n\n" + to_markdown(e2["detector"])
          + "\n## E2 — queda RG → LODO (H3a)\n\n" + to_markdown(e2["h3a_drops"]))
    from provbias.encoders.figures import compare_figures

    e1_both = pd.concat([pd.read_csv(paths.results_for("e1") / "e1_summary.csv").assign(rep="TF-IDF"),
                         pd.read_csv(fp.results_for("e1") / "e1_summary.csv").assign(rep="BERTimbau congelado")])
    written += compare_figures(e1_both, e2["psr_rg"], e2["h3a_drops"], out_dir)
    rp = out_dir / "compare_report.md"
    rp.write_text(md, encoding="utf-8", newline="\n")
    written.append(rp)
    main = e2["psr_rg"].query("b_prov == 'B4' and metric == 'auroc'").iloc[0]
    summary = {"psr_b4_auroc": {"tfidf": main["psr_tfidf"], "emb": main["psr_emb"], "diff": main["diff"],
                                "ci": [main["diff_ci_low"], main["diff_ci_high"]]}}
    written.append(write_json(summary, out_dir / "compare_summary.json"))
    return written, summary
