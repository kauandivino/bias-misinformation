"""Avaliação MECÂNICA das hipóteses pré-registradas (H1a–H1e, H2, H3a–H3c).

Lê as saídas de E1/E2 e aplica os critérios de ``params.hypotheses`` (congelados junto com o
pré-registro). Decisões: ``suportada`` | ``refutada`` | ``inconclusiva`` (entre os limiares).
Nenhum julgamento manual entra na decisão; a interpretação vai para o caderno de achados.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from provbias.eval import fast_bootstrap as FB
from provbias.eval.metrics import to_binary
from provbias.eval.stats import holm
from provbias.experiments.common import e2_out_dir, results_dir
from provbias.paths import Paths
from provbias.utils.io import to_markdown, write_json, write_table
from provbias.utils.seeds import derive_seed

SUP, REF, INC = "suportada", "refutada", "inconclusiva"


def decide(value: float, support: float, refute: float) -> str:
    if np.isnan(value):
        return INC
    if value >= support:
        return SUP
    if value < refute:
        return REF
    return INC


# ---------------------------------------------------------------------------------------- E1
def evaluate_e1(paths: Paths, params: dict[str, Any], exploratory: bool = False) -> tuple[list, dict]:
    H = params["hypotheses"]
    out = results_dir(paths, "e1", exploratory)
    df = pd.read_csv(out / "e1_by_fold.csv")

    def stat(task, variant, level):
        s = df[(df["task"] == task) & (df["variant"] == variant) & (df["level"] == level)]["macro_f1"]
        return float(s.mean()) if len(s) else np.nan, float(s.std()) if len(s) > 1 else np.nan, int(len(s))

    rows = []
    for hid in ("h1a", "h1c", "h1e"):
        h = H[hid]
        m, sd, n = stat(h["task"], h["variant"], h["level"])
        rows.append({"hipotese": hid.upper(), "tarefa": f"{h['task']} / {h['variant']} / {h['level']}",
                     "estimativa": m, "dp_folds": sd, "folds": n,
                     "criterio": f"suporte >= {h['support']}; refutação < {h['refute']}",
                     "decisao": decide(m, h["support"], h["refute"])})
    h = H["h1b"]
    vals = [stat(h["task"], v, h["level"]) for v in h["variants"]]
    means = [v[0] for v in vals]
    dec = SUP if all(x >= h["support"] for x in means) else (REF if any(x < h["refute"] for x in means) else INC)
    rows.append({"hipotese": "H1B", "tarefa": f"{h['task']} / {'+'.join(h['variants'])} / {h['level']}",
                 "estimativa": float(min(means)), "dp_folds": np.nan, "folds": min(v[2] for v in vals),
                 "criterio": f"ambas >= {h['support']}; refutação se alguma < {h['refute']} (estimativa = mínimo)",
                 "decisao": dec})
    h = H["h1d"]
    m, sd, n = stat(h["task"], h["variant"], h["level"])
    rows.append({"hipotese": "H1D", "tarefa": f"{h['task']} / {h['variant']} / {h['level']}", "estimativa": m,
                 "dp_folds": sd, "folds": n, "criterio": "exploratória (sem critério)", "decisao": "exploratória"})
    t = pd.DataFrame(rows).sort_values("hipotese")
    written = write_table(t, out / "hypotheses_e1")
    written.append(write_json({"decisions": t.to_dict(orient="records")}, out / "hypotheses_e1.json"))
    return written, {"decisions": dict(zip(t["hipotese"], t["decisao"], strict=True))}


# ---------------------------------------------------------------------------------------- E2
def _pooled(P: pd.DataFrame, protocol: str) -> pd.DataFrame:
    d = P[P["protocol"] == protocol]
    if not d["rid"].is_unique:
        raise ValueError(f"{protocol}: item com mais de uma predição (esperado: 1 por item)")
    return d.set_index("rid")


def evaluate_e2(paths: Paths, params: dict[str, Any], exploratory: bool = False,
                scenario: str = "main") -> tuple[list, dict]:
    H = params["hypotheses"]
    master, nb = int(params["seed"]), int(H["n_boot"])
    suffix = ("_exploratory" if exploratory else "") + ("" if scenario == "main" else f"_{scenario}")
    preds = pd.read_parquet(paths.processed / "predictions" / f"e2{suffix}.parquet")
    corpus = pd.read_parquet(paths.corpus, columns=["rid", "source", "label", "keep"])
    P = preds.merge(corpus.loc[corpus["keep"], ["rid", "source", "label"]], on="rid", how="left", validate="many_to_one")
    out = e2_out_dir(paths, exploratory, scenario)
    rows, details = [], {}

    # ---- H2: PSR no RG agrupado (todas as predições do RG; 1 por item)
    rg = _pooled(P, "RG")
    y = to_binary(rg["label"].to_numpy())
    W = FB.stratified_weights((rg["source"] + "|" + rg["label"]).to_numpy(), nb, derive_seed(master, "hyp", scenario, "H2"))
    psr_rows = []
    for prov in [b for b in ("B1", "B2", "B4") if f"score_{b}" in rg]:
        for metric in ("auroc", "macro_f1"):
            r = FB.psr_ci(metric, y, rg["score_F1"], rg[f"score_{prov}"], rg["score_B0"], W)
            psr_rows.append({"b_prov": prov, "metric": metric, **r})
    psr_t = pd.DataFrame(psr_rows)
    h = H["h2"]
    main = psr_t[(psr_t["b_prov"] == h["b_prov"]) & (psr_t["metric"] == h["metric"])].iloc[0]
    dec = SUP if (main["point"] >= h["support"] and main["ci_low"] >= h["support_ci_low"]) else (
        REF if main["point"] < h["refute"] else INC)
    rows.append({"hipotese": "H2", "estimativa": main["point"], "ic95": f"[{main['ci_low']:.3f}, {main['ci_high']:.3f}]",
                 "criterio": f"PSR({h['b_prov']},{h['metric']}) >= {h['support']} e IC inf >= {h['support_ci_low']}; "
                             f"refutação < {h['refute']}", "decisao": dec})
    details["psr_pooled_rg"] = psr_t

    # ---- H3a: mesma fonte, mesmo item — treinado COM a fonte (RG) vs SEM a fonte (LODO)
    h = H["h3a"]
    lodo = P[P["protocol"] == "LODO"].set_index("rid")
    eligible = [s for s, g in corpus[corpus["keep"]].groupby("source")
                if g["label"].value_counts().reindex(["fake", "true"], fill_value=0).min() >= h["min_per_class"]]
    d_rows = []
    for s in sorted(eligible):
        items = rg[rg["source"] == s]
        if items.empty or not set(items.index) <= set(lodo.index):
            continue
        lo = lodo.loc[items.index]
        ys = to_binary(items["label"].to_numpy())
        Ws = FB.stratified_weights(items["label"].to_numpy(), nb, derive_seed(master, "hyp", scenario, "H3a", s))
        for metric in ("macro_f1", "auroc"):
            r = FB.paired_diff(metric, ys, items["score_F1"], lo["score_F1"], Ws)
            d_rows.append({"source": s, "metric": metric, "id_rg": FB.point(metric, ys, items["score_F1"].to_numpy()),
                           "ood_lodo": FB.point(metric, ys, lo["score_F1"].to_numpy()), **r})
    d_t = pd.DataFrame(d_rows)
    details["h3a_per_source"] = d_t
    if not d_t.empty:
        dm = d_t[d_t["metric"] == h["metric"]]
        mean_drop = float(dm["diff"].mean())
        rows.append({"hipotese": "H3A", "estimativa": mean_drop,
                     "ic95": "por fonte em h3a_per_source", "criterio":
                     f"média de Δ{h['metric']} (RG−LODO) >= {h['support']}; refutação < {h['refute']}; fontes: {', '.join(dm['source'])}",
                     "decisao": decide(mean_drop, h["support"], h["refute"])})

    # ---- H3b: algum fold OOD com AUROC < 0,5 (teste unilateral por bootstrap + Holm)
    h = H["h3b"]
    if {"LODO", "WP"} <= set(P["protocol"]):
        f_rows = []
        for (proto, fold), g in P[P["protocol"].isin(["LODO", "WP"])].groupby(["protocol", "fold"]):
            minority = g["label"].value_counts().reindex(["fake", "true"], fill_value=0).min()
            yg = to_binary(g["label"].to_numpy())
            Wg = FB.stratified_weights((g["source"] + "|" + g["label"]).to_numpy(), nb,
                                       derive_seed(master, "hyp", scenario, "H3b", proto, fold))
            c = FB.ci("auroc", yg, g["score_F1"].to_numpy(), Wg)
            f_rows.append({"protocol": proto, "fold": fold, "n": len(g), "minority": int(minority),
                           "eligible": bool(minority >= h["min_per_class"]), "auroc": c["point"],
                           "ci_low": c["ci_low"], "ci_high": c["ci_high"], "p_one_sided": c["p_below_half"]})
        f_t = pd.DataFrame(f_rows)
        el = f_t["eligible"]
        f_t["p_holm"] = np.nan
        f_t.loc[el, "p_holm"] = holm(f_t.loc[el, "p_one_sided"].to_numpy())
        details["h3b_folds"] = f_t
        hit = f_t[el & (f_t["p_holm"] < h["alpha"]) & (f_t["auroc"] < 0.5)]
        rows.append({"hipotese": "H3B", "estimativa": float(f_t.loc[el, "auroc"].min()),
                     "ic95": "por fold em h3b_folds",
                     "criterio": f"algum fold elegível com AUROC < 0,5 (Holm, α={h['alpha']})",
                     "decisao": SUP if len(hit) else "não suportada"})

    # ---- H3c: vazamento do split ingênuo (R − RG, mesmos itens)
    if "R" in set(P["protocol"]):
        r_ = _pooled(P, "R").loc[rg.index]
        r = FB.paired_diff("macro_f1", y, r_["score_F1"], rg["score_F1"], W)
        rows.append({"hipotese": "H3C", "estimativa": r["diff"], "ic95": f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
                     "criterio": "descritiva: macro-F1(R) − macro-F1(RG) > 0 com IC excluindo 0",
                     "decisao": "descritiva"})
        details["h3c"] = pd.DataFrame([r])

    t = pd.DataFrame(rows)
    written = write_table(t, out / "hypotheses_e2")
    for name, frame in details.items():
        written += write_table(frame, out / f"hyp_{name}")
    written.append(write_json({"scenario": scenario, "decisions": t.to_dict(orient="records")}, out / "hypotheses_e2.json"))
    (out / "hypotheses_e2_report.md").write_text(
        f"# Hipóteses E2 — cenário {scenario}\n\n" + to_markdown(t) + "\n## PSR (RG agrupado)\n\n"
        + to_markdown(psr_t) + ("\n## H3a por fonte\n\n" + to_markdown(d_t) if not d_t.empty else ""),
        encoding="utf-8", newline="\n")
    written.append(out / "hypotheses_e2_report.md")
    return written, {"decisions": dict(zip(t["hipotese"], t["decisao"], strict=True))}
