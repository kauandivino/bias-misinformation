"""Brecha G1 do A1: a grade de C tinha o menor valor (0,01) escolhido na maioria dos folds.

Reexecuta, com a grade ESTENDIDA para baixo (``a2.cgrid.c_grid``) e tudo o mais idêntico ao A1 (mesmos
folds, sementes, padronização, estimadores e código das famílias):
- E1: as tarefas × níveis que decidem H1a–H1e (LinearSVC);
- E2: RG e LODO com F1, B2 e B4 (regressão logística). B0 e B1 não dependem de C e vêm do A1.
As decisões são reaplicadas pelo avaliador CONGELADO (``evaluate_e1``/``evaluate_e2``) num espaço de
saída próprio (``ViewPaths``). As decisões confirmatórias continuam sendo as do A1; esta é uma análise
de sensibilidade pré-registrada.

Verificação embutida (V3): num fold em que o C escolhido pertence à grade do A1, o classificador é o
mesmo do A1 (mesmos dados, semente e C), logo o resultado tem de ser IGUAL ao do A1.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from provbias.e4.common import a2_results, view
from provbias.encoders.common import FamilyPaths
from provbias.encoders.embed import EmbeddingStore
from provbias.encoders.models import EmbInferredSourcePrior, EmbLinear, EmbPermutedWithinSource
from provbias.experiments.common import iter_folds, load_inputs
from provbias.experiments.e1_identifiability import _target_frame
from provbias.experiments.hypotheses import evaluate_e1, evaluate_e2
from provbias.models.linear import fit_grid
from provbias.paths import Paths
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)


# ------------------------------------------------------------------------------------ E1
def e1_job(paths: Paths, params: dict[str, Any], level: str, fold: str) -> list[dict]:
    a1, cg = params["a1"], params["a2"]["cgrid"]
    rep, cfg = a1["representation"], a1["e1"]
    master = int(params["seed"])
    store = EmbeddingStore(paths, rep)
    corpus, splits = load_inputs(paths)
    d = corpus[corpus.index.isin(store.available(level))]
    tr, va, te = next((t, v, s) for f, t, v, s in iter_folds(d, splits, cfg["protocol"]) if f == fold)
    sc = StandardScaler().fit(store.rows(level, tr["rid"].to_numpy()))
    x_tr, x_va, x_te = (sc.transform(store.rows(level, f["rid"].to_numpy())) for f in (tr, va, te))
    pos = {name: pd.Series(np.arange(len(fr)), index=fr.index) for name, fr in (("tr", tr), ("va", va), ("te", te))}
    rows = []
    for t in cg["e1_tasks"]:
        if level not in t["levels"]:
            continue
        trv, vav, tev = (_target_frame(x, t["task"], t["variant"], cfg["class_map"]) for x in (tr, va, te))
        xs = [m[pos[k].loc[fr.index].to_numpy()] for m, k, fr in ((x_tr, "tr", trv), (x_va, "va", vav), (x_te, "te", tev))]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf, best_c, val = fit_grid(xs[0], trv["target"].to_numpy(), xs[1], vav["target"].to_numpy(),
                                        cfg["estimator"], tuple(cg["c_grid"]),
                                        derive_seed(master, "e1", level, fold, t["task"], t["variant"]))
        pred = clf.predict(xs[2])
        labels = sorted(trv["target"].unique())
        truth = tev["target"].to_numpy()
        rows.append({"level": level, "fold": fold, "task": t["task"], "variant": t["variant"],
                     "n_train": len(trv), "n_test": len(tev), "k": len(labels),
                     "macro_f1": float(f1_score(truth, pred, average="macro", labels=labels, zero_division=0)),
                     "accuracy": float((pred == truth).mean()), "chance_uniform": 1 / len(labels),
                     "majority_share": float(pd.Series(truth).value_counts(normalize=True).max()),
                     "C": best_c, "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
                     **{f"val@{c}": s for c, s in val.items()}})
    log.info("A2 grade E1 %s fold %s concluído", level, fold)
    return rows


# ------------------------------------------------------------------------------------ E2
def e2_job(paths: Paths, params: dict[str, Any], protocol: str, fold: str) -> dict[str, Any]:
    a1, cg = params["a1"], params["a2"]["cgrid"]
    rep, level = a1["representation"], a1["e2"]["level"]
    master = int(params["seed"])
    grid = tuple(cg["c_grid"])
    store = EmbeddingStore(paths, rep)
    corpus, splits = load_inputs(paths)
    tr, va, te = next((t, v, s) for f, t, v, s in iter_folds(corpus, splits, protocol) if f == fold)
    seed = derive_seed(master, "e2", "main", protocol, fold)
    factory = {"F1": lambda: EmbLinear(store=store, level=level, c_grid=grid, seed=seed),
               "B2": lambda: EmbInferredSourcePrior(store=store, level=level, c_grid=grid, seed=seed),
               "B4": lambda: EmbPermutedWithinSource(store=store, level=level, c_grid=grid, seed=seed)}
    scores, fits = {}, []
    for name in cg["e2_models"]:
        model = factory[name]()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(tr, va)
        inner = getattr(model, "model_", None) or getattr(model, "src_clf_", None) or model
        fits.append({"protocol": protocol, "fold": fold, "model": name, "C": getattr(inner, "selected_c", None),
                     "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught)})
        scores[name] = np.asarray(model.predict_proba(te), dtype=float)
    log.info("A2 grade E2 %s/%s concluído", protocol, fold)
    return {"pred": pd.DataFrame({"protocol": protocol, "fold": fold, "rid": te["rid"].to_numpy(),
                                  **{f"score_{k}": v for k, v in scores.items()}}), "fits": fits}


# ------------------------------------------------------------------------------------ estágio
def run_cgrid(paths: Paths, params: dict[str, Any], exploratory: bool = False) -> tuple[list, dict]:
    from joblib import Parallel, delayed

    a1, cg = params["a1"], params["a2"]["cgrid"]
    rep = a1["representation"]
    a1_grid = {float(c) for c in a1["e1"]["c_grid"]}
    fp = FamilyPaths(paths.root, rep=rep)
    corpus, splits = load_inputs(paths)
    folds = lambda p: sorted(splits.loc[splits["protocol"] == p, "fold"].unique())  # noqa: E731
    levels = sorted({lv for t in cg["e1_tasks"] for lv in t["levels"]}, key=lambda s: int(s[1:]))
    jobs = [("e1", lv, f) for lv in levels for f in folds(a1["e1"]["protocol"])]
    jobs += [("e2", p, f) for p in cg["e2_protocols"] for f in folds(p)]
    res = Parallel(n_jobs=int(cg["n_jobs"]), backend="loky")(
        delayed(e1_job if kind == "e1" else e2_job)(paths, params, a, b) for kind, a, b in jobs)
    written, notes = [], {}
    v = view(paths, rep, "cgrid", exploratory)

    # ---- E1: tabela no formato do E1 e decisões pelo avaliador congelado
    e1 = pd.DataFrame([r for x, (kind, _, _) in zip(res, jobs, strict=True) if kind == "e1" for r in x])
    ref = pd.read_csv(fp.results_for("e1") / "e1_by_fold.csv", dtype={"fold": str})
    k = ["task", "variant", "level", "fold"]
    e1["fold"] = e1["fold"].astype(str)
    m = e1.merge(ref[k + ["macro_f1", "C"]], on=k, suffixes=("", "_a1"), validate="one_to_one")
    same = m["C"].astype(float).isin(a1_grid)
    v3_e1 = float((m.loc[same, "macro_f1"] - m.loc[same, "macro_f1_a1"]).abs().max()) if same.any() else 0.0
    written += write_table(e1, v.results_for("e1") / "e1_by_fold")
    w, h1 = evaluate_e1(v, params)
    written += w
    notes["e1"] = {"decisions": h1["decisions"], "v3_max_abs_diff_same_c": v3_e1,
                   "share_c_outside_a1_grid": float((~same).mean()),
                   "c_counts": m["C"].astype(float).value_counts().sort_index().to_dict(),
                   "convergence_warnings": int(e1["convergence_warnings"].sum())}
    cmp_e1 = m[k + ["C", "C_a1", "macro_f1", "macro_f1_a1"]]
    written += write_table(cmp_e1, v.results_for("e1") / "e1_vs_a1")

    # ---- E2: predições RG/LODO (B0, B1 do A1) e decisões H2/H3a pelo avaliador congelado
    e2r = [x for x, (kind, _, _) in zip(res, jobs, strict=True) if kind == "e2"]
    pred = pd.concat([x["pred"] for x in e2r], ignore_index=True)
    fits = pd.DataFrame([f for x in e2r for f in x["fits"]])
    a1p = pd.read_parquet(fp.processed / "predictions" / "e2.parquet")
    a1p = a1p[a1p["protocol"].isin(cg["e2_protocols"])]
    full = a1p[["scenario", "protocol", "fold", "rid", "score_B0", "score_B1"]].merge(
        pred, on=["protocol", "fold", "rid"], how="inner", validate="one_to_one")
    if len(full) != len(a1p):
        raise RuntimeError("grade estendida: itens diferentes do A1")
    a1sel = pd.read_csv(fp.results_for("e2", "main") / "e2_model_selection.csv", dtype={"fold": str})
    fits["fold"] = fits["fold"].astype(str)
    fm = fits.merge(a1sel[["protocol", "fold", "model", "C"]], on=["protocol", "fold", "model"], suffixes=("", "_a1"),
                    validate="one_to_one")
    chk = full.merge(a1p[["protocol", "fold", "rid", "score_F1", "score_B2", "score_B4"]], on=["protocol", "fold", "rid"],
                     suffixes=("", "_a1"), validate="one_to_one")
    v3_e2 = 0.0
    for (proto, fold, model), g in fm.groupby(["protocol", "fold", "model"]):
        if float(g["C"].iloc[0]) in a1_grid:
            sub = chk[(chk["protocol"] == proto) & (chk["fold"].astype(str) == fold)]
            v3_e2 = max(v3_e2, float((sub[f"score_{model}"] - sub[f"score_{model}_a1"]).abs().max()))
    written.append(write_parquet(full, v.processed / "predictions" / "e2.parquet"))
    written += write_table(fm, v.results_for("e2", "main") / "e2_model_selection")
    w, h2 = evaluate_e2(v, params, scenario="main")
    written += w
    notes["e2"] = {"decisions": h2["decisions"], "v3_max_abs_diff_same_c": v3_e2,
                   "share_c_outside_a1_grid": float((~fm["C"].astype(float).isin(a1_grid)).mean()),
                   "c_counts": {mm: g["C"].astype(float).value_counts().sort_index().to_dict()
                                for mm, g in fm.groupby("model")},
                   "convergence_warnings": int(fm["convergence_warnings"].sum())}
    out = a2_results(paths, rep, "cgrid", exploratory)
    md = ("# A2 / G1 — grade de C estendida (sensibilidade do A1)\n\n"
          f"Grade: {cg['c_grid']} (A1: {sorted(a1_grid)}).\n\n## E1 — C escolhido × A1\n\n" + to_markdown(cmp_e1)
          + "\n## E2 — C escolhido × A1\n\n" + to_markdown(fm) + f"\n## Resumo\n\n```\n{notes}\n```\n")
    rp = out / "cgrid_report.md"
    rp.write_text(md, encoding="utf-8", newline="\n")
    written.append(rp)
    written.append(write_json(notes, out / "cgrid_summary.json"))
    return written, notes
