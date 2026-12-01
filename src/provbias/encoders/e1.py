"""E1 na família de embeddings congelados (adendo A1): identificabilidade da proveniência.

Espelha ``provbias.experiments.e1_identifiability.run_e1`` trocando só a representação:
- mesmos itens por nível (verificado contra a cobertura do E1 com TF-IDF, quando disponível);
- mesmo protocolo (RG), mesmos folds, mesmas tarefas/variantes (``_target_frame`` reutilizado);
- mesmo estimador (LinearSVC balanceado) e mesma semente por (nível, fold, tarefa, variante);
- padronização ajustada UMA vez por (nível, fold) no treino inteiro do fold (análogo ao TF-IDF,
  ajustado uma vez por fold) e reutilizada por todas as tarefas;
- grade de C própria da representação (pré-registrada no A1).
Saídas no MESMO formato (``e1_by_fold``, ``e1_summary``, ``e1_coverage``, ``e1_details.json``), para que
o avaliador congelado de hipóteses seja aplicado sem alteração.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from provbias.encoders.common import FamilyPaths
from provbias.encoders.embed import EmbeddingStore
from provbias.experiments.common import iter_folds, load_inputs, results_dir
from provbias.experiments.e1_identifiability import _target_frame
from provbias.models.linear import fit_grid
from provbias.paths import Paths
from provbias.utils.io import write_json, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)


def check_coverage_matches_tfidf(paths: Paths, coverage: pd.DataFrame) -> dict[str, Any]:
    """Os itens de cada nível devem ser EXATAMENTE os do E1 com TF-IDF (comparação pareada)."""
    ref = paths.results_for("e1") / "e1_coverage.csv"
    if not ref.exists():
        return {"checked": False}
    r = pd.read_csv(ref).set_index("level")["n_items"]
    mism = {lv: (int(n), int(r[lv])) for lv, n in coverage.set_index("level")["n_items"].items()
            if lv in r.index and int(n) != int(r[lv])}
    if mism:
        raise RuntimeError(f"Cobertura difere do E1 com TF-IDF (nível: família, tfidf): {mism}")
    return {"checked": True, "levels": sorted(set(coverage["level"]) & set(r.index))}


def run_e1_family(paths: Paths, params: dict[str, Any], exploratory: bool = False) -> tuple[list, dict]:
    a1 = params["a1"]
    rep, cfg = a1["representation"], a1["e1"]
    master = int(params["seed"])
    fp = FamilyPaths(paths.root, rep=rep)
    store = EmbeddingStore(paths, rep)
    corpus, splits = load_inputs(paths)
    out = results_dir(fp, "e1", exploratory)
    levels = sorted({lvl for t in cfg["tasks"] for lvl in t["levels"]}, key=lambda s: int(s[1:]))
    rows, coverage, confs = [], [], {}
    for level in levels:
        d = corpus[corpus.index.isin(store.available(level))]
        coverage.append({"level": level, "n_items": len(d), "share_of_corpus": len(d) / len(corpus),
                         **{f"n@{s}": int((d["source"] == s).sum()) for s in sorted(corpus["source"].unique())}})
        level_tasks = [t for t in cfg["tasks"] if level in t["levels"]]
        for fold, tr, va, te in iter_folds(d, splits, cfg["protocol"]):
            sc = StandardScaler().fit(store.rows(level, tr["rid"].to_numpy()))
            x_tr, x_va, x_te = (sc.transform(store.rows(level, f["rid"].to_numpy())) for f in (tr, va, te))
            pos = {name: pd.Series(np.arange(len(fr)), index=fr.index) for name, fr in
                   (("tr", tr), ("va", va), ("te", te))}
            for t in level_tasks:
                trv, vav, tev = (_target_frame(x, t["task"], t["variant"], cfg["class_map"]) for x in (tr, va, te))
                if trv["target"].nunique() < 2 or tev.empty:
                    continue
                xs = [m[pos[k].loc[fr.index].to_numpy()] for m, k, fr in
                      ((x_tr, "tr", trv), (x_va, "va", vav), (x_te, "te", tev))]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    clf, best_c, _ = fit_grid(xs[0], trv["target"].to_numpy(), xs[1], vav["target"].to_numpy(),
                                              cfg["estimator"], tuple(cfg["c_grid"]),
                                              derive_seed(master, "e1", level, fold, t["task"], t["variant"]))
                n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
                pred = clf.predict(xs[2])
                labels = sorted(trv["target"].unique())
                truth = tev["target"].to_numpy()
                rows.append({
                    "level": level, "fold": fold, "task": t["task"], "variant": t["variant"],
                    "n_train": len(trv), "n_test": len(tev), "k": len(labels),
                    "macro_f1": float(f1_score(truth, pred, average="macro", labels=labels, zero_division=0)),
                    "accuracy": float((pred == truth).mean()),
                    "chance_uniform": 1 / len(labels),
                    "majority_share": float(pd.Series(truth).value_counts(normalize=True).max()),
                    "C": best_c, "convergence_warnings": n_conv,
                    **{f"f1@{c}": float(f1_score(truth == c, pred == c, zero_division=0)) for c in labels},
                })
                if t["variant"] == "all" and t["task"] in {"prov5", "src6"}:
                    key = f"{t['task']}@{level}"
                    cm = confusion_matrix(truth, pred, labels=labels)
                    confs[key] = {"labels": labels, "matrix": (np.asarray(confs.get(key, {}).get("matrix", 0)) + cm).tolist()}
            log.info("E1[%s] %s fold %s concluído", rep, level, fold)
    by_fold = pd.DataFrame(rows)
    agg = (by_fold.groupby(["task", "variant", "level"])
           .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                macro_f1_min=("macro_f1", "min"), macro_f1_max=("macro_f1", "max"),
                accuracy_mean=("accuracy", "mean"), k=("k", "first"), chance_uniform=("chance_uniform", "first"),
                majority_share=("majority_share", "mean"), n_test_total=("n_test", "sum"),
                folds=("fold", "nunique"), convergence_warnings=("convergence_warnings", "sum"))
           .reset_index())
    cov = pd.DataFrame(coverage)
    cov_check = check_coverage_matches_tfidf(paths, cov)
    mode = "exploratory" if exploratory else "confirmatory"
    written = []
    written += write_table(by_fold, out / "e1_by_fold")
    written += write_table(agg, out / "e1_summary")
    written += write_table(cov, out / "e1_coverage")
    written.append(write_json({"mode": mode, "representation": rep, "config": cfg, "coverage_check": cov_check,
                               "confusion_matrices": confs}, out / "e1_details.json"))
    return written, {"mode": mode, "representation": rep, "n_rows": len(by_fold),
                     "convergence_warnings": int(by_fold["convergence_warnings"].sum())}
