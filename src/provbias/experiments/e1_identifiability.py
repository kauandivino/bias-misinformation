"""Estudo E1 — identificabilidade da proveniência (SP1/H1; pré-registro §3).

Pergunta: só a partir do texto, um classificador recupera a proveniência? Quanto disso sobrevive à
escada de normalização (``ladder``)? E dentro de cada rótulo (separando proveniência de veracidade)?

Tarefas (alvo -> variantes x níveis), conforme ``params.e1.tasks``:
  prov5  5 classes de proveniência (MuMiN-PT e Selau fundidos em "claims": E0-F5 mostrou que 84% do
         MuMiN-PT está literalmente no Selau, então distingui-los por texto é mal posto) — principal
  src6   6 fontes (secundária)
  pair:A|B  pares do mesmo gênero textual
Protocolo RG (5 folds agrupados). TF-IDF (palavras 1–2 + caracteres 2–5) + LinearSVC, C escolhido
por macro-F1 na validação. Métrica: macro-F1 multiclasse no teste.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from provbias.experiments.common import iter_folds, load_inputs, results_dir
from provbias.experiments.ladder import apply_level
from provbias.models.linear import fit_grid, vectorize
from provbias.paths import Paths
from provbias.utils.io import write_json, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

DEFAULTS: dict[str, Any] = {
    "protocol": "RG", "window_tokens": 12, "features": "word12+char25", "estimator": "svm",
    "c_grid": [0.1, 0.3, 1.0],
    "class_map": {"mumin_pt": "claims", "selau_pfn": "claims"},
    "tasks": [
        {"task": "prov5", "variant": "all", "levels": ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]},
        {"task": "prov5", "variant": "fake_only", "levels": ["L0", "L4"]},
        {"task": "prov5", "variant": "true_only", "levels": ["L0", "L4"]},
        {"task": "src6", "variant": "all", "levels": ["L0", "L4"]},
        {"task": "pair:covid19br|fakewhatsapp_br", "variant": "all", "levels": ["L0", "L4", "L5"]},
        {"task": "pair:mumin_pt|selau_pfn", "variant": "all", "levels": ["L0", "L4"]},
    ],
}


def _target_frame(df: pd.DataFrame, task: str, variant: str, class_map: dict[str, str]) -> pd.DataFrame:
    if variant == "fake_only":
        df = df[df["label"] == "fake"]
    elif variant == "true_only":
        df = df[df["label"] == "true"]
    if task == "prov5":
        return df.assign(target=df["source"].map(lambda s: class_map.get(s, s)))
    if task == "src6":
        return df.assign(target=df["source"])
    if task.startswith("pair:"):
        a, b = task.removeprefix("pair:").split("|")
        d = df[df["source"].isin([a, b])]
        return d.assign(target=d["source"])
    raise ValueError(task)


def run_e1(paths: Paths, params: dict[str, Any], exploratory: bool = False) -> tuple[list, dict]:
    cfg = {**DEFAULTS, **params.get("e1", {})}
    master = int(params["seed"])
    corpus, splits = load_inputs(paths)
    out = results_dir(paths, "e1", exploratory)
    levels = sorted({lvl for t in cfg["tasks"] for lvl in t["levels"]}, key=lambda s: int(s[1:]))
    rows, coverage, confs = [], [], {}
    for level in levels:
        texts = apply_level(corpus["text"], level, w=int(cfg["window_tokens"]), seed=derive_seed(master, "e1", level))
        d = corpus.assign(text=texts)
        d = d[d["text"].notna()]
        coverage.append({"level": level, "n_items": len(d), "share_of_corpus": len(d) / len(corpus),
                         **{f"n@{s}": int((d["source"] == s).sum()) for s in sorted(corpus["source"].unique())}})
        level_tasks = [t for t in cfg["tasks"] if level in t["levels"]]
        for fold, tr, va, te in iter_folds(d, splits, cfg["protocol"]):
            # TF-IDF ajustado UMA vez por (nível, fold) no treino inteiro do fold (não supervisionado,
            # sem informação de teste) e reutilizado por todas as tarefas/variantes.
            x_tr, x_va, x_te = vectorize(cfg["features"], tr["text"], va["text"], te["text"])
            pos = {name: pd.Series(np.arange(len(fr)), index=fr.index) for name, fr in
                   (("tr", tr), ("va", va), ("te", te))}
            for t in level_tasks:
                trv, vav, tev = (_target_frame(x, t["task"], t["variant"], cfg["class_map"]) for x in (tr, va, te))
                if trv["target"].nunique() < 2 or tev.empty:
                    continue
                xs = [m[pos[k].loc[fr.index].to_numpy()] for m, k, fr in
                      ((x_tr, "tr", trv), (x_va, "va", vav), (x_te, "te", tev))]
                clf, best_c, _ = fit_grid(xs[0], trv["target"].to_numpy(), xs[1], vav["target"].to_numpy(),
                                          cfg["estimator"], tuple(cfg["c_grid"]),
                                          derive_seed(master, "e1", level, fold, t["task"], t["variant"]))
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
                    "C": best_c,
                    **{f"f1@{c}": float(f1_score(truth == c, pred == c, zero_division=0)) for c in labels},
                })
                if t["variant"] == "all" and t["task"] in {"prov5", "src6"}:
                    key = f"{t['task']}@{level}"
                    cm = confusion_matrix(truth, pred, labels=labels)
                    confs[key] = {"labels": labels, "matrix": (np.asarray(confs.get(key, {}).get("matrix", 0)) + cm).tolist()}
            log.info("E1 %s fold %s concluído", level, fold)
    by_fold = pd.DataFrame(rows)
    agg = (by_fold.groupby(["task", "variant", "level"])
           .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                macro_f1_min=("macro_f1", "min"), macro_f1_max=("macro_f1", "max"),
                accuracy_mean=("accuracy", "mean"), k=("k", "first"), chance_uniform=("chance_uniform", "first"),
                majority_share=("majority_share", "mean"), n_test_total=("n_test", "sum"),
                folds=("fold", "nunique"))
           .reset_index())
    mode = "exploratory" if exploratory else "confirmatory"
    written = []
    written += write_table(by_fold, out / "e1_by_fold")
    written += write_table(agg, out / "e1_summary")
    written += write_table(pd.DataFrame(coverage), out / "e1_coverage")
    written.append(write_json({"mode": mode, "config": cfg, "confusion_matrices": confs}, out / "e1_details.json"))
    return written, {"mode": mode, "n_rows": len(by_fold)}
