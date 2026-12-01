"""Verificações de consistência do adendo A1 (preregistro_A1 §2.2) — não testam hipóteses.

1. Pareamento: para cada cenário, as predições da família e do TF-IDF cobrem exatamente as mesmas
   chaves (protocolo, fold, rid).
2. Baselines independentes da representação (B0, B1, B3): escores idênticos aos do TF-IDF.
3. Mesmas reamostras de bootstrap: para B0, B1 e B3, as métricas por fold E os limites dos IC são
   idênticos aos do TF-IDF (se as sementes ou os pesos W diferissem, os IC difeririam).
4. Diagnósticos dos estimadores: avisos de não convergência e C escolhido (E1 e E2).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from provbias.encoders.common import FamilyPaths
from provbias.experiments.common import e2_out_dir
from provbias.paths import Paths
from provbias.utils.io import to_markdown, write_json, write_table

INDEPENDENT = ("B0", "B1", "B3")
KEYS = ["protocol", "fold", "rid"]
METRIC_COLS = ["n", "macro_f1", "auroc", "macro_f1_ci_low", "macro_f1_ci_high", "auroc_ci_low", "auroc_ci_high"]


def _pred_path(processed, scenario: str):
    return processed / "predictions" / ("e2.parquet" if scenario == "main" else f"e2_{scenario}.parquet")


def check_scenario(paths: Paths, fp: FamilyPaths, scenario: str) -> dict[str, Any]:
    t = pd.read_parquet(_pred_path(paths.processed, scenario))
    e = pd.read_parquet(_pred_path(fp.processed, scenario))
    t["fold"], e["fold"] = t["fold"].astype(str), e["fold"].astype(str)
    kt, ke = set(map(tuple, t[KEYS].to_numpy())), set(map(tuple, e[KEYS].to_numpy()))
    m = t.merge(e, on=KEYS, suffixes=("_t", "_e"), validate="one_to_one")
    row: dict[str, Any] = {"scenario": scenario, "n_pred_tfidf": len(t), "n_pred_emb": len(e),
                           "same_keys": kt == ke}
    models = [b for b in INDEPENDENT if f"score_{b}" in t and f"score_{b}" in e]
    for b in models:
        row[f"max_abs_diff_{b}"] = float(np.nanmax(np.abs(m[f"score_{b}_t"] - m[f"score_{b}_e"])))
    mt = pd.read_csv(e2_out_dir(paths, False, scenario) / "e2_metrics_by_fold.csv", dtype={"fold": str})
    me = pd.read_csv(e2_out_dir(fp, False, scenario) / "e2_metrics_by_fold.csv", dtype={"fold": str})
    k = ["protocol", "fold", "model"]
    mm = mt[mt["model"].isin(models)][k + METRIC_COLS].merge(
        me[me["model"].isin(models)][k + METRIC_COLS], on=k, suffixes=("_t", "_e"), validate="one_to_one")
    row["n_metric_rows_compared"] = len(mm)
    row["max_abs_diff_metrics_and_ci"] = float(max(np.nanmax(np.abs(mm[f"{c}_t"] - mm[f"{c}_e"]))
                                                   for c in METRIC_COLS))
    row["ok"] = bool(row["same_keys"] and len(m) == len(t) == len(e)
                     and all(row[f"max_abs_diff_{b}"] == 0 for b in models)
                     and row["max_abs_diff_metrics_and_ci"] == 0)
    return row


def estimator_diagnostics(fp: FamilyPaths, scenarios: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    e1 = pd.read_csv(fp.results_for("e1") / "e1_by_fold.csv", dtype={"fold": str})
    d1 = (e1.groupby(["level", "task", "variant"])
          .agg(fits=("fold", "size"), folds_with_warning=("convergence_warnings", lambda s: int((s > 0).sum())),
               warnings=("convergence_warnings", "sum"),
               c_selected=("C", lambda s: ", ".join(f"{c:g}×{n}" for c, n in s.value_counts().sort_index().items())))
          .reset_index().assign(study="E1"))
    frames = []
    for sc in scenarios:
        p = e2_out_dir(fp, False, sc) / "e2_model_selection.csv"
        frames.append(pd.read_csv(p, dtype={"fold": str}))
    sel = pd.concat(frames, ignore_index=True)
    sel = sel[sel["C"].notna()]
    d2 = (sel.groupby(["scenario", "model"])
          .agg(fits=("fold", "size"), folds_with_warning=("convergence_warnings", lambda s: int((s > 0).sum())),
               warnings=("convergence_warnings", "sum"),
               c_selected=("C", lambda s: ", ".join(f"{c:g}×{n}" for c, n in s.value_counts().sort_index().items())))
          .reset_index().assign(study="E2"))
    return d1, d2


def run_consistency(paths: Paths, params: dict[str, Any]) -> tuple[list, dict]:
    a1 = params["a1"]
    fp = FamilyPaths(paths.root, rep=a1["representation"])
    scenarios = ["main", *a1["e2"]["scenarios"]]
    checks = pd.DataFrame([check_scenario(paths, fp, s) for s in scenarios])
    d1, d2 = estimator_diagnostics(fp, scenarios)
    out = fp.results_for("consistency")
    written = write_table(checks, out / "consistency_e2")
    written += write_table(d1, out / "diagnostics_e1")
    written += write_table(d2, out / "diagnostics_e2")
    ok = bool(checks["ok"].all())
    md = ("# Consistência do adendo A1 (TF-IDF × família)\n\n"
          f"Todas as verificações: **{'OK' if ok else 'FALHOU'}**.\n\n## E2: pareamento e baselines\n\n"
          + to_markdown(checks) + "\n## Diagnósticos — E1\n\n" + to_markdown(d1)
          + "\n## Diagnósticos — E2\n\n" + to_markdown(d2))
    rp = out / "consistency_report.md"
    rp.write_text(md, encoding="utf-8", newline="\n")
    written.append(rp)
    written.append(write_json({"ok": ok}, out / "consistency_summary.json"))
    if not ok:
        raise RuntimeError("verificação de consistência do A1 falhou; ver consistency_e2")
    return written, {"ok": ok}
