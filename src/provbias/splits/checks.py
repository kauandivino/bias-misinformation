"""Invariantes dos splits. Qualquer violação interrompe o pipeline (falhar cedo).

Invariantes verificados:
  1. Nenhum rid aparece em mais de uma parte (train/val/test) dentro do mesmo (protocolo, fold).
  2. Em todo protocolo exceto R, nenhum cluster do teste aparece no treino ou na validação.
  3. LODO: teste contém só a fonte retida; treino/val não a contêm.
  4. LOPO: teste contém exatamente as fontes do grupo; treino/val nenhuma delas.
  5. WP: treino/val só da fonte A, teste só da fonte B.
  6. IF/T: tudo dentro da mesma fonte.
  7. Treino de todo fold contém as duas classes.
  8. R e RG: cada rid do corpus está no teste de exatamente um fold.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


class SplitInvariantError(AssertionError):
    pass


def _fail(msg: str) -> None:
    raise SplitInvariantError(msg)


def check_splits(splits: pd.DataFrame, df: pd.DataFrame, params: dict[str, Any]) -> None:
    m = splits.merge(df[["rid", "source", "label", "cluster_id"]], on="rid", how="left", validate="many_to_one")
    if m["source"].isna().any():
        _fail("splits contêm rid fora do corpus auditado")
    groups = params["splits"]["platform_groups"]
    for (proto, fold), g in m.groupby(["protocol", "fold"]):
        if g["rid"].duplicated().any():
            _fail(f"{proto}/{fold}: rid em mais de uma parte")
        test, fit = g[g["part"] == "test"], g[g["part"] != "test"]
        if proto != "R" and set(test["cluster_id"]) & set(fit["cluster_id"]):
            _fail(f"{proto}/{fold}: cluster compartilhado entre teste e treino/val (vazamento)")
        if set(fit.loc[fit["part"] == "train", "label"]) != {"fake", "true"}:
            _fail(f"{proto}/{fold}: treino sem as duas classes")
        ts, fs = set(test["source"]), set(fit["source"])
        if proto == "LODO" and (ts != {fold} or fold in fs):
            _fail(f"LODO/{fold}: fontes de teste {ts}, de treino {fs}")
        if proto == "LOPO" and (ts != set(groups[fold]) or fs & set(groups[fold])):
            _fail(f"LOPO/{fold}: fontes de teste {ts}, de treino {fs}")
        if proto == "WP":
            a, b = fold.split("->")
            if ts != {b} or fs != {a}:
                _fail(f"WP/{fold}: fontes de teste {ts}, de treino {fs}")
        if proto in {"IF", "T"} and len(ts | fs) != 1:
            _fail(f"{proto}/{fold}: mistura de fontes {ts | fs}")
    for proto in ("R", "RG"):
        t = m[(m["protocol"] == proto) & (m["part"] == "test")]
        if len(t) != len(df) or t["rid"].duplicated().any():
            _fail(f"{proto}: o teste dos folds não particiona o corpus ({len(t)} vs {len(df)})")


def leakage_report(splits: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Para cada (protocolo, fold): fração do teste cujo cluster também aparece no treino.

    Esperado: > 0 apenas em R (o split ingênuo) — é a medida do vazamento que a literatura ignora.
    """
    m = splits.merge(df[["rid", "cluster_id"]], on="rid", how="left")
    rows = []
    for (proto, fold), g in m.groupby(["protocol", "fold"]):
        test = g[g["part"] == "test"]
        train_clusters = set(g.loc[g["part"] == "train", "cluster_id"])
        leak = test["cluster_id"].isin(train_clusters)
        rows.append({"protocol": proto, "fold": fold, "n_test": len(test),
                     "test_items_with_cluster_in_train": int(leak.sum()),
                     "share": float(leak.mean()) if len(test) else 0.0})
    return pd.DataFrame(rows)
