"""Estágio ``splits``: gera todos os protocolos de avaliação a partir do corpus auditado.

Protocolos (pré-projeto §9.3):
  R     aleatório estratificado por rótulo, SEM agrupamento (como a literatura costuma fazer)
  RG    aleatório estratificado por fonte×rótulo, AGRUPADO por cluster de (quase-)duplicatas
  LODO  leave-one-dataset-out (teste = uma fonte)
  LOPO  leave-one-platform-out (teste = um grupo de gênero textual; ver params.splits.platform_groups)
  WP    within-platform cross-dataset (treino em A, teste em B, mesmo gênero)
  IF    intrafonte (treino e teste dentro da mesma fonte; agrupado)
  T     temporal intrafonte (teste = itens mais recentes; validação = fatia mais recente do treino)

Regras transversais:
  * validação SEMPRE retirada do conjunto de treino (nunca do teste) — seleção de modelo só ID;
  * "purga": em todo protocolo exceto R, itens de treino/validação cujo cluster aparece no teste
    são removidos (e contados), para impedir vazamento por quase-duplicatas entre fontes;
  * sementes derivadas por nome do protocolo (provbias.utils.seeds).
Saída longa: (protocol, fold, rid, part) com part ∈ {train, val, test}.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from provbias.config import get
from provbias.paths import Paths
from provbias.splits.checks import check_splits, leakage_report
from provbias.utils.hashing import sha256_file
from provbias.utils.io import write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

COLUMNS = ["protocol", "fold", "rid", "part"]


def _strata(df: pd.DataFrame) -> np.ndarray:
    return (df["source"].astype(str) + "|" + df["label"].astype(str)).to_numpy()


def _carve_val(pool: pd.DataFrame, val_fraction: float, seed: int, grouped: bool) -> tuple[pd.Index, pd.Index]:
    """Divide o pool de treino em (train, val). Agrupado por cluster quando ``grouped``."""
    n_splits = max(2, int(round(1 / val_fraction)))
    if grouped:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr, va = next(cv.split(pool, _strata(pool), groups=pool["cluster_id"].to_numpy()))
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr, va = next(cv.split(pool, pool["label"].to_numpy()))
    return pool.index[tr], pool.index[va]


def _emit(records: list, protocol: str, fold: str, df: pd.DataFrame, train: pd.Index, val: pd.Index,
          test: pd.Index) -> None:
    for part, idx in (("train", train), ("val", val), ("test", test)):
        records.extend((protocol, fold, rid, part) for rid in df.loc[idx, "rid"].tolist())


def _purge(df: pd.DataFrame, pool: pd.Index, test: pd.Index) -> tuple[pd.Index, int]:
    test_clusters = set(df.loc[test, "cluster_id"])
    leak = df.loc[pool, "cluster_id"].isin(test_clusters)
    return pool[~leak.to_numpy()], int(leak.sum())


def _holdout(records: list, purged: list, df: pd.DataFrame, protocol: str, fold: str, test_mask: pd.Series,
             pool_mask: pd.Series, val_fraction: float, seed: int) -> None:
    test = df.index[test_mask.to_numpy()]
    pool, n_purged = _purge(df, df.index[pool_mask.to_numpy()], test)
    train, val = _carve_val(df.loc[pool], val_fraction, seed, grouped=True)
    _emit(records, protocol, fold, df, train, val, test)
    purged.append({"protocol": protocol, "fold": fold, "purged_from_train_pool": n_purged})


def build_splits(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    master = int(params["seed"])
    sp = params["splits"]
    k, vf = int(sp["n_folds"]), float(sp["val_fraction"])
    df = df.reset_index(drop=True)
    records: list = []
    purged: list = []
    sources = sorted(df["source"].unique())

    # R — aleatório ingênuo (sem grupos): referência "como a literatura faz"
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=derive_seed(master, "splits", "R"))
    for f, (pool_pos, test_pos) in enumerate(cv.split(df, df["label"].to_numpy())):
        pool = df.loc[df.index[pool_pos]]
        train, val = _carve_val(pool, vf, derive_seed(master, "splits", "R", f, "val"), grouped=False)
        _emit(records, "R", f"{f}", df, train, val, df.index[test_pos])

    # RG — aleatório agrupado por cluster, estratificado por fonte×rótulo
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=derive_seed(master, "splits", "RG"))
    for f, (pool_pos, test_pos) in enumerate(cv.split(df, _strata(df), groups=df["cluster_id"].to_numpy())):
        test = df.index[test_pos]
        pool, n_p = _purge(df, df.index[pool_pos], test)  # deve ser 0 (sanidade)
        train, val = _carve_val(df.loc[pool], vf, derive_seed(master, "splits", "RG", f, "val"), grouped=True)
        _emit(records, "RG", f"{f}", df, train, val, test)
        purged.append({"protocol": "RG", "fold": f"{f}", "purged_from_train_pool": n_p})

    # LODO
    for s in sources:
        _holdout(records, purged, df, "LODO", s, df["source"] == s, df["source"] != s, vf,
                 derive_seed(master, "splits", "LODO", s))

    # LOPO
    for g, members in sp["platform_groups"].items():
        test_mask = df["source"].isin(members)
        _holdout(records, purged, df, "LOPO", g, test_mask, ~test_mask, vf, derive_seed(master, "splits", "LOPO", g))

    # WP — treino em A, teste em B
    for a, b in sp["within_platform_pairs"]:
        _holdout(records, purged, df, "WP", f"{a}->{b}", df["source"] == b, df["source"] == a, vf,
                 derive_seed(master, "splits", "WP", a, b))

    # IF — intrafonte agrupado
    min_c = int(sp["min_per_class_intrasource"])
    for s in sources:
        sub = df[df["source"] == s]
        counts = sub["label"].value_counts()
        if counts.reindex(["fake", "true"], fill_value=0).min() < min_c:
            log.info("IF: %s sem itens suficientes por classe (%s) — omitida", s, counts.to_dict())
            continue
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=derive_seed(master, "splits", "IF", s))
        for f, (pool_pos, test_pos) in enumerate(cv.split(sub, sub["label"].to_numpy(),
                                                          groups=sub["cluster_id"].to_numpy())):
            test = sub.index[test_pos]
            pool, n_p = _purge(df, sub.index[pool_pos], test)
            train, val = _carve_val(df.loc[pool], vf, derive_seed(master, "splits", "IF", s, f, "val"), grouped=True)
            _emit(records, "IF", f"{s}/{f}", df, train, val, test)
            purged.append({"protocol": "IF", "fold": f"{s}/{f}", "purged_from_train_pool": n_p})

    # T — temporal intrafonte; validação = fatia mais recente do pool de treino
    tq = float(sp["temporal"]["test_quantile"])
    for s in sp["temporal"]["sources"]:
        sub = df[df["source"] == s]
        dates = pd.to_datetime(sub["date"], errors="coerce")
        cov = float(dates.notna().mean())
        if cov < float(sp["temporal"]["min_date_coverage"]):
            log.info("T: %s com cobertura de datas %.2f — omitida", s, cov)
            continue
        sub, dates = sub[dates.notna()], dates[dates.notna()]
        cutoff = dates.quantile(tq)
        test = sub.index[(dates >= cutoff).to_numpy()]
        pool_idx, n_p = _purge(df, sub.index[(dates < cutoff).to_numpy()], test)
        pool_dates = dates.loc[pool_idx]
        vcut = pool_dates.quantile(1 - vf)
        val = pool_idx[(pool_dates >= vcut).to_numpy()]
        train, _ = _purge(df, pool_idx[(pool_dates < vcut).to_numpy()], val)  # treino ∩ val sem clusters
        _emit(records, "T", s, df, train, val, test)
        purged.append({"protocol": "T", "fold": s, "purged_from_train_pool": n_p,
                       "cutoff_test": cutoff.date().isoformat(), "cutoff_val": vcut.date().isoformat()})

    splits = pd.DataFrame(records, columns=COLUMNS)
    return splits, pd.DataFrame(purged)


def summary_table(splits: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    m = splits.merge(df[["rid", "source", "label"]], on="rid", how="left")
    g = m.groupby(["protocol", "fold", "part"])
    t = g.agg(n=("rid", "size"), n_fake=("label", lambda s: int((s == "fake").sum())),
              sources=("source", lambda s: ",".join(sorted(set(s))))).reset_index()
    t["n_true"] = t["n"] - t["n_fake"]
    t["pct_fake"] = (100 * t["n_fake"] / t["n"]).round(1)
    order = {"R": 0, "RG": 1, "LODO": 2, "LOPO": 3, "WP": 4, "IF": 5, "T": 6}
    part_order = {"train": 0, "val": 1, "test": 2}
    t = t.sort_values(["protocol", "fold", "part"],
                      key=lambda c: c.map(order) if c.name == "protocol" else (c.map(part_order) if c.name == "part" else c))
    return t[["protocol", "fold", "part", "n", "n_fake", "n_true", "pct_fake", "sources"]]


def run_splits(paths: Paths, params: dict[str, Any]) -> tuple[list, dict]:
    corpus = pd.read_parquet(paths.corpus)
    df = corpus.loc[corpus["keep"], ["rid", "source", "label", "cluster_id", "date"]].reset_index(drop=True)
    splits, purged = build_splits(df, params)
    check_splits(splits, df, params)  # levanta erro se qualquer invariante falhar
    write_parquet(splits, paths.splits)
    out = paths.results_for("e0", "splits")
    written = [paths.splits]
    written += write_table(summary_table(splits, df), out / "splits_summary", floatfmt=".1f")
    written += write_table(leakage_report(splits, df), out / "splits_leakage")
    written += write_table(purged, out / "splits_purge")
    notes = {"splits_sha256": sha256_file(paths.splits), "n_rows": len(splits),
             "protocols": sorted(splits["protocol"].unique()),
             "folds_per_protocol": splits.groupby("protocol")["fold"].nunique().to_dict(),
             "seed": get(params, "seed")}
    log.info("Splits: %d linhas, protocolos %s", len(splits), notes["folds_per_protocol"])
    return written, notes
