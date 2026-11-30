"""Estágio ``build``: integra as fontes no esquema canônico (SEM limpeza ou deduplicação).

Saídas:
  data/interim/corpus_raw.parquet   — todas as instâncias, ordem determinística (source, orig_order)
  results/e0/build_counts.{csv,md}  — contagens por fonte x rótulo
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from provbias.config import get
from provbias.data import sources as S
from provbias.data.schema import conform
from provbias.paths import Paths
from provbias.utils.io import write_parquet, write_table
from provbias.utils.logging import get_logger

log = get_logger(__name__)

SOURCE_ORDER = ["fakebr", "covid19br", "fakewhatsapp_br", "mumin_pt", "llm4br300", "selau_pfn"]


def build_corpus(paths: Paths, params: dict[str, Any], sources: dict[str, Any],
                 notes: dict[str, Any] | None = None) -> pd.DataFrame:
    notes = notes if notes is not None else {}
    frames = [
        S.load_fakebr(paths, sources, get(params, "build.fakebr_text_version")),
        S.load_covid19br(paths, sources),
        S.load_fakewhatsapp(paths, sources),
        S.load_mumin_pt(paths, sources),
        S.load_llm4br(paths, sources, get(params, "build.llm4br_text_field")),
        S.load_selau(paths, sources, get(params, "build.pt_pt_publishers")),
    ]
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype("string")
    null_mask = df["text"].isna()
    notes["dropped_null_text"] = df.loc[null_mask, "rid"].tolist()
    if null_mask.any():
        log.warning("%d itens com texto nulo na fonte descartados no build: %s",
                    int(null_mask.sum()), notes["dropped_null_text"])
        df = df[~null_mask]
    df["_src_rank"] = df["source"].map({s: i for i, s in enumerate(SOURCE_ORDER)})
    df = df.sort_values(["_src_rank", "orig_order"], kind="mergesort").drop(columns="_src_rank")
    df = conform(df.reset_index(drop=True))
    return df


def counts_table(df: pd.DataFrame) -> pd.DataFrame:
    t = df.pivot_table(index="source", columns="label", values="rid", aggfunc="count", fill_value=0)
    t = t.reindex(index=[s for s in SOURCE_ORDER if s in t.index], columns=["fake", "true"], fill_value=0)
    t["total"] = t.sum(axis=1)
    t["pct_fake"] = (100 * t["fake"] / t["total"]).round(2)
    t.loc["TOTAL"] = [t["fake"].sum(), t["true"].sum(), t["total"].sum(),
                      round(100 * t["fake"].sum() / t["total"].sum(), 2)]
    return t.reset_index()


def run_build(paths: Paths, params: dict[str, Any], sources: dict[str, Any]) -> tuple[list, dict]:
    notes: dict[str, Any] = {}
    df = build_corpus(paths, params, sources, notes)
    write_parquet(df, paths.corpus_raw)
    out = paths.results_for("e0", "build")
    written = [paths.corpus_raw]
    written += write_table(counts_table(df), out / "build_counts", floatfmt=".2f")
    notes["n_rows"] = len(df)
    log.info("corpus_raw: %d linhas", len(df))
    return written, notes
