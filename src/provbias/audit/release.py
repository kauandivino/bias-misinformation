"""Estágio ``reconcile``: auditoria direta do FakenewsBR PUBLICADO (Hugging Face, revisão fixada).

Confirma/refuta no arquivo publicado o que a reconstrução (E0) inferiu:
  1. composição por ``dataset_name`` × rótulo (dupla ingestão raw + processado?);
  2. vazamento de rótulo nos metadados (valores de ``dataset_name``/``source_type``/
     ``source_description`` puros em rótulo; preditor "majoritário por valor de metadado");
  3. duplicatas exatas (texto normalizado) — dentro e entre ``dataset_name``, e conflitos de rótulo;
  4. vazamento de um split aleatório ingênuo (5 folds estratificados por rótulo, como a literatura);
  5. metatexto de checagem nas falsas do LLM4BR;
  6. cobertura cruzada: linhas do publicado presentes no corpus auditado (por texto normalizado).
Tudo descritivo (contagens); nenhum modelo de texto é treinado.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from provbias.paths import Paths
from provbias.text.lexicons import count_matches
from provbias.text.normalize import dedup_normalize
from provbias.utils.io import write_json, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

# dataset_name do publicado -> id canônico da fonte primária (e versão)
NAME_MAP = {
    "Fake.br": ("fakebr", "processed"), "Fake.br_raw": ("fakebr", "raw"),
    "COVID19.BR": ("covid19br", "processed"), "COVID19.BR_raw": ("covid19br", "raw"),
    "MuMiN-PT": ("mumin_pt", "processed"), "MuMiN-PT_raw": ("mumin_pt", "raw"),
    "FakeWhatsApp.BR_2018": ("fakewhatsapp_br", "single"), "LLM4BR_300": ("llm4br300", "single"),
    "fakes": ("selau_pfn", "fakes.csv"), "true": ("selau_pfn", "true.csv"),
}
META_COLS = ("dataset_name", "source_type", "source_description")


def _release_path(paths: Paths, sources: dict) -> Any:
    return paths.raw / sources["fakenewsbr_release"]["files"][0]["dest"]


def metadata_leakage(df: pd.DataFrame) -> pd.DataFrame:
    y = (df["label"] == "fake").astype(int).to_numpy()
    rows = []
    for col in META_COLS:
        vals = df[col].astype(str)
        purity = df.groupby(vals)["label"].nunique()
        pure_vals = purity[purity == 1].index
        maj = df.groupby(vals)["label"].agg(lambda s: s.value_counts().idxmax())
        pred = (vals.map(maj) == "fake").astype(int).to_numpy()
        rows.append({
            "column": col, "n_values": int(vals.nunique()),
            "rows_with_label_pure_value": int(vals.isin(pure_vals).sum()),
            "share_rows_label_pure": float(vals.isin(pure_vals).mean()),
            "majority_by_value_accuracy": float((pred == y).mean()),
            "majority_by_value_macro_f1": float(f1_score(y, pred, average="macro")),
        })
    always = np.ones_like(y)
    rows.append({"column": "(referência) sempre 'fake'", "n_values": 1, "rows_with_label_pure_value": 0,
                 "share_rows_label_pure": 0.0, "majority_by_value_accuracy": float(y.mean()),
                 "majority_by_value_macro_f1": float(f1_score(y, always, average="macro"))})
    return pd.DataFrame(rows)


def duplicate_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    g = df.groupby("norm")
    size = g["rid"].transform("size")
    n_names = g["dataset_name"].transform("nunique")
    n_labels = g["label"].transform("nunique")
    nonempty = df["norm"] != ""
    redundant = df.duplicated("norm", keep="first") & nonempty
    by_name = df.assign(redundant=redundant, in_dup_group=(size > 1) & nonempty,
                        cross_name=(n_names > 1) & nonempty, conflict=(n_labels > 1) & nonempty)
    t1 = by_name.groupby("dataset_name").agg(
        rows=("rid", "size"), rows_in_exact_dup_groups=("in_dup_group", "sum"),
        rows_sharing_text_with_other_dataset_name=("cross_name", "sum"),
        rows_in_label_conflict_groups=("conflict", "sum")).reset_index()
    # pares de dataset_name que compartilham textos (ex.: Fake.br x Fake.br_raw)
    multi = df[nonempty & (n_names > 1)].groupby("norm")["dataset_name"].agg(lambda s: tuple(sorted(set(s))))
    pair_counts: dict[tuple[str, str], int] = {}
    for names in multi:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair_counts[(names[i], names[j])] = pair_counts.get((names[i], names[j]), 0) + 1
    t2 = pd.DataFrame([{"dataset_name_a": a, "dataset_name_b": b, "shared_texts": n}
                       for (a, b), n in sorted(pair_counts.items(), key=lambda kv: -kv[1])])
    summary = {"rows": len(df), "redundant_rows_exact": int(redundant.sum()),
               "share_redundant_rows": float(redundant.mean()),
               "rows_in_label_conflict_groups": int(((n_labels > 1) & nonempty).sum())}
    return t1, t2, summary


def naive_split_leakage(df: pd.DataFrame, seed: int, n_folds: int = 5) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []
    norm = df["norm"].to_numpy()
    for f, (tr, te) in enumerate(cv.split(df, df["label"])):
        train_texts = set(norm[tr])
        leak = np.array([t in train_texts and t != "" for t in norm[te]])
        te_names = df["dataset_name"].to_numpy()[te]
        row = {"fold": f, "n_test": len(te), "test_rows_with_exact_copy_in_train": int(leak.sum()),
               "share": float(leak.mean())}
        for name in ("Fake.br", "Fake.br_raw", "MuMiN-PT", "MuMiN-PT_raw"):
            m = te_names == name
            row[f"share@{name}"] = float(leak[m].mean()) if m.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def reconcile_release(paths: Paths, sources: dict, params: dict) -> tuple[list, dict]:
    out = paths.results_for("e0", "release")
    rel = pd.read_csv(_release_path(paths, sources), low_memory=False)
    rel["norm"] = rel["text"].map(dedup_normalize)
    written: list = []
    notes: dict[str, Any] = {"rows": len(rel), "columns": list(rel.columns[:-1])}

    comp = pd.crosstab(rel["dataset_name"], rel["label"]).reset_index()
    comp["source"] = comp["dataset_name"].map(lambda n: NAME_MAP.get(n, ("?", "?"))[0])
    comp["version"] = comp["dataset_name"].map(lambda n: NAME_MAP.get(n, ("?", "?"))[1])
    written += write_table(comp, out / "release_composition")
    meta = rel.groupby(list(META_COLS) + ["label"]).size().rename("n").reset_index()
    written += write_table(meta, out / "release_metadata_values")
    written += write_table(metadata_leakage(rel), out / "release_metadata_leakage")

    t1, t2, dsum = duplicate_tables(rel)
    written += write_table(t1, out / "release_duplicates_by_dataset_name")
    written += write_table(t2, out / "release_duplicates_shared_pairs")
    notes["duplicates"] = dsum

    seed = derive_seed(int(params["seed"]), "reconcile", "naive_split")
    leak = naive_split_leakage(rel, seed)
    written += write_table(leak, out / "release_naive_split_leakage")
    notes["naive_split_leakage_mean"] = float(leak["share"].mean())

    llm = rel[rel["dataset_name"] == "LLM4BR_300"]
    lex = llm.groupby("label")["text"].agg(
        n="size", share_factcheck_verdict=lambda s: float(np.mean([count_matches(t, "factcheck_verdict") > 0 for t in s])),
        share_factcheck_framing=lambda s: float(np.mean([count_matches(t, "factcheck_framing") > 0 for t in s])),
        median_chars=lambda s: float(s.str.len().median())).reset_index()
    written += write_table(lex, out / "release_llm4br_metatext")

    corpus = pd.read_parquet(paths.corpus, columns=["rid", "source", "label", "text", "keep"])
    kept_norm = set(corpus.loc[corpus["keep"], "text"].map(dedup_normalize))
    rel["in_audited_corpus"] = rel["norm"].isin(kept_norm)
    cov = rel.groupby("dataset_name")["in_audited_corpus"].agg(["size", "sum", "mean"]).reset_index()
    cov.columns = ["dataset_name", "rows", "rows_with_text_in_audited_corpus", "share"]
    written += write_table(cov, out / "release_coverage_by_audited_corpus")

    written.append(write_json({"notes": notes}, out / "release_summary.json"))
    log.info("Reconciliação: %d linhas; redundantes exatas = %d (%.1f%%); vazamento split ingênuo = %.1f%%",
             len(rel), dsum["redundant_rows_exact"], 100 * dsum["share_redundant_rows"],
             100 * notes["naive_split_leakage_mean"])
    return written, notes
