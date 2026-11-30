"""Estágio ``audit`` (Estudo 0): orquestra a auditoria e grava o corpus auditado.

Entradas : data/interim/corpus_raw.parquet (+ arquivos brutos, para a reconciliação)
Saídas   : data/processed/corpus.parquet — TODAS as linhas, com flags, ``cluster_id``, ``keep`` e
           ``drop_reason`` (as políticas são reversíveis: nada é apagado do arquivo)
           results/e0/*.csv|md, results/e0/figures/*.png, results/e0/audit_summary.json
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from provbias.audit import duplicates as D
from provbias.audit import figures as F
from provbias.audit import inventory as I
from provbias.audit.replication import replicate
from provbias.config import get
from provbias.data.build import SOURCE_ORDER, counts_table
from provbias.paths import Paths
from provbias.text.normalize import dedup_normalize
from provbias.utils.io import write_json, write_parquet, write_table
from provbias.utils.logging import get_logger

log = get_logger(__name__)


def _dup_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Duplicatas exatas (texto normalizado) por fonte: dentro da fonte e compartilhadas com outras."""
    g = df.groupby("exact_group")
    n_src = g["source"].transform("nunique")
    n_lab = g["label"].transform("nunique")
    first_in_src = ~df.duplicated(["source", "exact_group"], keep="first")
    rows = []
    for src in [s for s in SOURCE_ORDER if s in set(df["source"])]:
        m = df["source"] == src
        rows.append({
            "source": src,
            "rows": int(m.sum()),
            "unique_texts_in_source": int((m & first_in_src).sum()),
            "redundant_rows_within_source": int((m & ~first_in_src).sum()),
            "rows_shared_with_other_sources": int((m & (n_src > 1)).sum()),
            "rows_in_label_conflict_groups": int((m & (n_lab > 1)).sum()),
        })
    return pd.DataFrame(rows)


def _cross_source_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Nº de grupos de texto exato compartilhados entre pares de fontes."""
    srcs = [s for s in SOURCE_ORDER if s in set(df["source"])]
    groups = df.groupby("exact_group")["source"].agg(lambda s: sorted(set(s)))
    groups = groups[groups.map(len) > 1]
    mat = pd.DataFrame(0, index=srcs, columns=srcs)
    for ss in groups:
        for a in ss:
            for b in ss:
                if a != b:
                    mat.loc[a, b] += 1
    return mat.reset_index().rename(columns={"index": "source"})


def _cross_source_label_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Para textos idênticos presentes em 2+ fontes: as fontes concordam no rótulo?"""
    n_src = df.groupby("exact_group")["source"].transform("nunique")
    d = df[n_src > 1]
    rows = []
    for _, grp in d.groupby("exact_group"):
        by_src = grp.groupby("source")["label"].agg(lambda s: tuple(sorted(set(s))))
        srcs = sorted(by_src.index)
        for x in range(len(srcs)):
            for y in range(x + 1, len(srcs)):
                la, lb = by_src[srcs[x]], by_src[srcs[y]]
                rows.append((srcs[x], srcs[y], la == lb and len(la) == 1))
    if not rows:
        return pd.DataFrame(columns=["source_a", "source_b", "shared_texts", "same_label", "share_same_label"])
    t = pd.DataFrame(rows, columns=["source_a", "source_b", "same"])
    t = t.groupby(["source_a", "source_b"]).agg(shared_texts=("same", "size"), same_label=("same", "sum")).reset_index()
    t["share_same_label"] = t["same_label"] / t["shared_texts"]
    return t


def _discordant_near_pairs(df: pd.DataFrame, pairs: pd.DataFrame, t: float) -> pd.DataFrame:
    p = pairs[pairs["jaccard"] >= t]
    lab = df["label"].to_numpy()
    p = p[lab[p["i"]] != lab[p["j"]]]
    src = df["source"].to_numpy()
    d = pd.DataFrame({"a": src[p["i"]], "b": src[p["j"]]})
    d["source_a"] = d[["a", "b"]].min(axis=1)
    d["source_b"] = d[["a", "b"]].max(axis=1)
    return d.groupby(["source_a", "source_b"]).size().rename("label_discordant_pairs").reset_index()


def _write_review_files(paths: Paths, df: pd.DataFrame, pairs: pd.DataFrame, t: float) -> None:
    """Arquivos para inspeção MANUAL (com textos) — ficam em data/ (fora do git; licenças)."""
    rev = paths.processed / "review"
    rev.mkdir(parents=True, exist_ok=True)
    conf = df[df["flag_label_conflict_exact"]].sort_values(["exact_group", "source"])
    conf[["exact_group", "rid", "source", "label", "text"]].to_csv(rev / "label_conflicts_exact.csv", index=False)
    p = pairs[pairs["jaccard"] >= t]
    lab = df["label"].to_numpy()
    p = p[lab[p["i"]] != lab[p["j"]]]
    out = pd.DataFrame({
        "jaccard": p["jaccard"].to_numpy(),
        "rid_a": df["rid"].to_numpy()[p["i"]], "label_a": lab[p["i"]], "text_a": df["text"].to_numpy()[p["i"]],
        "rid_b": df["rid"].to_numpy()[p["j"]], "label_b": lab[p["j"]], "text_b": df["text"].to_numpy()[p["j"]],
    }).sort_values("jaccard", ascending=False)
    out.to_csv(rev / "near_dup_label_discordant.csv", index=False)


def _near_dup_tables(df: pd.DataFrame, pairs: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    src = df["source"].to_numpy()
    lab = df["label"].to_numpy()
    rows = []
    for t in thresholds:
        p = pairs[pairs["jaccard"] >= t]
        same_src = src[p["i"]] == src[p["j"]]
        disc = lab[p["i"]] != lab[p["j"]]
        rows.append({
            "jaccard_min": t, "pairs": len(p),
            "within_source": int(same_src.sum()), "cross_source": int((~same_src).sum()),
            "label_discordant": int(disc.sum()),
            "label_discordant_cross_source": int((disc & ~same_src).sum()),
        })
    return pd.DataFrame(rows)


def _cross_source_near_pairs(df: pd.DataFrame, pairs: pd.DataFrame, t: float) -> pd.DataFrame:
    p = pairs[pairs["jaccard"] >= t]
    a = df["source"].to_numpy()[p["i"]]
    b = df["source"].to_numpy()[p["j"]]
    m = a != b
    if not m.any():
        return pd.DataFrame(columns=["source_a", "source_b", "pairs"])
    ab = pd.DataFrame({"x": a[m], "y": b[m]})
    ab["source_a"] = ab[["x", "y"]].min(axis=1)
    ab["source_b"] = ab[["x", "y"]].max(axis=1)
    return ab.groupby(["source_a", "source_b"]).size().rename("pairs").reset_index()


def run_audit(paths: Paths, params: dict[str, Any], sources: dict[str, Any]) -> tuple[list, dict]:
    out = paths.results_for("e0", "audit")
    written: list = []
    notes: dict[str, Any] = {}
    df = pd.read_parquet(paths.corpus_raw).reset_index(drop=True)
    n = len(df)
    log.info("Auditoria: %d instâncias", n)

    # 1) normalização e tamanho
    df["text_norm"] = df["text"].map(dedup_normalize)
    df["n_tokens_norm"] = df["text_norm"].str.split().str.len().fillna(0).astype(int)
    df["n_chars"] = df["text"].str.len().astype(int)

    # 2) duplicatas exatas (globais, sobre o texto normalizado). Textos VAZIOS após normalização
    #    (ex.: mensagens só de emojis) não formam grupo entre si: viram singletons (e são
    #    descartados como too_short). Sem isso, viram um "grupo" espúrio com rótulos conflitantes.
    groups = D.exact_groups(df["text_norm"]).to_numpy().copy()
    empty = (df["n_tokens_norm"] == 0).to_numpy()
    groups[empty] = np.flatnonzero(empty)
    df["exact_group"] = groups
    df["flag_empty_norm"] = empty
    written += write_table(_dup_stats(df), out / "duplicates_exact_by_source")
    written += write_table(_cross_source_matrix(df), out / "duplicates_exact_cross_source")

    # 3) prefixos (versões truncadas do mesmo texto)
    k = int(get(params, "audit.prefix_tokens"))
    toks = df["text_norm"].str.split().tolist()
    ppairs = D.prefix_pairs(toks, k)
    notes["prefix_pairs"] = len(ppairs)

    # 4) quase-duplicatas sobre os representantes dos grupos exatos
    nd = get(params, "audit.near_dup")
    reps = np.flatnonzero(df["exact_group"].to_numpy() == np.arange(n))
    reps = reps[df["n_tokens_norm"].to_numpy()[reps] > 0]
    pairs = D.near_duplicate_pairs(df["text_norm"].to_numpy()[reps].tolist(), int(nd["char_ngram"]),
                                   int(nd["num_perm"]), int(nd["seed"]), float(nd["lsh_threshold"]))
    pairs["i"] = reps[pairs["i"].to_numpy()]
    pairs["j"] = reps[pairs["j"].to_numpy()]
    written += write_table(_near_dup_tables(df, pairs, list(nd["report_thresholds"])), out / "near_duplicates_sensitivity")
    written += write_table(_cross_source_near_pairs(df, pairs, float(nd["cluster_threshold"])),
                           out / "near_duplicates_cross_source")

    # 5) clusters (exatas + prefixo + quase-duplicatas >= limiar) -> agrupamento dos splits
    uf = D.UnionFind(n)
    for i, g in enumerate(df["exact_group"].to_numpy()):
        if g != i:
            uf.union(i, int(g))
    for a, b in ppairs:
        uf.union(a, b)
    strong = pairs[pairs["jaccard"] >= float(nd["cluster_threshold"])]
    for a, b in zip(strong["i"].to_numpy(), strong["j"].to_numpy(), strict=True):
        uf.union(int(a), int(b))
    roots = uf.labels()
    df["cluster_id"] = [f"c{r:06d}" for r in roots]
    sizes = df.groupby("cluster_id").agg(size=("rid", "size"), n_sources=("source", "nunique"),
                                         n_labels=("label", "nunique"))
    cl = {
        "n_clusters": int(len(sizes)),
        "n_singletons": int((sizes["size"] == 1).sum()),
        "max_cluster_size": int(sizes["size"].max()),
        "clusters_multi_source": int((sizes["n_sources"] > 1).sum()),
        "clusters_mixed_label": int((sizes["n_labels"] > 1).sum()),
        "rows_in_mixed_label_clusters": int(sizes.loc[sizes["n_labels"] > 1, "size"].sum()),
        "size_quantiles": {str(q): float(sizes["size"].quantile(q)) for q in (0.5, 0.9, 0.99, 0.999)},
    }
    notes["clusters"] = cl
    biggest = sizes.sort_values("size", ascending=False).head(10).reset_index()
    comp = df[df["cluster_id"].isin(biggest["cluster_id"])].groupby(["cluster_id", "source", "label"]).size()
    written += write_table(comp.rename("n").reset_index(), out / "clusters_largest_composition")

    # 6) políticas -> keep / drop_reason (reversíveis: tudo fica no arquivo)
    pol = get(params, "audit.policies")
    min_tokens = int(get(params, "audit.min_tokens"))
    df["flag_too_short"] = df["n_tokens_norm"] < min_tokens
    df["flag_dup_within_source"] = df.duplicated(["source", "exact_group"], keep="first")
    df["flag_label_conflict_exact"] = df.groupby("exact_group")["label"].transform("nunique") > 1
    df["flag_cross_source_dup"] = df.groupby("exact_group")["source"].transform("nunique") > 1
    df["flag_mixed_label_cluster"] = df.groupby("cluster_id")["label"].transform("nunique") > 1
    written += write_table(_cross_source_label_agreement(df), out / "duplicates_cross_source_label_agreement")
    written += write_table(_discordant_near_pairs(df, pairs, float(nd["cluster_threshold"])),
                           out / "near_duplicates_label_discordant")
    _write_review_files(paths, df, pairs, float(nd["cluster_threshold"]))
    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    # ordem = prioridade do motivo registrado (o primeiro que se aplica)
    rules = [("too_short", "flag_too_short", pol["drop_too_short"]),
             ("label_conflict_exact", "flag_label_conflict_exact", pol["drop_exact_label_conflicts"]),
             ("dup_within_source", "flag_dup_within_source", pol["drop_exact_dup_within_source"])]
    for name, flag, active in rules:
        if active:
            reason = reason.mask(reason.isna() & df[flag], name)
    df["drop_reason"] = reason
    df["keep"] = df["drop_reason"].isna()

    funnel = []
    for src in [s for s in SOURCE_ORDER if s in set(df["source"])]:
        m = df["source"] == src
        row = {"source": src, "rows_raw": int(m.sum())}
        for name, _, _ in rules:
            row[f"drop_{name}"] = int((m & (df["drop_reason"] == name)).sum())
        row["rows_kept"] = int((m & df["keep"]).sum())
        funnel.append(row)
    funnel = pd.DataFrame(funnel)
    funnel.loc[len(funnel)] = {"source": "TOTAL", **funnel.drop(columns="source").sum().to_dict()}
    written += write_table(funnel, out / "audit_funnel")

    kept = df[df["keep"]].copy()
    written += write_table(counts_table(kept), out / "audited_counts", floatfmt=".2f")

    # 7) inventário descritivo (sobre o corpus auditado)
    feats = I.compute_features(kept)
    kept_n = kept.assign(n_chars=kept["n_chars"])
    written += write_table(I.length_table(kept_n), out / "inventory_length", floatfmt=".1f")
    written += write_table(I.surface_table(kept, feats["text"]), out / "inventory_surface")
    written += write_table(I.lexicon_table(kept, feats), out / "inventory_lexicons")
    written += write_table(I.publisher_table(kept), out / "inventory_publishers")
    written += write_table(I.date_table(kept), out / "inventory_dates", floatfmt=".3f")
    written += write_table(I.year_counts(kept), out / "inventory_years")
    written += write_table(I.categorical_table(kept, "genre"), out / "inventory_genre")
    written += write_table(I.categorical_table(kept, "language_variety"), out / "inventory_language_variety")
    written += write_table(I.label_alt_table(kept), out / "inventory_label_alt")
    written += write_table(I.extra_field_table(kept, "selau_pfn", "claimant"), out / "inventory_selau_claimants")
    written += write_table(I.extra_field_table(kept, "llm4br300", "media_type"), out / "inventory_llm4br_media")
    written += write_table(I.extra_field_table(kept, "fakebr", "date_raw_format"), out / "inventory_fakebr_dateformat")
    figdir = out / "figures"
    written += [F.length_by_source_label(kept, figdir / "length_by_source_label.png"),
                F.label_prior_by_source(kept, figdir / "label_prior_by_source.png")]

    # 8) reconciliação com o FakenewsBR publicado
    rep_counts, rep_dups = replicate(paths, sources, get(params, "audit.fakenewsbr_reported"), min_tokens)
    written += write_table(rep_counts, out / "replication_fakenewsbr_counts")
    written += write_table(rep_dups, out / "replication_fakenewsbr_cross_version_dups")
    orig = get(params, "audit.original_reported")
    recon = []
    for src, rec in orig.items():
        m = df["source"] == src
        mk = m & df["keep"]
        recon.append({"source": src, "reference": rec["ref"],
                      "paper_fake": rec["fake"], "paper_true": rec["true"],
                      "raw_fake": int((m & (df["label"] == "fake")).sum()),
                      "raw_true": int((m & (df["label"] == "true")).sum()),
                      "audited_fake": int((mk & (df["label"] == "fake")).sum()),
                      "audited_true": int((mk & (df["label"] == "true")).sum())})
    written += write_table(pd.DataFrame(recon), out / "reconciliation_original_papers")

    # 9) corpus auditado (todas as linhas + flags); text_norm é derivado e não é gravado
    corpus = df.drop(columns=["text_norm"])
    write_parquet(corpus, paths.corpus)
    written.append(paths.corpus)

    summary = {
        "n_rows_raw": n,
        "n_rows_kept": int(df["keep"].sum()),
        "drop_reasons": df["drop_reason"].value_counts().to_dict(),
        "near_dup_pairs_at_cluster_threshold": int(len(strong)),
        "clusters": cl,
        "label_prior_kept": kept.groupby("source")["label"].apply(lambda s: float((s == "fake").mean())).to_dict(),
    }
    written.append(write_json(summary, out / "audit_summary.json"))
    notes["summary"] = summary
    log.info("Auditoria concluída: %d -> %d instâncias mantidas", n, summary["n_rows_kept"])
    return written, notes
