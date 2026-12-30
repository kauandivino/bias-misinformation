"""Fontes novas do A9: leitura, auditoria com as políticas do E0, purga do treino e divisão.

Nada aqui olha para um modelo. As regras de rótulo são as dos autores de cada fonte, e as de limpeza são as do E0
(``params.audit``). Do lado do treino, todo item antigo no mesmo grupo de quase-duplicatas de um item novo é
retirado; os itens novos nunca são retirados por se parecerem com o treino.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a9.common import FOLD, PROTOCOL, a9_paths, results_root
from provbias.audit import duplicates as D
from provbias.config import load_yaml
from provbias.data.acquire import acquire
from provbias.data.schema import COLUMNS, conform
from provbias.paths import Paths
from provbias.splits.build import _carve_val
from provbias.text.normalize import dedup_normalize
from provbias.utils.io import write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

NEW_SOURCES = ("whavax", "faketweet_br", "faketrue_br", "brace_br")


# ----------------------------------------------------------------------------------- leitura
def _frame(source: str, ids, label, text, genre, date=None, file: str = "", weak=None) -> pd.DataFrame:
    n = len(ids)
    return pd.DataFrame({"rid": [f"{source}:{i}" for i in ids], "source": source, "label": list(label), "text": list(text), "genre": genre,
                         "language_variety": "pt-BR", "date": [None] * n if date is None else list(date), "orig_id": [str(i) for i in ids],
                         "orig_file": file, "orig_order": np.arange(n), "weak_label": [False] * n if weak is None else list(weak)})


def _iso(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce", utc=True, format="mixed")
    return d.dt.strftime("%Y-%m-%d").where(d.notna(), None)


def load_whavax(f: Path) -> pd.DataFrame:
    """4 médicos por mensagem. Falsa = 3 ou 4 votos (regra dos autores). ``weak_label`` = empate (2 votos)."""
    d = pd.read_csv(f)
    v = d[[f"av{i}_desinfo" for i in range(1, 5)]].sum(axis=1)
    return _frame("whavax", range(len(d)), np.where(v >= 3, "fake", "true"), d["Mensagem"], "whatsapp_message", _iso(d["date"]),
                  "whavax/WhaVax_dataset.csv", v == 2)


def load_faketweet(train: Path, test: Path) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(p).assign(part=n) for n, p in (("train", train), ("test", test))], ignore_index=True)
    ids = d["part"] + ":" + d.groupby("part").cumcount().astype(str)
    return _frame("faketweet_br", ids, d["classificacao"].str.strip().str.lower(), d["text"], "social_post", _iso(d["date"]),
                  "faketweet_br")


def load_faketrue(f: Path) -> pd.DataFrame:
    """Uma linha por par: boato (Boatos.org) e matéria verdadeira. Só os textos; títulos e links ficam de fora."""
    d = pd.read_csv(f)
    ids = [f"{c}:{i}" for i in range(len(d)) for c in ("fake", "true")]
    text = [t for a, b in zip(d["fake"], d["true"], strict=True) for t in (a, b)]
    return _frame("faketrue_br", ids, ["fake", "true"] * len(d), text, ["social_post", "news_article"] * len(d), None, "faketrue_br/FakeTrueBr_corpus.csv")


BRACE_FLAGS = ("entrada_degenerada", "entrada_repetida", "entrada_com_veredito", "entrada_narrativa_checador", "entrada_cabecalho_checador",
               "checagem_de_discurso", "desmentido")


def brace_eligible(r: dict[str, Any]) -> bool:
    """Subconjunto pareado, só o teste dos autores (desde 2024-08-06, depois de todo o treino), sem entradas marcadas
    e, nas falsas, só com o texto viral conferido no artigo de origem."""
    return bool(r["subconjunto_pareado"]) and r["split"] == "teste" and not any(r[k] for k in BRACE_FLAGS) \
        and r["veredito"] in ("FALSO", "VERDADEIRO") and r["verificacao_viral"] in (None, "conferido")


def load_brace(f: Path) -> pd.DataFrame:
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        rows = [r for r in map(json.loads, fh) if brace_eligible(r)]
    return _frame("brace_br", [r["id"] for r in rows], ["fake" if r["veredito"] == "FALSO" else "true" for r in rows],
                  [r["texto_entrada"] for r in rows],
                  ["social_post" if r["veredito"] == "FALSO" else "news_article" for r in rows], [str(r["data_publicacao"])[:10] for r in rows],
                  "brace_br/brace_br_v1.1.1.jsonl.gz")


def load_new(raw: Path) -> pd.DataFrame:
    d = pd.concat([load_whavax(raw / "whavax" / "WhaVax_dataset.csv"),
                   load_faketweet(raw / "faketweet_br" / "FakeTweetBr.csv", raw / "faketweet_br" / "FakeTweetBr-Test.csv"),
                   load_faketrue(raw / "faketrue_br" / "FakeTrueBr_corpus.csv"),
                   load_brace(raw / "brace_br" / "brace_br_v1.1.1.jsonl.gz")], ignore_index=True)
    d["text"] = d["text"].astype("string").fillna("")
    return pd.concat([conform(d), d["weak_label"].astype(bool)], axis=1)


# ----------------------------------------------------------------------------------- auditoria
def near_pairs(texts: list[str], is_new: np.ndarray, nd: dict[str, Any]) -> pd.DataFrame:
    """Pares verificados com Jaccard ≥ limiar de grupo e PELO MENOS um item novo (os antigos já têm grupo)."""
    sets = [np.unique(D.shingle_hashes(t, int(nd["char_ngram"]))) for t in texts]
    sig = D.minhash_signatures(sets, int(nd["num_perm"]), int(nd["seed"]))
    c = {(i, j) for i, j in D.lsh_candidates(sig, float(nd["lsh_threshold"])) if is_new[i] or is_new[j]}
    p = D.verify_pairs(sets, c)
    return p[p["jaccard"] >= float(nd["cluster_threshold"])].reset_index(drop=True)


def audit_new(old: pd.DataFrame, new: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(corpus do A9, funil). ``old`` = corpus auditado do E0 (só ``keep``), que não muda de texto nem de rótulo."""
    a = params["audit"]
    new = new.reset_index(drop=True)
    norm = new["text"].map(dedup_normalize)
    new["n_tokens_norm"] = norm.str.split().str.len().fillna(0).astype(int)
    group = norm.where(new["n_tokens_norm"] > 0, new["rid"])
    reason = pd.Series(pd.NA, index=new.index, dtype="string")
    for name, m in (("too_short", new["n_tokens_norm"] < int(a["min_tokens"])),
                    ("label_conflict_exact", new.groupby(group)["label"].transform("nunique") > 1),
                    ("dup_within_source", new.assign(g=group).duplicated(["source", "g"], keep="first"))):
        reason = reason.mask(reason.isna() & m, name)
    new["drop_reason"], new["keep"] = reason, reason.isna()

    kept = new[new["keep"]]
    texts = [*old["text"].map(dedup_normalize), *norm[kept.index]]
    n_old, is_new = len(old), np.arange(len(texts)) >= len(old)
    uf = D.UnionFind(len(texts))
    for codes in (pd.factorize(old["cluster_id"])[0], D.exact_groups(pd.Series(texts)).to_numpy()):
        first: dict[int, int] = {}
        for i, g in enumerate(codes):
            uf.union(first.setdefault(int(g), i), i)
    for i, j in D.prefix_pairs([t.split() for t in texts], int(a["prefix_tokens"])):
        uf.union(i, j)
    near = near_pairs(texts, is_new, a["near_dup"])
    for i, j in zip(near["i"], near["j"], strict=True):
        uf.union(int(i), int(j))
    root = uf.labels()
    leak = np.isin(root[:n_old], root[n_old:])

    o = old[[*COLUMNS, "n_tokens_norm", "cluster_id"]].assign(role="old", keep=True, purged=leak, weak_label=False, drop_reason=pd.NA)
    o["cluster_id"] = np.where(leak, [f"n{r:06d}" for r in root[:n_old]], o["cluster_id"].to_numpy(dtype=object))   # o grupo do item novo: ``check`` confere
    new["cluster_id"] = "drop:" + new["rid"].astype(str)
    new.loc[kept.index, "cluster_id"] = [f"n{r:06d}" for r in root[n_old:]]
    c = pd.concat([o, new.assign(role="new", purged=False)], ignore_index=True)[[*o.columns]]
    c["drop_reason"] = c["drop_reason"].astype("string")
    c["cluster_id"] = c["cluster_id"].astype("string")

    old_src = old["source"].to_numpy()
    rows = []
    for s, g in new.groupby("source", sort=False):
        k = g[g["keep"]]
        mine = np.isin(root[:n_old], root[n_old:][(kept["source"] == s).to_numpy()])
        seen = np.isin(root[n_old:][(kept["source"] == s).to_numpy()], root[:n_old])
        rows.append({"fonte": s, "itens": len(g), **{f"fora_{r}": int((g["drop_reason"] == r).sum()) for r in
                                                      ("too_short", "label_conflict_exact", "dup_within_source")},
                     "usados": len(k), "falsas": int((k["label"] == "fake").sum()), "verdadeiras": int((k["label"] == "true").sum()),
                     "mediana_tokens_falsas": float(k.loc[k["label"] == "fake", "n_tokens_norm"].median()),
                     "mediana_tokens_verdadeiras": float(k.loc[k["label"] == "true", "n_tokens_norm"].median()),
                     "parecidos_com_o_treino": int(seen.sum()), "itens_retirados_do_treino": int(mine.sum()),
                     "retirados_de": ", ".join(f"{a}: {b}" for a, b in pd.Series(old_src[mine]).value_counts().items()),
                     "data_min": k["date"].min() if k["date"].notna().any() else None, "data_max": k["date"].max() if k["date"].notna().any() else None})
    return c, pd.DataFrame(rows)


def make_splits(c: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Um só fold: treino e validação = fontes antigas (validação de 10% por grupo, como no E0); teste = novas."""
    pool = c[(c["role"] == "old") & ~c["purged"]].reset_index(drop=True)
    tr, va = _carve_val(pool, float(params["splits"]["val_fraction"]), derive_seed(int(params["seed"]), "splits", PROTOCOL, FOLD), grouped=True)
    te = c.loc[(c["role"] == "new") & c["keep"], "rid"]
    s = pd.concat([pd.DataFrame({"rid": r.to_numpy(), "part": p}) for p, r in (("train", pool.loc[tr, "rid"]), ("val", pool.loc[va, "rid"]), ("test", te))],
                  ignore_index=True)
    return s.assign(protocol=PROTOCOL, fold=FOLD)[["protocol", "fold", "rid", "part"]].astype(str)


def check(c: pd.DataFrame, s: pd.DataFrame) -> dict[str, Any]:
    """Invariantes: nenhum texto, grupo ou fonte compartilhado entre o treino e o teste."""
    m = s.merge(c[["rid", "source", "text", "cluster_id", "label"]], on="rid", validate="one_to_one")
    m["norm"] = m["text"].map(dedup_normalize)
    fit, te = m[m["part"] != "test"], m[m["part"] == "test"]
    for col in ("source", "norm", "cluster_id"):
        if set(fit[col]) & set(te[col]):
            raise RuntimeError(f"A9: {col} compartilhado entre treino e teste")
    if set(m.loc[m["part"] == "train", "cluster_id"]) & set(m.loc[m["part"] == "val", "cluster_id"]):
        raise RuntimeError("A9: grupo compartilhado entre treino e validação")
    if te.groupby("source")["label"].nunique().min() < 2:
        raise RuntimeError("A9: fonte nova com uma classe só")
    return {"n_train": int((m["part"] == "train").sum()), "n_val": int((m["part"] == "val").sum()), "n_test": len(te)}


def run_data(paths: Paths, params: dict[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    p9 = a9_paths(paths)
    acquire(p9, load_yaml(p9.sources_yaml)["sources"])
    old = pd.read_parquet(paths.corpus)
    c, funnel = audit_new(old[old["keep"]].reset_index(drop=True), load_new(p9.raw), params)
    s = make_splits(c, params)
    notes = check(c, s)
    out = results_root(paths, "data")
    m = s.merge(c[["rid", "source", "label"]], on="rid")
    sizes = m.groupby(["part", "source"])["label"].agg(itens="size", falsas=lambda x: int((x == "fake").sum())).reset_index()
    written = [write_parquet(c, p9.corpus), write_parquet(s, p9.splits), *write_table(funnel, out / "funnel"), *write_table(sizes, out / "splits")]
    log.info("A9 dados: %s", notes)
    return written, {**notes, "purged_from_train": int(c["purged"].sum())}
