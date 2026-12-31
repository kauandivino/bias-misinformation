"""Ajustes lineares do adendo A10. Nenhuma métrica é calculada aqui: só predições.

Para cada condição de treino e fold: o detector do E2 (TF-IDF) ou do A1 (BERTimbau congelado), sem mudança de grade, de
semente ou de escolha do C, treinado e validado nos textos daquela condição e aplicado às condições de teste.
Protocolos: RG (fonte no treino), LODO (fonte fora do treino) e, só no TF-IDF, EXT (as 4 fontes novas do A9).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from provbias.a9.common import PROTOCOL as EXT_PROTOCOL
from provbias.a9.common import a9_paths
from provbias.e3.common import (
    SINGLES,
    col,
    coverage_path,
    placebos,
    processed_root,
    test_conditions,
    texts_path,
    train_conditions,
)
from provbias.e3.texts import ARTIFACTS, squeeze
from provbias.encoders.embed import EmbeddingStore, embed_level, load_encoder, weights_sha256
from provbias.encoders.models import EmbLinear
from provbias.experiments.common import iter_folds, load_inputs
from provbias.models.linear import TfidfLogReg
from provbias.paths import Paths
from provbias.utils.io import write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)
BASE = "bertimbau_base"
Fold = tuple[str, str, pd.DataFrame, pd.DataFrame, pd.DataFrame]


# ------------------------------------------------------------------------------------ textos
def all_items(paths: Paths) -> pd.DataFrame:
    """Itens antigos (``keep``) e os das 4 fontes novas do A9."""
    c = pd.read_parquet(paths.corpus, columns=["rid", "source", "label", "text", "keep"])
    n = pd.read_parquet(a9_paths(paths).corpus, columns=["rid", "source", "label", "text", "keep", "role"])
    x = pd.concat([c[c["keep"]].assign(role="old"), n[n["keep"] & (n["role"] == "new")]], ignore_index=True)
    return x.drop(columns="keep").astype({"rid": object, "source": object, "label": object, "text": object})


def run_texts(paths: Paths, params: dict[str, Any], build) -> tuple[list[Path], dict[str, Any]]:
    from provbias.e3.texts import gazetteer, nfc

    e, x = params["e3"], all_items(paths)
    gaz = gazetteer([nfc(t) for t in x.loc[x["role"] == "old", "text"]])        # só fontes antigas; sem rótulo
    T, cov, _ = build(x, e["texts"], int(params["seed"]), gaz, int(e["n_jobs"]))
    w = [write_parquet(T, texts_path(paths)), write_parquet(cov, coverage_path(paths))]
    rows = []
    for (role, s, y), g in cov.assign(role=x["role"], source=x["source"], label=x["label"]).groupby(["role", "source", "label"]):
        for a in ARTIFACTS:
            rows.append({"papel": role, "fonte": s, "rotulo": y, "artefato": a, "itens": len(g), "pct_tocados": 100 * g[f"{a}|touched"].mean(),
                         "pct_tocados_tfidf": 100 * g[f"{a}|touched_words"].mean(),
                         "pct_palavras_removidas": 100 * (1 - g[f"{a}|words"].sum() / g["n_words"].sum()),
                         "pct_palavras_removidas_placebo": 100 * (1 - g[f"p_{a}_0|words"].sum() / g["n_words"].sum())})
    w += write_table(pd.DataFrame(rows), paths.results / "e3" / "texts" / "coverage", floatfmt=".1f")
    return w, {"itens": len(x), "condicoes": len(T.columns) - 1, "nomes_no_vocabulario": len(gaz)}


# ------------------------------------------------------------------------------------ folds
def folds(paths: Paths, e: dict[str, Any], ext: bool) -> list[Fold]:
    """(protocolo, fold, treino, validação, teste), sem a coluna de texto."""
    corpus, splits = load_inputs(paths)
    corpus = corpus[["rid", "source", "label"]]
    out = [("RG", *f) for f in iter_folds(corpus, splits, "RG")]
    out += [("LODO", *f) for f in iter_folds(corpus, splits, "LODO") if f[0] in e["sources"]]
    if ext:
        c9, s9 = load_inputs(a9_paths(paths))
        out += [("EXT", *f) for f in iter_folds(c9[["rid", "source", "label"]], s9, EXT_PROTOCOL)]
    return out


def _with(df: pd.DataFrame, T: pd.Series) -> pd.DataFrame:
    return df.assign(text=T.loc[df["rid"]].to_numpy(dtype=object))


# ------------------------------------------------------------------------------------ TF-IDF
def attribution(m: TfidfLogReg, x0, x1) -> tuple[np.ndarray, np.ndarray]:
    """Parte do peso absoluto do escore, e parte das palavras, que estão no original e somem na condição."""
    a = abs(x0.multiply(m.clf_.coef_.ravel())).tocsr()
    kept = x0.astype(bool).multiply(x1.astype(bool)).tocsr()
    tot, n = np.asarray(a.sum(axis=1)).ravel(), np.diff(x0.indptr)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 - np.asarray(a.multiply(kept).sum(axis=1)).ravel() / tot, 1 - np.asarray(kept.sum(axis=1)).ravel() / n


def tfidf_task(src: Path, train: str, tests: list[str], f: Fold, d: dict[str, Any], master: int) -> tuple[str, pd.DataFrame, pd.DataFrame | None]:
    protocol, fold, tr, va, te = f
    T = pd.read_parquet(src, columns=list(dict.fromkeys(["rid", train, *tests]))).set_index("rid")
    seed = derive_seed(master, "e2", "main", protocol, fold)                     # = E2 (V2)
    m = TfidfLogReg(features=d["features"], seed=seed, c_grid=tuple(d["c_grid"])).fit(_with(tr, T[train]), _with(va, T[train]))
    X = {t: m._transform(T[t].loc[te["rid"]].fillna("")) for t in tests}
    i = list(m.classes_).index("fake")
    P = pd.DataFrame({"rid": te["rid"].to_numpy(), **{col(train, t): m.clf_.predict_proba(x)[:, i] for t, x in X.items()}})
    A = None
    if train == "orig" and protocol == "RG":
        A = pd.DataFrame({"rid": te["rid"].to_numpy()})
        for t in [t for t in tests if t != "orig"]:
            A[f"{t}|mass"], A[f"{t}|share"] = attribution(m, X["orig"], X[t])
    return protocol, P, A


def source_task(src: Path, cond: str, f: Fold, d: dict[str, Any], master: int) -> pd.DataFrame:
    """R8: identificar a fonte (5 classes, como no E1) com treino e teste na mesma condição."""
    _, fold, tr, va, te = f
    T = pd.read_parquet(src, columns=["rid", cond]).set_index("rid")[cond]
    tr, va = (_with(x, T).assign(prov=x["source"].replace(d["class_map"])) for x in (tr, va))
    m = TfidfLogReg(features=d["features"], target="prov", c_grid=tuple(d["c_grid"]), estimator="svm",
                    seed=derive_seed(master, "e3", "source", fold)).fit(tr, va)
    return pd.DataFrame({"rid": te["rid"].to_numpy(), cond: m.predict(_with(te, T))})


def merge(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Une folds (linhas) e condições (colunas) numa tabela por item."""
    by: dict[tuple, list[pd.DataFrame]] = {}
    for p in parts:
        by.setdefault(tuple(p.columns), []).append(p.set_index("rid"))
    out = pd.concat([pd.concat(v).sort_index() for v in by.values()], axis=1)
    if out.isna().any().any() or out.index.has_duplicates:
        raise RuntimeError("predições incompletas ou repetidas")
    return out.rename_axis("rid").reset_index()


def run_tfidf(paths: Paths, params: dict[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    e, master, src = params["e3"], int(params["seed"]), texts_path(paths)
    d, F = e["detectors"]["tfidf"], folds(paths, e, ext=True)
    draws = int(e["texts"]["placebo_draws"])
    ext = {"orig", *SINGLES, *[p for a in ARTIFACTS for p in placebos(a, draws)]}
    todo = [(c, f) for c in train_conditions(e) for f in F if f[0] != "EXT" or c in ext]
    log.info("E3 TF-IDF: %d ajustes", len(todo))
    run = Parallel(n_jobs=int(e["n_jobs"]), verbose=5)
    R = run(delayed(tfidf_task)(src, c, test_conditions(c, e, f[0]), f, d, master) for c, f in todo)
    out = processed_root(paths) / "tfidf"
    w = [write_parquet(merge([p for q, p, _ in R if q == k]), out / f"{k}.parquet") for k in ("RG", "LODO", "EXT")]
    w.append(write_parquet(merge([a for *_, a in R if a is not None]), out / "attribution.parquet"))
    conds = ["orig", *SINGLES, *[f"p_{a}_0" for a in ARTIFACTS]]
    S = run(delayed(source_task)(src, c, f, e["source_id"], master) for c in conds for f in F if f[0] == "RG")
    w.append(write_parquet(merge(S), out / "source.parquet"))
    return w, {"ajustes": len(todo) + len(S)}


# ------------------------------------------------------------------------------------ BERTimbau congelado
class CondStore:
    """Embeddings por condição. Item cujo texto não mudou usa a linha já congelada do A1."""

    def __init__(self, base, root: Path):
        self.base, self.root, self._c = base, root, {}

    def rows(self, level: str, rids) -> np.ndarray:
        rids = np.asarray(rids)
        x = self.base.rows("L0", rids)
        if level == "orig":
            return x
        if level not in self._c:
            i = pd.read_parquet(self.root / f"{level}_index.parquet", columns=["rid"])["rid"]
            self._c[level] = np.load(self.root / f"{level}.npy", mmap_mode="r"), pd.Series(np.arange(len(i)), index=i.to_numpy())
        E, row = self._c[level]
        m = np.isin(rids.astype(str), row.index.to_numpy().astype(str))
        x = np.array(x)
        x[m] = E[row.loc[rids[m]].to_numpy()]
        return x


def embed(paths: Paths, params: dict[str, Any], conds: list[str], loader=load_encoder) -> dict[str, float]:
    """BERTimbau congelado (= A1) nos textos que mudaram em cada condição; retomável."""
    out = processed_root(paths) / "bert" / "embeddings"
    conds = [c for c in conds if not (out / f"{c}.npy").exists() or not (out / f"{c}_index.parquet").exists()]
    if not conds:
        return {}
    cfg, cache = {**params["encoders"][BASE], "store_layers": False}, paths.root / "models" / "hf_cache"
    tok, model = loader(cfg, cache)
    if loader is load_encoder and weights_sha256(cfg, cache) != params["a8"]["encoders"][BASE]["weights_sha256"]:
        raise RuntimeError("pesos do BERTimbau diferem dos congelados")
    old = load_inputs(paths)[0]["rid"].to_numpy()
    cov, minutes = pd.read_parquet(coverage_path(paths)).set_index("rid"), {}
    for c in conds:
        t = pd.read_parquet(texts_path(paths), columns=["rid", c]).set_index("rid")[c].loc[old]
        t = t[cov[f"{c}|touched"].loc[old].to_numpy()].map(squeeze)
        r = embed_level(tok, model, t, out, c, cfg, parts_root=paths.interim / "e3_parts")
        minutes[c] = round(r.seconds / 60, 1)
        log.info("E3 BERTimbau %s: %d textos em %.1f min", c, r.n, minutes[c])
    return minutes


def bert_task(root: Path, paths: Paths, train: str, tests: list[str], f: Fold, d: dict[str, Any], master: int) -> tuple[str, pd.DataFrame]:
    protocol, fold, tr, va, te = f
    store = CondStore(EmbeddingStore(paths, BASE), root)
    m = EmbLinear(store=store, level=train, c_grid=tuple(d["c_grid"]), seed=derive_seed(master, "e2", "main", protocol, fold)).fit(tr, va)
    P = {"rid": te["rid"].to_numpy()}
    for t in tests:
        m.level = t
        P[col(train, t)] = m.predict_proba(te)
    return protocol, pd.DataFrame(P)


def run_bert(paths: Paths, params: dict[str, Any], id_drop, loader=load_encoder) -> tuple[list[Path], dict[str, Any]]:
    """``id_drop(preds)``: queda dentro da fonte por artefato, média dos dois detectores (regra do placebo, §2.4)."""
    e, master = params["e3"], int(params["seed"])
    d, F, out = e["detectors"]["bert"], folds(paths, e, ext=False), processed_root(paths) / "bert"
    minutes = embed(paths, params, SINGLES, loader)
    run = Parallel(n_jobs=int(e["n_jobs_bert"]), verbose=5)

    def go(pairs):
        R = run(delayed(bert_task)(out / "embeddings", paths, c, t, f, d, master) for c, t in pairs for f in F)
        return {k: merge([p for q, p in R if q == k]) for k in ("RG", "LODO")}

    P = go([("orig", ["orig", *SINGLES]), *[(c, [c, "orig"]) for c in SINGLES]])
    drop = id_drop(P["RG"])
    need = [f"p_{a}_0" for a in ARTIFACTS if drop[a] >= float(e["bert_placebo_min"])]
    log.info("E3 BERTimbau: placebos necessários: %s", need or "nenhum")
    if need:
        minutes |= embed(paths, params, need, loader)
        Q = go([("orig", need), *[(c, [c, "orig"]) for c in need]])
        P = {k: P[k].merge(Q[k], on="rid", validate="one_to_one") for k in P}
    return [write_parquet(P[k], out / f"{k}.parquet") for k in P], {"placebos": need, "minutos_embedding": minutes}
