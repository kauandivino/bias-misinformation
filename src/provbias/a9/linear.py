"""Parte L do A9 (CPU): embedding do BERTimbau nas fontes novas e detectores lineares treinados nas antigas.

O ajuste é o dos adendos anteriores, chamado sem alteração: ERM = ``TfidfLogReg`` (E2) e ``EmbLinear`` (A1); PoE =
``a8.linear.fit_poe``. Só muda a divisão: treino em TODAS as fontes antigas, teste nas novas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from provbias.a8.linear import fit_poe
from provbias.a9.common import FOLD, PROTOCOL, a9_paths, processed_root
from provbias.encoders.embed import EmbeddingStore, embed_level, load_encoder, weights_sha256
from provbias.encoders.models import EmbLinear
from provbias.experiments.common import iter_folds, load_inputs
from provbias.models.linear import TfidfLogReg, vectorize
from provbias.paths import Paths
from provbias.utils.logging import get_logger

log = get_logger(__name__)

BASE = "bertimbau_base"


def new_texts(paths: Paths) -> pd.Series:
    c = pd.read_parquet(a9_paths(paths).corpus, columns=["rid", "text", "role", "keep"])
    c = c[(c["role"] == "new") & c["keep"]]
    return pd.Series(c["text"].to_numpy(dtype=object), index=c["rid"].to_numpy(dtype=object))


def run_embed(paths: Paths, params: dict[str, Any], loader=load_encoder) -> tuple[list[Path], dict[str, Any]]:
    """Média da última camada do BERTimbau congelado, igual ao A1 (mesma revisão, mesmos lotes por tamanho)."""
    cfg, cache = {**params["encoders"][BASE], "store_layers": False}, paths.root / "models" / "hf_cache"
    tok, model = loader(cfg, cache)
    if loader is load_encoder:
        got, want = weights_sha256(cfg, cache), params["a8"]["encoders"][BASE]["weights_sha256"]
        if got != want:
            raise RuntimeError(f"pesos do BERTimbau ({got[:12]}…) diferem dos congelados ({want[:12]}…)")
    r = embed_level(tok, model, new_texts(paths), processed_root(paths) / "embeddings", "L0", cfg, parts_root=paths.interim / "a9_parts")
    return list(r.files), {"n": r.n, "seconds": round(r.seconds)}


class JointStore:
    """Embeddings das fontes antigas (A1) e das novas (A9), com a interface ``rows`` do ``EmbeddingStore``."""

    def __init__(self, paths: Paths):
        self.old, d = EmbeddingStore(paths, BASE), processed_root(paths) / "embeddings"
        self.x = np.load(d / "L0.npy")
        rid = pd.read_parquet(d / "L0_index.parquet")["rid"].to_numpy(dtype=object)
        self.row = pd.Series(np.arange(rid.size), index=rid)

    def rows(self, level: str, rids) -> np.ndarray:
        rids = np.asarray(rids, dtype=object)
        new = pd.Index(rids).isin(self.row.index)
        if new.all():
            return self.x[self.row.loc[rids].to_numpy()]
        if new.any():
            raise KeyError("fontes antigas e novas no mesmo pedido")
        return self.old.rows(level, rids)


def fit_fold(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, store, lin: dict[str, Any]) -> tuple[pd.DataFrame, list[dict]]:
    """P(falsa) no teste: ``erm_<rep>`` e ``poe_<rep>`` para cada representação."""
    y_tr, y_va = ((d["label"].to_numpy() == "fake").astype(int) for d in (tr, va))
    P, info = pd.DataFrame({"rid": te["rid"].to_numpy()}), []
    for name, d in lin["detectors"].items():
        grid = tuple(float(c) for c in d["c_grid"])
        if name == "tfidf":
            erm = TfidfLogReg(features=d["features"], c_grid=grid).fit(tr, va)
            X = vectorize(d["features"], tr["text"], va["text"], te["text"])
        else:
            erm = EmbLinear(store=store, level="L0", c_grid=grid).fit(tr, va)
            R = [store.rows("L0", x["rid"].to_numpy()).astype(np.float64) for x in (tr, va, te)]
            sc = StandardScaler().fit(R[0])
            X = [sc.transform(r) for r in R]
        m = fit_poe(X[0], y_tr, tr["source"].to_numpy(), X[1], y_va, grid, float(lin["smoothing"]))
        P[f"erm_{name}"] = erm.predict_proba(te)
        P[f"poe_{name}"] = expit(np.asarray(X[2] @ m["w"]).ravel() + m["b"])
        info += [{"representacao": name, "metodo": "erm", "C": erm.selected_c, "val_macro_f1": max(erm.val_scores.values())},
                 {"representacao": name, "metodo": "poe", "C": m["C"], "val_macro_f1": m["val_macro_f1"]}]
        log.info("A9-L %s: C ERM=%g, C PoE=%g", name, erm.selected_c, m["C"])
    return P, info


def check_fits(paths: Paths, params: dict[str, Any], tol: float = 1e-6) -> dict[str, Any]:
    """V2: o MESMO código, num fold do LODO já conhecido, reproduz as predições gravadas pelo A8 (ERM do E2/A1 e PoE)."""
    lin = params["a9"]["linear"]
    corpus, splits = load_inputs(paths)
    _, tr, va, te = next(f for f in iter_folds(corpus, splits, "LODO") if f[0] == lin["check_fold"])
    P, _ = fit_fold(tr, va, te, EmbeddingStore(paths, BASE), lin)
    Q = pd.read_parquet(paths.root / lin["check_predictions"]).set_index("rid").loc[P["rid"]]
    d = {c: float(np.abs(P[c].to_numpy() - Q[c].to_numpy()).max()) for c in P.columns if c != "rid"}
    if not max(d.values()) <= tol:
        raise RuntimeError(f"V2 falhou: o ajuste linear não reproduz o A8 ({d})")
    return {"ok": True, "max_abs_diff": max(d.values()), "n": len(P)}


def predictions(paths: Paths, params: dict[str, Any], store=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    corpus, splits = load_inputs(a9_paths(paths))
    fold, tr, va, te = next(iter(iter_folds(corpus, splits, PROTOCOL)))
    assert fold == FOLD
    P, info = fit_fold(tr, va, te, store or JointStore(paths), params["a9"]["linear"])
    return P, pd.DataFrame(info)
