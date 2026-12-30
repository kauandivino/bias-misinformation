"""Parte L: detectores lineares no LODO, com e sem mitigação (CPU).

- ERM: predições JÁ gravadas do E2 (TF-IDF word12) e do A1 (BERTimbau congelado), sem refazer nada.
- PoE linear: regressão logística com o viés da fonte como termo fixo,
  ``P(falsa | x, s) = σ(w·x + b + logit P(falsa | s))``; no teste usa-se só ``σ(w·x + b)``. É o PoE do A5
  (Clark et al., 2019) com um modelo linear. Mesma representação, mesma grade de C e mesma seleção pela
  validação ID (macro-F1, limiar 0,5) do detector ERM correspondente; sem pesos de classe, como no A5.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from provbias.a5.losses import source_prior_logp
from provbias.encoders.embed import EmbeddingStore
from provbias.eval.metrics import auroc
from provbias.experiments.common import iter_folds, load_inputs
from provbias.models.linear import vectorize
from provbias.utils.logging import get_logger

log = get_logger(__name__)


def fit_offset_logreg(X, y: np.ndarray, offset: np.ndarray, C: float, max_iter: int = 2000) -> tuple[np.ndarray, float]:
    """min ½‖w‖² + C Σ log(1 + exp(−t_i (w·x_i + b + o_i))), intercepto livre (L-BFGS; problema convexo)."""
    t = 2.0 * np.asarray(y, dtype=float) - 1.0
    d = X.shape[1]

    def f(v):
        w, b = v[:d], v[d]
        m = t * (np.asarray(X @ w).ravel() + b + offset)
        g = -C * t * expit(-m)
        return 0.5 * float(w @ w) + C * float(np.logaddexp(0.0, -m).sum()), np.append(w + np.asarray(X.T @ g).ravel(), g.sum())

    r = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "maxfun": 2 * max_iter, "ftol": 1e-12, "gtol": 1e-5})
    if not r.success:
        log.warning("PoE linear (C=%g): %s (|g| máx %.2e)", C, r.message, np.abs(r.jac).max())
    return r.x[:d], float(r.x[d])


def macro_f1_half(y: np.ndarray, p: np.ndarray) -> float:
    from provbias.a4.methods import macro_f1_at

    return macro_f1_at(y, p, 0.5)


def fit_poe(X_tr, y_tr, s_tr, X_va, y_va, c_grid, smoothing: float) -> dict[str, Any]:
    names = sorted(set(s_tr))
    code = pd.Series(range(len(names)), index=names)
    lp = source_prior_logp(code.loc[s_tr].to_numpy(), y_tr, len(names), smoothing)
    off = (lp[:, 1] - lp[:, 0])[code.loc[s_tr].to_numpy()]
    best = None
    for c in c_grid:
        w, b = fit_offset_logreg(X_tr, y_tr, off, float(c))
        s = macro_f1_half(y_va, expit(np.asarray(X_va @ w).ravel() + b))
        if best is None or s > best["val_macro_f1"]:
            best = {"w": w, "b": b, "C": float(c), "val_macro_f1": s}
    return best


def _erm_scores(path, scenario: str = "main") -> pd.Series:
    d = pd.read_parquet(path, columns=["scenario", "protocol", "rid", "score_F1"])
    d = d[(d["scenario"] == scenario) & (d["protocol"] == "LODO")]
    if d["rid"].duplicated().any():
        raise RuntimeError(f"{path}: item repetido no LODO")
    return d.set_index("rid")["score_F1"]


def predictions(paths, params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(predições LODO: rid, source, y, erm_<rep>, poe_<rep>; registro dos ajustes)."""
    a = params["a8"]
    corpus, splits = load_inputs(paths)
    store = EmbeddingStore(paths, "bertimbau_base")
    erm = {n: _erm_scores(paths.root / d["erm"]) for n, d in a["linear"]["detectors"].items()}
    out, info = [], []
    for fold, tr, va, te in iter_folds(corpus, splits, "LODO"):
        if fold not in a["folds"]:
            continue
        y = {k: (d["label"].to_numpy() == "fake").astype(int) for k, d in (("tr", tr), ("va", va), ("te", te))}
        P = pd.DataFrame({"rid": te["rid"].to_numpy(), "source": fold, "y": y["te"]})
        for name, d in a["linear"]["detectors"].items():
            if name == "tfidf":
                X = vectorize(d["features"], tr["text"], va["text"], te["text"])
            else:
                R = [store.rows("L0", x["rid"].to_numpy()).astype(np.float64) for x in (tr, va, te)]
                sc = StandardScaler().fit(R[0])
                X = [sc.transform(r) for r in R]
            m = fit_poe(X[0], y["tr"], tr["source"].to_numpy(), X[1], y["va"], d["c_grid"], float(a["linear"]["smoothing"]))
            P[f"poe_{name}"] = expit(np.asarray(X[2] @ m["w"]).ravel() + m["b"])
            P[f"erm_{name}"] = erm[name].loc[P["rid"]].to_numpy()
            info.append({"fonte": fold, "representacao": name, "C": m["C"], "val_macro_f1": m["val_macro_f1"],
                         "auroc_poe": auroc(y["te"], P[f"poe_{name}"].to_numpy()),
                         "auroc_erm": auroc(y["te"], P[f"erm_{name}"].to_numpy())})
            log.info("A8-L %s %s: C=%g, val macro-F1 %.3f", fold, name, m["C"], m["val_macro_f1"])
        out.append(P)
    return pd.concat(out, ignore_index=True), pd.DataFrame(info)
