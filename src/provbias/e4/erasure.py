"""E4.3 — apagamento linear da fonte na representação do detector (adendo A2; H5b·C).

Representação: a mesma do detector do A1 (média da última camada, L0, padronizada no treino do fold).

Apagadores (ajustados SÓ no treino de cada fold; ``x' = x − E (x − μ)``):
- **LEACE** (Belrose et al., NeurIPS 2023): ``E = W⁺ U Uᵀ W``, com ``W = Σ_XX^{-1/2}`` (branqueamento)
  e ``U`` base ortonormal do espaço coluna de ``W Σ_XS``. Garante covariância cruzada nula entre a
  representação e a fonte (nenhum classificador linear recupera S melhor que uma constante) com a
  menor distorção quadrática média.
- **Condicional ao rótulo** (principal; f(X) ⊥ S | Y, pré-projeto §7.3): as mesmas fórmulas com
  ``Σ_XS`` substituída pelas covariâncias cruzadas DENTRO de cada classe, empilhadas
  ``[Σ_XS|falsa, Σ_XS|verdadeira]``. Um único mapa (não depende de Y no teste) zera a covariância
  cruzada em cada classe; é a solução de menor distorção do LEACE sob as duas restrições.
- **Marginal** (secundário; ilustra o alerta de Kumar et al. 2022: como S e Y são correlacionados, o
  apagamento marginal também remove sinal de veracidade).
- **Controle aleatório** (Elazar et al. 2021): mesmo posto do condicional, direções aleatórias no
  espaço branqueado (mesma forma oblíqua), ``n_random`` sorteios por fold.

O detector é reajustado com o MESMO procedimento do A1 (regressão logística balanceada, mesma grade,
mesma semente do fold). O detector original é recalculado e conferido contra as predições do A1.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from provbias.e4 import boot
from provbias.e4.common import a2_processed, a2_results
from provbias.e4.ridge import alpha_grid, fit_select
from provbias.encoders.common import FamilyPaths
from provbias.encoders.embed import EmbeddingStore
from provbias.eval import fast_bootstrap as FB
from provbias.experiments.common import iter_folds, load_inputs
from provbias.models.linear import fit_grid
from provbias.paths import Paths
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)


# ------------------------------------------------------------------------------- apagadores
@dataclass
class Eraser:
    mean: np.ndarray
    E: np.ndarray
    rank: int

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return X - (X - self.mean) @ self.E.T


def _whitening(X: np.ndarray, tol: float = 1e-8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    Xc = X - mu
    lam, V = np.linalg.eigh(Xc.T @ Xc / len(X))
    keep = lam > tol * lam.max()
    Vk, lk = V[:, keep], lam[keep]
    return mu, (Vk / np.sqrt(lk)) @ Vk.T, (Vk * np.sqrt(lk)) @ Vk.T


def cross_cov(X: np.ndarray, S: np.ndarray) -> np.ndarray:
    return (X - X.mean(axis=0)).T @ (S - S.mean(axis=0)) / len(X)


def _from_span(A: np.ndarray, mu, W, Winv, tol: float = 1e-8) -> Eraser:
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    r = int((s > tol * s.max()).sum()) if s.size and s.max() > 0 else 0
    U = U[:, :r]
    return Eraser(mu, Winv @ U @ U.T @ W, r)


def fit_leace(X: np.ndarray, S: np.ndarray, y: np.ndarray | None = None) -> Eraser:
    """LEACE marginal (``y=None``) ou condicional ao rótulo (restrições intraclasse empilhadas)."""
    X = np.asarray(X, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    mu, W, Winv = _whitening(X)
    if y is None:
        M = cross_cov(X, S)
    else:
        y = np.asarray(y)
        M = np.hstack([cross_cov(X[y == c], S[y == c]) for c in np.unique(y)])
    return _from_span(W @ M, mu, W, Winv)


def fit_random(X: np.ndarray, rank: int, rng: np.random.Generator) -> Eraser:
    """Controle: apaga ``rank`` direções aleatórias do espaço branqueado (mesma forma do LEACE)."""
    X = np.asarray(X, dtype=np.float64)
    mu, W, Winv = _whitening(X)
    Q, _ = np.linalg.qr(rng.normal(size=(X.shape[1], rank)))
    return Eraser(mu, Winv @ Q @ Q.T @ W, rank)


def onehot(values, classes) -> np.ndarray:
    v = np.asarray(values)
    return (v[:, None] == np.asarray(classes)[None, :]).astype(float)


def max_within_class_cross_cov(X, S, y) -> float:
    return float(max(np.abs(cross_cov(X[y == c], S[y == c])).max() for c in np.unique(y)))


# ------------------------------------------------------------------------------- por fold
def _detector(ztr, y_tr, zva, y_va, zte, grid, seed) -> tuple[np.ndarray, float, int]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf, c, _ = fit_grid(ztr, y_tr, zva, y_va, "logreg", grid, seed, 2000)
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return clf.predict_proba(zte)[:, list(clf.classes_).index("fake")], c, n_conv


def _residual(ztr, tr, zva, va, zte, te, exps, mlp_cfg, seed, use_mlp) -> dict[str, float]:
    """Fonte recuperável DENTRO de cada classe de rótulo (o que o apagamento condicional mira):
    sonda linear (ridge) e, opcionalmente, MLP. Retorna macro-F1 médio sobre as duas classes."""
    out = {}
    for cls in ("fake", "true"):
        m = [f["label"].to_numpy() == cls for f in (tr, va, te)]
        ys = [f["source"].to_numpy()[k] for f, k in zip((tr, va, te), m, strict=True)]
        r = fit_select(ztr[m[0]], ys[0], zva[m[1]], ys[1], zte[m[2]], "classify", exps)
        classes = sorted(set(ys[0]))
        out[f"linear@{cls}"] = boot.macro_f1_point(ys[2], r["pred"], classes)
        if use_mlp:
            clf = MLPClassifier(hidden_layer_sizes=(int(mlp_cfg["hidden"]),), early_stopping=True,
                                max_iter=int(mlp_cfg["max_iter"]), random_state=seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf.fit(ztr[m[0]], ys[0])
            out[f"mlp@{cls}"] = boot.macro_f1_point(ys[2], clf.predict(zte[m[2]]), classes)
    for kind in ("linear", "mlp"):
        if f"{kind}@fake" in out:
            out[kind] = (out[f"{kind}@fake"] + out[f"{kind}@true"]) / 2
    return out


def erasure_fold(paths: Paths, params: dict[str, Any], protocol: str, fold: str) -> dict[str, Any]:
    a2 = params["a2"]
    rep, cfg = a2["representation"], a2["erasure"]
    master = int(params["seed"])
    grid = tuple(cfg["c_grid"])
    corpus, splits = load_inputs(paths)
    tr, va, te = next((t, v, s) for f, t, v, s in iter_folds(corpus, splits, protocol) if f == fold)
    store = EmbeddingStore(paths, rep)
    seed = derive_seed(master, "e2", "main", protocol, fold)
    sc = StandardScaler().fit(store.rows(cfg["level"], tr["rid"].to_numpy()))
    ztr, zva, zte = (sc.transform(store.rows(cfg["level"], f["rid"].to_numpy())) for f in (tr, va, te))
    y_tr, y_va = tr["label"].to_numpy(), va["label"].to_numpy()
    scores, fits = {}, []

    def run(name, a, b, c, rank=None):
        p, cc, nconv = _detector(a, y_tr, b, y_va, c, grid, seed)
        scores[name] = p
        fits.append({"protocol": protocol, "fold": fold, "variant": name, "C": cc, "convergence_warnings": nconv,
                     "rank": rank})

    run("orig", ztr, zva, zte)
    classes = sorted(tr["source"].unique())
    S = onehot(tr["source"], classes)
    z64 = ztr.astype(np.float64)
    erasers = {"cond": fit_leace(z64, S, y_tr), "marg": fit_leace(z64, S)}
    for r in range(int(cfg["n_random"])):
        erasers[f"rand{r}"] = fit_random(z64, erasers["cond"].rank,
                                         np.random.default_rng(derive_seed(master, "a2", "erasure", "random",
                                                                           protocol, fold, r)))
    checks = {"protocol": protocol, "fold": fold, "n_sources_train": len(classes),
              "rank_cond": erasers["cond"].rank, "rank_marg": erasers["marg"].rank,
              "within_cov_before": max_within_class_cross_cov(z64, S, y_tr)}
    transformed = {}
    for name, er in erasers.items():
        a, b, c = (er.transform(z).astype(np.float32) for z in (ztr, zva, zte))
        transformed[name] = (a, b, c)
        if name == "cond":
            checks["within_cov_after_cond"] = max_within_class_cross_cov(a.astype(np.float64), S, y_tr)
        if name == "marg":
            checks["marginal_cov_after_marg"] = float(np.abs(cross_cov(a.astype(np.float64), S)).max())
        run(name, a, b, c, er.rank)
    resid = []
    if protocol in cfg["residual_protocols"]:
        exps = alpha_grid(**a2["probe"]["alpha_exponents"])
        for name, zs in (("orig", (ztr, zva, zte)), ("cond", transformed["cond"]), ("marg", transformed["marg"])):
            r = _residual(zs[0], tr, zs[1], va, zs[2], te, exps, cfg["mlp"], seed, use_mlp=name in cfg["mlp_variants"])
            resid.append({"protocol": protocol, "fold": fold, "variant": name, **r})
    pred = pd.DataFrame({"protocol": protocol, "fold": fold, "rid": te["rid"].to_numpy(),
                         **{f"score_{k}": v for k, v in scores.items()}})
    log.info("A2 apagamento %s/%s: posto cond=%d marg=%d", protocol, fold, checks["rank_cond"], checks["rank_marg"])
    return {"pred": pred, "fits": fits, "resid": resid, "checks": checks}


def run_erasure(paths: Paths, params: dict[str, Any], exploratory: bool = False) -> tuple[list, dict]:
    from joblib import Parallel, delayed

    a2 = params["a2"]
    rep, cfg = a2["representation"], a2["erasure"]
    corpus, splits = load_inputs(paths)
    jobs = [(p, f) for p in cfg["protocols"] for f in sorted(splits.loc[splits["protocol"] == p, "fold"].unique())]
    res = Parallel(n_jobs=int(cfg["n_jobs"]), backend="loky")(
        delayed(erasure_fold)(paths, params, p, f) for p, f in jobs)
    preds = pd.concat([r["pred"] for r in res], ignore_index=True)
    fits = pd.DataFrame([x for r in res for x in r["fits"]])
    resid = pd.DataFrame([x for r in res for x in r["resid"]])
    checks = pd.DataFrame([r["checks"] for r in res])
    # V1: o detector original recalculado reproduz o A1
    a1 = pd.read_parquet(FamilyPaths(paths.root, rep=rep).processed / "predictions" / "e2.parquet")
    m = preds.merge(a1[["protocol", "fold", "rid", "score_F1"]], on=["protocol", "fold", "rid"], how="left",
                    validate="one_to_one")
    v1 = float(np.abs(m["score_orig"] - m["score_F1"]).max())
    checks["orig_vs_a1_max_abs_diff"] = m.groupby(["protocol", "fold"])[["score_orig", "score_F1"]].apply(
        lambda g: float(np.abs(g["score_orig"] - g["score_F1"]).max())).reindex(
        list(zip(checks["protocol"], checks["fold"], strict=True))).to_numpy()
    pdir = a2_processed(paths, rep, "erasure", exploratory)
    written = [write_parquet(preds, pdir / "erasure_predictions.parquet")]
    out = a2_results(paths, rep, "erasure", exploratory)
    written += write_table(fits, out / "erasure_fits")
    written += write_table(checks, out / "erasure_checks")
    if not resid.empty:
        written += write_table(resid, out / "erasure_residual")
    w2, notes = erasure_metrics(paths, params, preds, exploratory)
    return written + w2, {**notes, "v1_orig_vs_a1_max_abs_diff": v1,
                          "max_within_cov_after_cond": float(checks["within_cov_after_cond"].max())}


# ------------------------------------------------------------------------------- H5b·C
def _variant_scores(df: pd.DataFrame, variant: str) -> list[np.ndarray]:
    if variant == "rand":
        return [df[c].to_numpy(float) for c in df.columns if c.startswith("score_rand")]
    return [df[f"score_{variant}"].to_numpy(float)]


def erasure_metrics(paths: Paths, params: dict[str, Any], preds: pd.DataFrame, exploratory: bool = False
                    ) -> tuple[list, dict]:
    a2 = params["a2"]
    rep = a2["representation"]
    master, nb = int(params["seed"]), int(a2["n_boot"])
    h = params["hypotheses"]["h3a"]
    corpus, _ = load_inputs(paths)
    P = preds.merge(corpus[["rid", "source", "label"]].reset_index(drop=True), on="rid", how="left",
                    validate="many_to_one")
    rg, lodo = (P[P["protocol"] == p].set_index("rid") for p in ("RG", "LODO"))
    eligible = [s for s, g in corpus.groupby("source")
                if g["label"].value_counts().reindex(["fake", "true"], fill_value=0).min() >= h["min_per_class"]]
    variants = ["cond", "marg", "rand"]
    rows, reps = [], {(v, met): [] for v in variants for met in ("macro_f1", "auroc")}
    for s in sorted(eligible):
        items = rg.index[rg["source"] == s]
        if not len(items) or not set(items) <= set(lodo.index):
            continue
        a, b = rg.loc[items], lodo.loc[items]
        ys = (a["label"] == "fake").astype(int).to_numpy()
        Ws = FB.stratified_weights(a["label"].to_numpy(), nb, derive_seed(master, "a2", "h5b", s))
        for met in ("macro_f1", "auroc"):
            def rr(x, met=met, ys=ys, Ws=Ws):
                return FB.metric_replicates(met, ys, x, Ws), FB.point(met, ys, x)
            (rg_o, rg_o_p), (lo_o, lo_o_p) = rr(a["score_orig"].to_numpy(float)), rr(b["score_orig"].to_numpy(float))
            for v in variants:
                ra = [rr(x) for x in _variant_scores(a, v)]
                rb = [rr(x) for x in _variant_scores(b, v)]
                rg_v = np.mean([x[0] for x in ra], axis=0)
                lo_v = np.mean([x[0] for x in rb], axis=0)
                rg_vp, lo_vp = np.mean([x[1] for x in ra]), np.mean([x[1] for x in rb])
                d_rep = (rg_o - rg_v) - (lo_o - lo_v)
                reps[(v, met)].append(d_rep)
                lo_, hi_ = boot.ci(d_rep)
                rows.append({"variant": v, "metric": met, "source": s, "id_orig": rg_o_p, "id_erased": rg_vp,
                             "ood_orig": lo_o_p, "ood_erased": lo_vp, "drop_id": rg_o_p - rg_vp,
                             "drop_ood": lo_o_p - lo_vp, "diff": (rg_o_p - rg_vp) - (lo_o_p - lo_vp),
                             "ci_low": lo_, "ci_high": hi_})
    per_source = pd.DataFrame(rows)
    mean_rows = []
    for (v, met), lst in reps.items():
        if not lst:
            continue
        g = per_source[(per_source["variant"] == v) & (per_source["metric"] == met)]
        lo_, hi_ = boot.ci(np.mean(lst, axis=0))
        mean_rows.append({"variant": v, "metric": met, "sources": len(lst), "drop_id": g["drop_id"].mean(),
                          "drop_ood": g["drop_ood"].mean(), "diff": g["diff"].mean(), "ci_low": lo_, "ci_high": hi_})
    means = pd.DataFrame(mean_rows)
    # descritivos: RG agrupado (AUROC total/dentro/entre) e LODO por fold, antes e depois
    W = FB.stratified_weights((rg["source"] + "|" + rg["label"]).to_numpy(), nb, derive_seed(master, "a2", "erasure", "RG"))
    y = (rg["label"] == "fake").astype(int).to_numpy()
    dec_rows = []
    for v in ["orig", "cond", "marg", "rand0"]:
        col = f"score_{v}"
        if col not in rg:
            continue
        d = boot.AucDecomposition(y, rg[col].to_numpy(float), rg["source"].to_numpy())
        pt, rv = d.point(), d.replicates(W)
        mf = FB.ci("macro_f1", y, rg[col].to_numpy(float), W)
        for k in ("auroc", "auc_within", "auc_between"):
            lo_, hi_ = boot.ci(rv[k])
            dec_rows.append({"variant": v, "metric": k, "point": pt[k], "ci_low": lo_, "ci_high": hi_})
        dec_rows.append({"variant": v, "metric": "macro_f1", "point": mf["point"], "ci_low": mf["ci_low"],
                         "ci_high": mf["ci_high"]})
    pooled = pd.DataFrame(dec_rows)
    lodo_rows = []
    for fold, g in lodo.groupby("fold"):
        yg = (g["label"] == "fake").astype(int).to_numpy()
        for v in ["orig", "cond", "marg"]:
            x = g[f"score_{v}"].to_numpy(float)
            lodo_rows.append({"fold": fold, "variant": v, "n": len(g), "auroc": FB.point("auroc", yg, x),
                              "macro_f1": FB.point("macro_f1", yg, x)})
    lodo_t = pd.DataFrame(lodo_rows)
    out = a2_results(paths, rep, "erasure", exploratory)
    written = write_table(per_source, out / "h5b_per_source")
    written += write_table(means, out / "h5b_mean")
    written += write_table(pooled, out / "erasure_rg_pooled")
    written += write_table(lodo_t, out / "erasure_lodo_by_fold")
    md = ("# A2 / E4.3 — apagamento linear da fonte (LEACE)\n\n"
          "`diff` = (queda ID no RG) − (queda OOD no LODO), mesmos itens, média sobre as fontes elegíveis do H3a.\n\n"
          "## Média sobre as fontes\n\n" + to_markdown(means) + "\n## Por fonte\n\n" + to_markdown(per_source)
          + "\n## RG agrupado (AUROC total, dentro e entre fontes)\n\n" + to_markdown(pooled)
          + "\n## LODO por fold\n\n" + to_markdown(lodo_t))
    rp = out / "erasure_report.md"
    rp.write_text(md, encoding="utf-8", newline="\n")
    written.append(rp)
    summary = {r["variant"] + ":" + r["metric"]: {"diff": r["diff"], "ci": [r["ci_low"], r["ci_high"]]}
               for r in mean_rows}
    written.append(write_json(summary, out / "h5b_summary.json"))
    return written, {"h5b": summary}
