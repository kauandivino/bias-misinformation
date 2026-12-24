"""Análises de CPU do adendo A3 sobre as saídas do ajuste fino (importadas por ``a3-integrate``).

1. **Sondas por camada (E4.1·F).** Para cada fold k do RG, as médias por camada do modelo AJUSTADO no
   fold k, com o MESMO procedimento do A2 (sonda ridge, grade de alpha, tarefas de L0, tarefa de
   controle, semente do B4r). As métricas, os IC e os contrastes vêm da função CONGELADA
   ``provbias.e4.probes.probe_metrics``.
2. **Apagamento (E4.3·F, H5b·F).** Para cada fold do RG e do LODO, a última camada (média) do modelo
   ajustado no fold, padronizada no treino; LEACE condicional, marginal e controle aleatório com as
   funções CONGELADAS de ``provbias.e4.erasure``; detector linear reajustado como no A2; estatística
   H5b pela função congelada ``erasure_metrics``.
3. **Comparação pareada TF-IDF × congelado × ajustado** (descritiva; regra de leitura do A1): PSR,
   AUROC dentro/entre fontes e desempenho no RG agrupado; AUROC/macro-F1 do LODO por fold; quedas do
   H3a por fonte; perfil das sondas por camada ajustado − congelado.
4. **Relatório de decisões** (H2·F e H3a·F do avaliador congelado; H5a·F, H5b·F e H5·F pelas funções
   congeladas de ``provbias.e4.report``) e leituras pré-registradas R1–R4.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from provbias.a3.common import results_root
from provbias.a3.integrate import job_dir
from provbias.e4 import boot
from provbias.e4.erasure import (
    _detector,
    _residual,
    cross_cov,
    erasure_metrics,
    fit_leace,
    fit_random,
    max_within_class_cross_cov,
    onehot,
)
from provbias.e4.probes import ID_TASKS, control_labels, id_target, probe_metrics
from provbias.e4.report import h5a, h5b
from provbias.e4.ridge import alpha_grid, fit_select
from provbias.eval import fast_bootstrap as FB
from provbias.eval.metrics import psr
from provbias.eval.permutation import permute_within
from provbias.experiments.common import iter_folds, load_inputs
from provbias.paths import Paths
from provbias.utils.io import read_json, to_markdown, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

def shim(params: dict[str, Any]) -> dict[str, Any]:
    """Parâmetros para reaplicar as funções congeladas do A2 à representação ajustada: mesma
    configuração do A2, outra representação; sondas só em L0 (o detector lê L0)."""
    a2 = dict(params["a2"])
    a2["representation"] = params["a3"]["representation"]
    a2["probe"] = {**a2["probe"], "levels": {"L0": list(params["a2"]["probe"]["levels"]["L0"])}}
    return {**params, "a2": a2}


def _fold(corpus, splits, protocol, fold):
    return next((t, v, s) for f, t, v, s in iter_folds(corpus, splits, protocol) if str(f) == str(fold))


# ----------------------------------------------------------------------------------- 1. sondas
def probe_fold(X_layers: np.ndarray, pos: pd.Series, tr, va, te, fold: str, params: dict, control: pd.Series) -> tuple[pd.DataFrame, list]:
    cfg = params["a2"]["probe"]
    master = int(params["seed"])
    exps = alpha_grid(**cfg["alpha_exponents"])
    tasks = cfg["levels"]["L0"]
    frames, sel = [], []
    for layer in range(X_layers.shape[1]):
        X = X_layers[:, layer, :]
        sc = StandardScaler().fit(X[pos.loc[tr.index].to_numpy()].astype(np.float64))
        ztr, zva, zte = (sc.transform(X[pos.loc[f.index].to_numpy()].astype(np.float64)) for f in (tr, va, te))
        p_ = {k: pd.Series(np.arange(len(f)), index=f.index) for k, f in (("tr", tr), ("va", va), ("te", te))}
        out = pd.DataFrame({"level": "L0", "layer": layer, "fold": fold, "rid": te["rid"].to_numpy()})
        for task in tasks:
            if task in ID_TASKS:
                ys = [id_target(f, task, cfg, control) for f in (tr, va, te)]
                xs = [m[p_[k].loc[y.index].to_numpy()] for m, k, y in zip((ztr, zva, zte), ("tr", "va", "te"), ys, strict=True)]
                r = fit_select(xs[0], ys[0].to_numpy(), xs[1], ys[1].to_numpy(), xs[2], "classify", exps)
                out[task] = pd.Series(r["pred"], index=ys[2].index).reindex(te.index).to_numpy(dtype=object)
            else:
                y_tr = (tr["label"] == "fake").astype(int).to_numpy()
                y_va = (va["label"] == "fake").astype(int).to_numpy()
                kind, weights = "auroc", "balanced"
                if task == "b4r":
                    rng = np.random.default_rng(derive_seed(master, "e2", "main", "RG", fold))
                    y_tr = (permute_within(tr["label"].to_numpy(), tr["source"].to_numpy(), rng) == "fake").astype(int)
                    y_va = (permute_within(va["label"].to_numpy(), va["source"].to_numpy(), rng) == "fake").astype(int)
                elif task == "b2r":
                    prior = tr.groupby("source")["label"].apply(lambda s: float((s == "fake").mean()))
                    y_tr, y_va = tr["source"].map(prior).to_numpy(), va["source"].map(prior).to_numpy()
                    kind, weights = "neg_mse", None
                r = fit_select(ztr, y_tr, zva, y_va, zte, kind, exps, weights=weights)
                out[task] = r["pred"].astype(float)
            sel.append({"level": "L0", "layer": layer, "fold": fold, "task": task, "exponent": r["exponent"],
                        "edge": r["edge"], "val_best": float(np.nanmax(r["val_scores"]))})
        frames.append(out)
    return pd.concat(frames, ignore_index=True), sel


def run_probes_ft(paths: Paths, params: dict, src: Path) -> tuple[list, dict, pd.DataFrame]:
    sp = shim(params)
    rep = sp["a2"]["representation"]
    corpus, splits = load_inputs(paths)
    pos = pd.Series(np.arange(len(corpus)), index=corpus.index)
    control = control_labels(corpus, int(params["seed"]))
    frames, sel = [], []
    for fold in sorted(splits.loc[splits["protocol"] == "RG", "fold"].astype(str).unique()):
        tr, va, te = _fold(corpus, splits, "RG", fold)
        A = np.load(job_dir(src, "RG", fold) / "layers.npy", mmap_mode="r")
        f, s = probe_fold(A, pos, tr, va, te, fold, sp, control)
        frames.append(f)
        sel += s
        log.info("A3 sondas: fold %s concluído", fold)
    preds = pd.concat(frames, ignore_index=True)
    w = [write_parquet(preds, paths.root / "data" / "processed" / "encoders" / rep / "a2" / "probe" / "probe_predictions.parquet")]
    out = paths.root / "results" / "encoders" / rep / "a2" / "probe"
    w += write_table(pd.DataFrame(sel), out / "probe_selection")
    w2, summary = probe_metrics(paths, sp, preds)
    return w + w2, summary, preds


# ----------------------------------------------------------------------------------- 2. apagamento
def erasure_fold_ft(src: Path, params: dict, protocol: str, fold: str) -> dict:
    sp = shim(params)
    cfg = sp["a2"]["erasure"]
    master = int(params["seed"])
    corpus, splits = load_inputs(paths_from(src, params))
    tr, va, te = _fold(corpus, splits, protocol, fold)
    pos = pd.Series(np.arange(len(corpus)), index=corpus.index)
    X = np.load(job_dir(src, protocol, fold) / "last.npy", mmap_mode="r")
    seed = derive_seed(master, "e2", "main", protocol, fold)
    sc = StandardScaler().fit(np.asarray(X[pos.loc[tr.index].to_numpy()], dtype=np.float64))
    ztr, zva, zte = (sc.transform(np.asarray(X[pos.loc[f.index].to_numpy()], dtype=np.float64)) for f in (tr, va, te))
    y_tr, y_va = tr["label"].to_numpy(), va["label"].to_numpy()
    grid = tuple(cfg["c_grid"])
    scores, fits = {}, []

    def run(name, a, b, c, rank=None):
        p, cc, nconv = _detector(a, y_tr, b, y_va, c, grid, seed)
        scores[name] = p
        fits.append({"protocol": protocol, "fold": fold, "variant": name, "C": cc, "convergence_warnings": nconv, "rank": rank})

    run("orig", ztr, zva, zte)
    classes = sorted(tr["source"].unique())
    S = onehot(tr["source"], classes)
    erasers = {"cond": fit_leace(ztr, S, y_tr), "marg": fit_leace(ztr, S)}
    for r in range(int(cfg["n_random"])):
        erasers[f"rand{r}"] = fit_random(ztr, erasers["cond"].rank, np.random.default_rng(
            derive_seed(master, "a3", "erasure", "random", protocol, fold, r)))
    checks = {"protocol": protocol, "fold": fold, "rank_cond": erasers["cond"].rank, "rank_marg": erasers["marg"].rank,
              "within_cov_before": max_within_class_cross_cov(ztr, S, y_tr)}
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
        exps = alpha_grid(**sp["a2"]["probe"]["alpha_exponents"])
        for name, zs in (("orig", (ztr, zva, zte)), ("cond", transformed["cond"]), ("marg", transformed["marg"])):
            r = _residual(zs[0], tr, zs[1], va, zs[2], te, exps, cfg["mlp"], seed, use_mlp=name in cfg["mlp_variants"])
            resid.append({"protocol": protocol, "fold": fold, "variant": name, **r})
    pred = pd.DataFrame({"protocol": protocol, "fold": fold, "rid": te["rid"].to_numpy(),
                         **{f"score_{k}": v for k, v in scores.items()}})
    log.info("A3 apagamento %s/%s: posto cond=%d", protocol, fold, checks["rank_cond"])
    return {"pred": pred, "fits": fits, "resid": resid, "checks": checks}


def paths_from(src: Path, params: dict) -> Paths:
    return Paths(Path(params["_root"]))


def run_erasure_ft(paths: Paths, params: dict, src: Path) -> tuple[list, dict]:
    from joblib import Parallel, delayed

    sp = shim(params)
    rep, cfg = sp["a2"]["representation"], sp["a2"]["erasure"]
    _, splits = load_inputs(paths)
    pr = {**params, "_root": str(paths.root)}
    todo = [(p, f) for p in cfg["protocols"] for f in sorted(splits.loc[splits["protocol"] == p, "fold"].astype(str).unique())]
    res = Parallel(n_jobs=int(cfg["n_jobs"]), backend="loky")(delayed(erasure_fold_ft)(src, pr, p, f) for p, f in todo)
    preds = pd.concat([r["pred"] for r in res], ignore_index=True)
    out = paths.root / "results" / "encoders" / rep / "a2" / "erasure"
    w = [write_parquet(preds, paths.root / "data" / "processed" / "encoders" / rep / "a2" / "erasure" / "erasure_predictions.parquet")]
    w += write_table(pd.DataFrame([x for r in res for x in r["fits"]]), out / "erasure_fits")
    checks = pd.DataFrame([r["checks"] for r in res])
    w += write_table(checks, out / "erasure_checks")
    resid = pd.DataFrame([x for r in res for x in r["resid"]])
    if not resid.empty:
        w += write_table(resid, out / "erasure_residual")
    w2, notes = erasure_metrics(paths, sp, preds)
    return w + w2, {**notes, "max_within_cov_after_cond": float(checks["within_cov_after_cond"].max())}


# ----------------------------------------------------------------------------------- 3. comparação
REPS = ("tfidf", "frozen", "ft")


def _preds(paths: Paths, params: dict) -> dict[str, pd.DataFrame]:
    corpus, _ = load_inputs(paths)
    c = corpus[["rid", "source", "label"]].reset_index(drop=True)
    files = {"tfidf": paths.processed / "predictions" / "e2.parquet",
             "frozen": paths.root / "data" / "processed" / "encoders" / params["a1"]["representation"] / "predictions" / "e2.parquet",
             "ft": paths.root / "data" / "processed" / "encoders" / params["a3"]["representation"] / "predictions" / "e2.parquet"}
    return {k: pd.read_parquet(v).merge(c, on="rid", how="left", validate="many_to_one") for k, v in files.items()}


def _diffs(reps: dict, pts: dict, key) -> list[dict]:
    rows = []
    for a, b in (("ft", "frozen"), ("ft", "tfidf"), ("frozen", "tfidf")):
        lo, hi = boot.ci(reps[(a, *key)] - reps[(b, *key)])
        rows.append({"contrast": f"{a} − {b}", "diff": pts[(a, *key)] - pts[(b, *key)], "ci_low": lo, "ci_high": hi})
    return rows


def compare(paths: Paths, params: dict) -> dict[str, pd.DataFrame]:
    master, nb = int(params["seed"]), int(params["a3"]["n_boot"])
    P = _preds(paths, params)
    rg = {k: v[v["protocol"] == "RG"].set_index("rid") for k, v in P.items()}
    idx = rg["ft"].index
    for k in REPS:
        if set(rg[k].index) != set(idx):
            raise RuntimeError(f"RG: itens diferentes ({k})")
        rg[k] = rg[k].loc[idx]
    base = rg["ft"]
    y = (base["label"] == "fake").astype(int).to_numpy()
    W = FB.stratified_weights((base["source"] + "|" + base["label"]).to_numpy(), nb, derive_seed(master, "a3", "compare", "RG"))
    reps, pts = {}, {}
    for k in REPS:
        for m in ("F1", "B0", "B1", "B4"):
            for met in ("auroc", "macro_f1"):
                s = rg[k][f"score_{m}"].to_numpy(float)
                reps[(k, m, met)] = FB.metric_replicates(met, y, s, W)
                pts[(k, m, met)] = FB.point(met, y, s)
    psr_rows = []
    for prov in ("B1", "B4"):
        for met in ("auroc", "macro_f1"):
            pr, pp = {}, {}
            for k in REPS:
                pp[(k, prov, met)] = psr(pts[(k, "F1", met)], pts[(k, prov, met)], pts[(k, "B0", met)])
                pr[(k, prov, met)] = np.array([psr(a, b, c) for a, b, c in zip(reps[(k, "F1", met)], reps[(k, prov, met)],
                                                                                 reps[(k, "B0", met)], strict=True)])
            row = {"b_prov": prov, "metric": met, **{f"psr_{k}": pp[(k, prov, met)] for k in REPS}}
            for d in _diffs(pr, pp, (prov, met)):
                tag = d["contrast"].replace(" − ", "_minus_")
                row.update({f"{tag}": d["diff"], f"{tag}_ci_low": d["ci_low"], f"{tag}_ci_high": d["ci_high"]})
            psr_rows.append(row)
    det_rows = []
    for m in ("F1", "B4"):
        dec = {k: boot.AucDecomposition(y, rg[k][f"score_{m}"].to_numpy(float), base["source"].to_numpy()) for k in REPS}
        dp = {k: d.point() for k, d in dec.items()}
        dr = {k: d.replicates(W) for k, d in dec.items()}
        for meas in ("auroc", "auc_within", "auc_between"):
            rr = {(k, meas): dr[k][meas] for k in REPS}
            pp = {(k, meas): dp[k][meas] for k in REPS}
            row = {"model": m, "measure": meas, **{k: dp[k][meas] for k in REPS}}
            for d in _diffs(rr, pp, (meas,)):
                tag = d["contrast"].replace(" − ", "_minus_")
                row.update({tag: d["diff"], f"{tag}_ci_low": d["ci_low"], f"{tag}_ci_high": d["ci_high"]})
            det_rows.append(row)
        if m == "F1":
            row = {"model": m, "measure": "macro_f1", **{k: pts[(k, m, "macro_f1")] for k in REPS}}
            for d in _diffs(reps, pts, (m, "macro_f1")):
                tag = d["contrast"].replace(" − ", "_minus_")
                row.update({tag: d["diff"], f"{tag}_ci_low": d["ci_low"], f"{tag}_ci_high": d["ci_high"]})
            det_rows.append(row)
    # LODO por fold (AUROC intrafonte) e quedas do H3a
    min_pc = int(params["hypotheses"]["h3b"]["min_per_class"])
    lo = {k: v[v["protocol"] == "LODO"].set_index("rid") for k, v in P.items()}
    for k in ("tfidf", "frozen"):
        lo[k] = lo[k].loc[lo["ft"].index]
    lrows, lreps = [], {}
    for fold, g in lo["ft"].groupby("fold"):
        yg = (g["label"] == "fake").astype(int).to_numpy()
        minority = int(min(yg.sum(), len(yg) - yg.sum()))
        Wf = FB.stratified_weights(g["label"].to_numpy(), nb, derive_seed(master, "a3", "lodo", fold))
        for met in ("auroc", "macro_f1"):
            r = {k: FB.metric_replicates(met, yg, lo[k].loc[g.index, "score_F1"].to_numpy(float), Wf) for k in REPS}
            p = {k: FB.point(met, yg, lo[k].loc[g.index, "score_F1"].to_numpy(float)) for k in REPS}
            row = {"fold": fold, "metric": met, "n": len(g), "minority": minority, "eligible": minority >= min_pc, **p}
            for a, b in (("ft", "frozen"), ("ft", "tfidf")):
                lo_, hi_ = boot.ci(r[a] - r[b])
                row.update({f"{a}_minus_{b}": p[a] - p[b], f"{a}_minus_{b}_ci_low": lo_, f"{a}_minus_{b}_ci_high": hi_})
                if minority >= min_pc:
                    lreps.setdefault((met, a, b), []).append(r[a] - r[b])
            lrows.append(row)
    lodo_t = pd.DataFrame(lrows)
    lmean = []
    for (met, a, b), lst in lreps.items():
        g = lodo_t[(lodo_t["metric"] == met) & lodo_t["eligible"]]
        lo_, hi_ = boot.ci(np.mean(lst, axis=0))
        lmean.append({"metric": met, "contrast": f"{a} − {b}", "folds": len(lst), a: g[a].mean(), b: g[b].mean(),
                      "diff": g[f"{a}_minus_{b}"].mean(), "ci_low": lo_, "ci_high": hi_})
    h = params["hypotheses"]["h3a"]
    corpus, _ = load_inputs(paths)
    eligible = [s for s, g in corpus.groupby("source")
                if g["label"].value_counts().reindex(["fake", "true"], fill_value=0).min() >= h["min_per_class"]]
    drows = []
    for s in sorted(eligible):
        items = base.index[base["source"] == s]
        ys = (base.loc[items, "label"] == "fake").astype(int).to_numpy()
        Ws = FB.stratified_weights(base.loc[items, "label"].to_numpy(), nb, derive_seed(master, "a3", "h3a", s))
        dr, dp = {}, {}
        for k in REPS:
            a_, b_ = rg[k].loc[items, "score_F1"].to_numpy(float), lo[k].loc[items, "score_F1"].to_numpy(float)
            dr[k] = FB.metric_replicates(h["metric"], ys, a_, Ws) - FB.metric_replicates(h["metric"], ys, b_, Ws)
            dp[k] = FB.point(h["metric"], ys, a_) - FB.point(h["metric"], ys, b_)
        row = {"source": s, **{f"drop_{k}": dp[k] for k in REPS}}
        for a, b in (("ft", "frozen"), ("ft", "tfidf")):
            lo_, hi_ = boot.ci(dr[a] - dr[b])
            row.update({f"{a}_minus_{b}": dp[a] - dp[b], f"{a}_minus_{b}_ci_low": lo_, f"{a}_minus_{b}_ci_high": hi_})
        drows.append(row)
    return {"psr_rg": pd.DataFrame(psr_rows), "detector_rg": pd.DataFrame(det_rows), "lodo_by_fold": lodo_t,
            "lodo_mean": pd.DataFrame(lmean), "h3a_drops": pd.DataFrame(drows)}


def compare_probes(paths: Paths, params: dict, ft_preds: pd.DataFrame) -> pd.DataFrame:
    """Perfil por camada ajustado − congelado (L0), mesmos itens e as MESMAS reamostras do A2."""
    from provbias.e4.probes import ID_TASKS as IDT

    master, nb = int(params["seed"]), int(params["a2"]["n_boot"])
    corpus, _ = load_inputs(paths)
    control = control_labels(corpus, master)
    fr = pd.read_parquet(paths.root / "data" / "processed" / "encoders" / params["a1"]["representation"] / "a2" / "probe"
                     / "probe_predictions.parquet")
    fr = fr[fr["level"] == "L0"]
    base = fr[fr["layer"] == 0].set_index("rid")
    items = corpus.loc[base.index]
    W = FB.stratified_weights((items["source"] + "|" + items["label"]).to_numpy(), nb, derive_seed(master, "a2", "probe", "L0"))
    y = (items["label"] == "fake").astype(int).to_numpy()
    cfg = params["a2"]["probe"]
    rows = []
    for layer in sorted(fr["layer"].unique()):
        g = {"frozen": fr[fr["layer"] == layer].set_index("rid").loc[base.index],
             "ft": ft_preds[ft_preds["layer"] == layer].set_index("rid").loc[base.index]}
        for task in ("src6", "prov5", "genre3", "pair", "veracity", "b4r"):
            if task in IDT:
                truth = id_target(items, task, cfg, control)
                m = base.index.isin(truth.index)
                t = truth.reindex(base.index)[m].to_numpy()
                classes = sorted(set(t))
                r = {k: boot.macro_f1_replicates(t, g[k].loc[m, task].to_numpy(), classes, W[:, m]) for k in g}
                p = {k: boot.macro_f1_point(t, g[k].loc[m, task].to_numpy(), classes) for k in g}
                metric = "macro_f1"
            else:
                d = {k: boot.AucDecomposition(y, g[k][task].to_numpy(float), items["source"].to_numpy()) for k in g}
                r = {k: d[k].replicates(W)["auroc"] for k in g}
                p = {k: d[k].point()["auroc"] for k in g}
                metric = "auroc"
            lo, hi = boot.ci(r["ft"] - r["frozen"])
            rows.append({"layer": int(layer), "task": task, "metric": metric, "frozen": p["frozen"], "ft": p["ft"],
                         "diff": p["ft"] - p["frozen"], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- 4. relatório
def reading(lo: float, hi: float, up: str, down: str, eq: str = "compatível com igualdade") -> str:
    return up if lo > 0 else (down if hi < 0 else eq)


def run_analysis(paths: Paths, params: dict, src: Path) -> tuple[list, dict]:
    written, notes = [], {}
    w, probe_summary, ft_probe = run_probes_ft(paths, params, src)
    written += w
    w, er = run_erasure_ft(paths, params, src)
    written += w
    cmp_ = compare(paths, params)
    cp = compare_probes(paths, params, ft_probe)
    out = results_root(paths, params) / "compare"
    for k, v in cmp_.items():
        written += write_table(v, out / f"compare_{k}")
    written += write_table(cp, out / "compare_probes")
    crit = params["a2"]["criteria"]
    rep_dir = results_root(paths, params)
    hyp_e2 = pd.read_csv(rep_dir / "e2" / "main" / "hypotheses_e2.csv")
    rows = [{"hipotese": f"{r.hipotese}·F", "estimativa": r.estimativa, "ic95": r.ic95, "criterio": r.criterio,
             "decisao": r.decisao} for r in hyp_e2.itertuples()]
    a = h5a(read_json(rep_dir / "a2" / "probe" / "probe_summary.json"), crit)
    b = h5b(read_json(rep_dir / "a2" / "erasure" / "h5b_summary.json"), crit)
    a["hipotese"], b["hipotese"] = "H5a·F", "H5b·F"
    both = ("suportada" if a["decisao"] == b["decisao"] == "suportada"
            else "refutada" if "refutada" in (a["decisao"], b["decisao"]) else "inconclusiva")
    rows += [a, b, {"hipotese": "H5·F", "estimativa": np.nan, "ic95": "", "criterio": "H5a·F e H5b·F", "decisao": both}]
    hyp = pd.DataFrame(rows)
    last = cp[cp["layer"] == cp["layer"].max()].set_index("task")
    psr_b4 = cmp_["psr_rg"].query("b_prov == 'B4' and metric == 'auroc'").iloc[0]
    lm = cmp_["lodo_mean"].query("metric == 'auroc'").set_index("contrast")
    readings = {
        "R1 ajuste fino aumenta a fonte codificada (src6, última camada)": reading(
            last.loc["src6", "ci_low"], last.loc["src6", "ci_high"], "aumenta", "diminui"),
        "R1b idem prov5": reading(last.loc["prov5", "ci_low"], last.loc["prov5", "ci_high"], "aumenta", "diminui"),
        "R2 PSR(B4, AUROC) ajustado − congelado": reading(
            psr_b4["ft_minus_frozen_ci_low"], psr_b4["ft_minus_frozen_ci_high"], "maior com ajuste fino", "menor com ajuste fino"),
        "R2b PSR(B4, AUROC) ajustado − TF-IDF": reading(
            psr_b4["ft_minus_tfidf_ci_low"], psr_b4["ft_minus_tfidf_ci_high"], "maior com ajuste fino", "menor com ajuste fino"),
        "R3 AUROC por fold do LODO ajustado − congelado": reading(
            lm.loc["ft − frozen", "ci_low"], lm.loc["ft − frozen", "ci_high"], "melhor com ajuste fino", "pior com ajuste fino"),
        "R3b AUROC por fold do LODO ajustado − TF-IDF": reading(
            lm.loc["ft − tfidf", "ci_low"], lm.loc["ft − tfidf", "ci_high"], "melhor com ajuste fino", "pior com ajuste fino"),
    }
    seed_sd = read_json(rep_dir / "finetune" / "integrate_summary.json").get("seed_sd", {})
    rp = rep_dir / "report"
    written += write_table(hyp, rp / "hypotheses_a3")
    md = ("# Adendo A3 — decisões e leituras (ajuste fino)\n\n" + to_markdown(hyp)
          + "\n## Leituras pré-registradas\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in readings.items())
          + f"\n\nDP entre sementes (RG fold 0, detector): {seed_sd}\n"
          + "\n## PSR no RG agrupado\n\n" + to_markdown(cmp_["psr_rg"])
          + "\n## Detector e B4 no RG agrupado (AUROC total, dentro e entre fontes)\n\n" + to_markdown(cmp_["detector_rg"])
          + "\n## LODO por fold\n\n" + to_markdown(cmp_["lodo_by_fold"]) + "\n" + to_markdown(cmp_["lodo_mean"])
          + "\n## Quedas do H3a por fonte\n\n" + to_markdown(cmp_["h3a_drops"])
          + "\n## Sondas: ajustado − congelado por camada (L0)\n\n" + to_markdown(cp))
    (rp / "report_a3.md").write_text(md, encoding="utf-8", newline="\n")
    written.append(rp / "report_a3.md")
    notes = {"decisions": dict(zip(hyp["hipotese"], hyp["decisao"], strict=True)), "readings": readings,
             "probe": probe_summary, "erasure_max_within_cov_after_cond": er["max_within_cov_after_cond"]}
    written.append(write_json(notes, rp / "report_a3.json"))
    return written, notes
