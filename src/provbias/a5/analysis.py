"""Análise de CPU do adendo A5 (pré-registro A5 §2.6, §3 e §5) sobre as saídas baixadas da GPU.

1. Importação e verificação (V2–V4): hashes de cada arquivo contra o ``job.json``; cobertura (cada item
   de teste uma vez por método e protocolo); probabilidades finitas em [0, 1]; última camada alinhada ao
   corpus; sanidade do ERM (reexecução no Kaggle × A3, mesma semente).
2. Decisões H7a (AUROC fora da fonte), H7b (AUROC intrafonte no RG, não inferioridade) e H7c (macro-F1
   fora da fonte, limiar 0,5), por método contra o ERM, com IC de Bonferroni (4 métodos) que somam o
   bootstrap estratificado dos itens e a variabilidade entre sementes (réplicas do ERM).
3. Leituras descritivas R1–R7 (codificação da fonte, dependência do escore na fonte, decomposição do
   A4, pior grupo, heterogeneidade por fonte, variabilidade de semente, regra de seleção).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a5.common import a3_reference_ids, folds_for, jobs, processed_root, results_root
from provbias.e4 import boot as EB
from provbias.eval import fast_bootstrap as FB
from provbias.experiments.common import iter_folds, load_inputs
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

SUP, REF, INC = "suportada", "refutada", "inconclusiva"
MODELS = ("erm", "rw", "poe", "adv", "dro")
LABELS = {"erm": "ERM (A3)", "rw": "reponderação", "poe": "PoE (prior da fonte)", "adv": "adversário de fonte",
          "dro": "Group DRO"}


# ----------------------------------------------------------------------------------- 1. importação
def load_job(src: Path, jid: str) -> dict:
    d = src / "jobs" / jid
    f = d / "job.json"
    if not f.exists():
        raise RuntimeError(f"tarefa {jid} não concluída em {src}")
    rec = json.loads(f.read_text(encoding="utf-8"))
    for name, h in rec["sha256"].items():
        if sha256_file(d / name) != h:
            raise RuntimeError(f"{jid}/{name}: SHA-256 difere do registrado na GPU")
    return rec


def _preds(src: Path, jid: str) -> pd.Series:
    p = pd.read_parquet(src / "jobs" / jid / "preds.parquet")
    if not np.isfinite(p["score"]).all() or ((p["score"] < 0) | (p["score"] > 1)).any():
        raise RuntimeError(f"{jid}: probabilidades inválidas")
    if not p["rid"].is_unique:
        raise RuntimeError(f"{jid}: item com mais de uma predição")
    return p.set_index("rid")["score"]


def _jid(model: str, protocol: str, fold: str, r: int = 0) -> tuple[str, str]:
    """(origem, id da tarefa): o ERM com réplica 0 vem do A3; o resto, do A5."""
    if model == "erm" and r == 0:
        return "a3", f"{protocol}_{fold}_F1_r0"
    return "a5", f"{model}_{protocol}_{fold}_r{r}"


def collect(paths: Paths, params: dict[str, Any], src5: Path, src3: Path) -> dict[str, Any]:
    corpus, splits = load_inputs(paths)
    folds = folds_for(params, splits)
    missing = set((params["a5"].get("deviations") or {}).get("missing_jobs") or [])
    exp = [j for j in jobs(params, folds) if j.id not in missing]
    recs5 = {j.id: load_job(src5, j.id) for j in exp}
    recs3 = {jid: load_job(src3, jid) for jid in a3_reference_ids(params, folds)}
    srcs = {"a3": src3, "a5": src5}
    n_rep = int(params["a5"]["matrix"]["erm_replicates"]["n"])
    test = {(p, f): te for p in folds for f, _, _, te in iter_folds(corpus, splits, p) if str(f) in folds[p]}

    def fold_scores(model, protocol, fold, r=0):
        origin, jid = _jid(model, protocol, fold, r)
        s = _preds(srcs[origin], jid)
        te = test[(protocol, fold)]
        if set(s.index) != set(te["rid"]):
            raise RuntimeError(f"{jid}: itens de teste diferem do split")
        return s.loc[te["rid"].to_numpy()]

    c = corpus[["rid", "source", "label"]].copy()
    c.index.name = None                       # índice = rid, sem ambiguidade com a coluna
    c["y"] = (c["label"] == "fake").astype(int)
    rg_parts = []
    for f in folds["RG"]:
        d = c.loc[test[("RG", f)]["rid"].to_numpy()].copy()
        d["fold"] = f
        for m in MODELS:
            d[f"score_{m}"] = fold_scores(m, "RG", f).to_numpy()
        rg_parts.append(d)
    rg = pd.concat(rg_parts)
    if not rg.index.is_unique:
        raise RuntimeError("RG: item em mais de um fold de teste")
    lodo, rep_avail = {}, {}
    for f in folds["LODO"]:
        d = c.loc[test[("LODO", f)]["rid"].to_numpy()].copy()
        if set(d["source"]) != {f}:
            raise RuntimeError(f"LODO {f}: teste com outras fontes")
        for m in MODELS:
            d[f"score_{m}"] = fold_scores(m, "LODO", f).to_numpy()
        rep_avail[f] = [r for r in range(1, n_rep + 1) if f"erm_LODO_{f}_r{r}" not in missing]
        for r in rep_avail[f]:
            d[f"score_erm_r{r}"] = fold_scores("erm", "LODO", f, r).to_numpy()
        lodo[f] = d
    sr = params["a3"]["matrix"]["seed_replicates"]
    f0 = str(sr["fold"])
    seeds_rg = c.loc[test[("RG", f0)]["rid"].to_numpy()].copy()
    for r in range(0, int(sr["n"]) + 1):
        seeds_rg[f"score_r{r}"] = _preds(src3, f"RG_{f0}_F1_r{r}").loc[seeds_rg.index].to_numpy()
    return {"corpus": corpus, "splits": splits, "folds": folds, "rg": rg, "lodo": lodo, "seeds_rg": seeds_rg,
            "recs5": recs5, "recs3": recs3,
            # desvio §7 (réplicas ausentes): referência = só o ERM do A3 (r0); réplicas só para a variância
            "n_rep": 0 if missing else n_rep, "rep_avail": rep_avail, "missing": sorted(missing)}


# ----------------------------------------------------------------------------------- bootstrap
def boot_counts(strata: np.ndarray, n_boot: int, seed: int):
    """Uma réplica por vez, com a MESMA sequência de ``fast_bootstrap.stratified_weights`` (sem guardar
    a matriz n_boot × n)."""
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for _ in range(n_boot):
        w = np.zeros(strata.size, dtype=np.float64)
        for g in groups:
            w[g] = np.bincount(rng.integers(0, g.size, g.size), minlength=g.size)
        yield w


def _ci(v: np.ndarray, level: float) -> tuple[float, float]:
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if not v.size:
        return np.nan, np.nan
    a = (1 - level) / 2
    lo, hi = np.quantile(v, [a, 1 - a])
    return float(lo), float(hi)


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def eta2_source_given_label(z: np.ndarray, src: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    """Fração da variância do escore (logito) DENTRO de cada rótulo explicada pela fonte (η² ponderado)."""
    w = np.ones(len(z)) if w is None else np.asarray(w, dtype=float)
    num = den = 0.0
    for c in (0, 1):
        mc = y == c
        wc, zc, sc = w[mc], z[mc], src[mc]
        if wc.sum() <= 0:
            continue
        mu = np.sum(wc * zc) / wc.sum()
        den += np.sum(wc * (zc - mu) ** 2)
        for s in np.unique(sc):
            ms = sc == s
            ws = wc[ms].sum()
            if ws > 0:
                num += ws * (np.sum(wc[ms] * zc[ms]) / ws - mu) ** 2
    return float(num / den) if den > 0 else np.nan


def worst_group(y: np.ndarray, p: np.ndarray, groups: np.ndarray, min_group: int, w: np.ndarray | None = None) -> float:
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    ok = (np.asarray(p) >= 0.5).astype(int) == y
    accs = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= min_group and w[m].sum() > 0:
            accs.append(float(np.sum(w[m] * ok[m]) / w[m].sum()))
    return min(accs) if accs else np.nan


# ----------------------------------------------------------------------------------- 2. estatísticas
def lodo_stats(lodo: dict[str, pd.DataFrame], eligible: list[str], n_rep: int, n_boot: int, master: int,
               min_group: int) -> dict[str, Any]:
    """Por fonte elegível: AUROC e macro-F1 (limiar 0,5) de cada modelo e das réplicas do ERM, pontual e
    por réplica de bootstrap (estratificado por rótulo; semente ("a5", "boot", "LODO", fonte))."""
    cols = [f"score_{m}" for m in MODELS] + [f"score_erm_r{r}" for r in range(1, n_rep + 1)]
    names = list(MODELS) + [f"erm_r{r}" for r in range(1, n_rep + 1)]
    out = {"auroc": {}, "macro_f1": {}, "point": {}}
    for s in eligible:
        d = lodo[s]
        y = d["y"].to_numpy()
        S = {n: d[c].to_numpy(float) for n, c in zip(names, cols, strict=True)}
        preps = {n: FB._AucPrep(y, v) for n, v in S.items()}
        A = np.empty((n_boot, len(names)))
        F = np.empty((n_boot, len(names)))
        for b, w in enumerate(boot_counts(y, n_boot, derive_seed(master, "a5", "boot", "LODO", s))):
            for j, n in enumerate(names):
                A[b, j] = preps[n].auc(w)
                F[b, j] = FB.weighted_macro_f1(y, S[n], w)
        out["auroc"][s] = pd.DataFrame(A, columns=names)
        out["macro_f1"][s] = pd.DataFrame(F, columns=names)
        out["point"][s] = {n: {"auroc": FB.point("auroc", y, v), "macro_f1": FB.point("macro_f1", y, v)}
                           for n, v in S.items()}
    # pior grupo (fonte retida × rótulo), juntando as fontes elegíveis
    allf = pd.concat([lodo[s] for s in eligible])
    g = (allf["source"] + "|" + allf["label"]).to_numpy()
    yv = allf["y"].to_numpy()
    out["worst_group"] = {n: worst_group(yv, allf[c].to_numpy(), g, min_group) for n, c in zip(names, cols, strict=True)}
    return out


def rg_stats(rg: pd.DataFrame, n_boot: int, master: int, min_group: int) -> dict[str, Any]:
    """RG: AUROC intrafonte por fold (H7b: média dos folds) e, no conjunto agrupado, AUROC total/dentro/
    entre fontes, macro-F1, η² da fonte no logito e pior grupo. Estratos fold × fonte × rótulo; semente
    ("a5", "boot", "RG")."""
    rg = rg.sort_values(["fold", "rid"], kind="mergesort")
    y = rg["y"].to_numpy()
    src = rg["source"].to_numpy()
    folds = sorted(rg["fold"].unique())
    fidx = {f: np.flatnonzero(rg["fold"].to_numpy() == f) for f in folds}
    grp = (rg["source"] + "|" + rg["label"]).to_numpy()
    S = {m: rg[f"score_{m}"].to_numpy(float) for m in MODELS}
    Z = {m: logit(v) for m, v in S.items()}
    dec_f = {m: {f: EB.AucDecomposition(y[i], S[m][i], src[i]) for f, i in fidx.items()} for m in MODELS}
    dec = {m: EB.AucDecomposition(y, S[m], src) for m in MODELS}
    keys = ("within_fold_mean", "auroc", "auc_within", "auc_between", "w_within", "macro_f1", "eta2", "worst_group")

    def evaluate(w):
        r = {}
        for m in MODELS:
            e = dec[m].evaluate(w)
            r[m] = {"within_fold_mean": float(np.mean([dec_f[m][f].evaluate(w[i])["auc_within"] for f, i in fidx.items()])),
                    "auroc": e["auroc"], "auc_within": e["auc_within"], "auc_between": e["auc_between"],
                    "w_within": e["w_within"], "macro_f1": FB.weighted_macro_f1(y, S[m], w),
                    "eta2": eta2_source_given_label(Z[m], src, y, w), "worst_group": worst_group(y, S[m], grp, min_group, w)}
        return r

    point = evaluate(np.ones(len(y)))
    reps = {m: {k: np.empty(n_boot) for k in keys} for m in MODELS}
    strata = (rg["fold"].astype(str) + "|" + grp).to_numpy()
    for b, w in enumerate(boot_counts(strata, n_boot, derive_seed(master, "a5", "boot", "RG"))):
        r = evaluate(w)
        for m in MODELS:
            for k in keys:
                reps[m][k][b] = r[m][k]
    return {"point": point, "reps": reps, "n_folds": len(folds)}


def seed_variance(lodo_pt: dict[str, dict], eligible: list[str], n_rep: int, seeds_rg: pd.DataFrame) -> dict[str, Any]:
    """Variâncias entre sementes do ERM: por fonte no LODO (r0 do A3 + réplicas do A5) e no RG fold 0
    (as três sementes do A3), na estatística de cada hipótese."""
    names = ["erm"] + [f"erm_r{r}" for r in range(1, n_rep + 1)]
    var = {met: {s: float(np.var([lodo_pt[s][n][met] for n in names], ddof=1)) for s in eligible}
           for met in ("auroc", "macro_f1")}
    y = seeds_rg["y"].to_numpy()
    src = seeds_rg["source"].to_numpy()
    rcols = [c for c in seeds_rg.columns if c.startswith("score_r")]
    within = [EB.AucDecomposition(y, seeds_rg[c].to_numpy(float), src).point()["auc_within"] for c in rcols]
    return {"lodo": var, "rg_fold_within": float(np.var(within, ddof=1)), "rg_fold_within_values": within,
            "n_seeds_lodo": len(names), "n_seeds_rg": len(rcols)}


def seed_variance_pooled(lodo: dict[str, pd.DataFrame], rep_avail: dict[str, list[int]], eligible: list[str],
                         seeds_rg: pd.DataFrame) -> dict[str, Any]:
    """Desvio §7: sem as réplicas completas, a variância entre sementes do ERM no LODO é AGRUPADA (média
    das variâncias amostrais das fontes que têm ≥ 2 sementes: r0 do A3 + réplicas do A5) e aplicada a
    todas as fontes elegíveis."""
    per, used = {"auroc": {}, "macro_f1": {}}, []
    for s in eligible:
        names = ["score_erm"] + [f"score_erm_r{r}" for r in rep_avail.get(s, [])]
        if len(names) < 2:
            continue
        used.append(s)
        y = lodo[s]["y"].to_numpy()
        for met in per:
            per[met][s] = float(np.var([FB.point(met, y, lodo[s][c].to_numpy(float)) for c in names], ddof=1))
    if not used:
        raise RuntimeError("nenhuma fonte com ≥ 2 sementes do ERM: variância de semente inestimável")
    pooled = {met: float(np.mean(list(v.values()))) for met, v in per.items()}
    y = seeds_rg["y"].to_numpy()
    src = seeds_rg["source"].to_numpy()
    rcols = [c for c in seeds_rg.columns if c.startswith("score_r")]
    within = [EB.AucDecomposition(y, seeds_rg[c].to_numpy(float), src).point()["auc_within"] for c in rcols]
    return {"lodo": {met: {s: pooled[met] for s in eligible} for met in per}, "lodo_per_source": per,
            "lodo_pooled": pooled, "lodo_sources_used": used,
            "rg_fold_within": float(np.var(within, ddof=1)), "rg_fold_within_values": within,
            "n_seeds_lodo": {s: 1 + len(rep_avail.get(s, [])) for s in eligible}, "n_seeds_rg": len(rcols)}


def hypothesis_rows(params: dict[str, Any], ls: dict, rs: dict, sv: dict, eligible: list[str],
                    n_rep_ref: int | None = None) -> tuple[pd.DataFrame, dict]:
    a = params["a5"]
    h = a["hypotheses"]
    alpha = float(a["analysis"]["alpha"])
    methods = list(a["matrix"]["methods"])
    level = 1 - alpha / len(methods)              # Bonferroni nos 4 métodos
    master = int(params["seed"])
    n_rep = 1 + (int(a["matrix"]["erm_replicates"]["n"]) if n_rep_ref is None else int(n_rep_ref))
    ref_names = ["erm"] + [f"erm_r{r}" for r in range(1, n_rep)]
    S = len(eligible)
    nF = int(rs["n_folds"])
    rows, draws = [], {}
    for hid, met in (("H7a", "auroc"), ("H7c", "macro_f1")):
        cfg = h[hid.lower()]
        mean_rep = {n: np.mean([ls[met][s][n].to_numpy() for s in eligible], axis=0)
                    for n in list(MODELS) + ref_names[1:]}
        mean_pt = {n: float(np.mean([ls["point"][s][n][met] for s in eligible])) for n in list(MODELS) + ref_names[1:]}
        ref_rep = np.mean([mean_rep[n] for n in ref_names], axis=0)
        ref_pt = float(np.mean([mean_pt[n] for n in ref_names]))
        v_seed = float(np.sum([sv["lodo"][met][s] for s in eligible]) / S ** 2 * (1 + 1 / n_rep))
        for m in methods:
            d = mean_rep[m] - ref_rep
            eps = np.random.default_rng(derive_seed(master, "a5", "seed_noise", hid, m)).normal(0, np.sqrt(v_seed), d.size)
            tot = d + eps
            lo, hi = _ci(tot, level)
            lo_b, hi_b = _ci(d, level)
            pt = mean_pt[m] - ref_pt
            sesoi = float(cfg["sesoi"])
            dec = SUP if (pt >= sesoi and lo > 0) else (REF if hi < sesoi else INC)
            rows.append({"hipotese": f"{hid}·{m}", "metodo": m, "estatistica":
                         f"Δ {'AUROC' if met == 'auroc' else 'macro-F1 (0,5)'} fora da fonte (média de {S} fontes), método − ERM",
                         "metodo_valor": mean_pt[m], "erm_valor": ref_pt, "estimativa": pt, "ic_low": lo, "ic_high": hi,
                         "ic_low_so_itens": lo_b, "ic_high_so_itens": hi_b, "dp_semente": float(np.sqrt(v_seed)),
                         "nivel": level, "criterio": f">= {sesoi} e IC inf > 0; refutação se IC sup < {sesoi}", "decisao": dec})
            draws[(hid, m)] = tot
    cfg = h["h7b"]
    v_seed = 2.0 * sv["rg_fold_within"] / nF
    ref_rep = rs["reps"]["erm"]["within_fold_mean"]
    for m in methods:
        d = rs["reps"][m]["within_fold_mean"] - ref_rep
        eps = np.random.default_rng(derive_seed(master, "a5", "seed_noise", "H7b", m)).normal(0, np.sqrt(v_seed), d.size)
        tot = d + eps
        lo, hi = _ci(tot, level)
        lo_b, hi_b = _ci(d, level)
        pt = rs["point"][m]["within_fold_mean"] - rs["point"]["erm"]["within_fold_mean"]
        mg = float(cfg["margin"])
        dec = SUP if lo >= -mg else (REF if hi < -mg else INC)
        rows.append({"hipotese": f"H7b·{m}", "metodo": m,
                     "estatistica": f"Δ AUROC intrafonte no RG (média de {nF} folds), método − ERM (não inferioridade)",
                     "metodo_valor": rs["point"][m]["within_fold_mean"], "erm_valor": rs["point"]["erm"]["within_fold_mean"],
                     "estimativa": pt, "ic_low": lo, "ic_high": hi, "ic_low_so_itens": lo_b, "ic_high_so_itens": hi_b,
                     "dp_semente": float(np.sqrt(v_seed)), "nivel": level,
                     "criterio": f"IC inf >= −{mg}; refutação se IC sup < −{mg}", "decisao": dec})
        draws[("H7b", m)] = tot
    H = pd.DataFrame(rows)
    H["_h"] = H["hipotese"].str.slice(0, 3)
    H["_m"] = H["metodo"].map({m: i for i, m in enumerate(methods)})
    H = H.sort_values(["_h", "_m"], kind="mergesort").drop(columns=["_h", "_m"]).reset_index(drop=True)
    eff = []
    for m in methods:
        dec = dict(zip(H["hipotese"], H["decisao"], strict=True))
        a_, b_ = dec[f"H7a·{m}"], dec[f"H7b·{m}"]
        e = SUP if (a_ == SUP and b_ == SUP) else (REF if (a_ == REF or b_ == REF) else INC)
        eff.append({"metodo": m, "H7a": a_, "H7b": b_, "H7c": dec[f"H7c·{m}"], "mitigacao_efetiva": e})
    return H, {"effective": pd.DataFrame(eff), "draws": draws}


def sensitivity_reference(params: dict[str, Any], ls: dict, sv: dict, eligible: list[str], n_rep: int) -> pd.DataFrame:
    """S1 (descritiva): H7a/H7c com o ERM de referência formado SÓ pelas réplicas rodadas no ambiente do
    A5 (r1, r2), sem o ajuste do A3. Protege contra diferença de ambiente entre as sessões do Kaggle."""
    if n_rep < 1:
        return pd.DataFrame()
    master = int(params["seed"])
    methods = list(params["a5"]["matrix"]["methods"])
    level = 1 - float(params["a5"]["analysis"]["alpha"]) / len(methods)
    ref_names = [f"erm_r{r}" for r in range(1, n_rep + 1)]
    S = len(eligible)
    rows = []
    for hid, met in (("H7a", "auroc"), ("H7c", "macro_f1")):
        ref = np.mean([np.mean([ls[met][s][n].to_numpy() for s in eligible], axis=0) for n in ref_names], axis=0)
        ref_pt = float(np.mean([np.mean([ls["point"][s][n][met] for s in eligible]) for n in ref_names]))
        v = float(np.sum([sv["lodo"][met][s] for s in eligible]) / S ** 2 * (1 + 1 / len(ref_names)))
        for m in methods:
            d = np.mean([ls[met][s][m].to_numpy() for s in eligible], axis=0) - ref
            eps = np.random.default_rng(derive_seed(master, "a5", "seed_noise", "S1", hid, m)).normal(0, np.sqrt(v), d.size)
            lo, hi = _ci(d + eps, level)
            pt = float(np.mean([ls["point"][s][m][met] for s in eligible])) - ref_pt
            rows.append({"hipotese": f"{hid}·{m}", "referencia": "ERM só no ambiente do A5 (" + ", ".join(ref_names) + ")",
                         "estimativa": pt, "ic_low": lo, "ic_high": hi, "nivel": level})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- 3. leituras
def per_source(ls: dict, sv: dict, eligible: list[str], n_rep: int, master: int) -> pd.DataFrame:
    """R5: Δ por fonte (método − média das sementes do ERM), IC 95% com ruído de semente da fonte."""
    rows = []
    ref_names = ["erm"] + [f"erm_r{r}" for r in range(1, n_rep + 1)]
    for s in eligible:
        for met in ("auroc", "macro_f1"):
            R = ls[met][s]
            ref = R[ref_names].mean(axis=1).to_numpy()
            ref_pt = float(np.mean([ls["point"][s][n][met] for n in ref_names]))
            v = sv["lodo"][met][s] * (1 + 1 / len(ref_names))
            for m in MODELS[1:]:
                d = R[m].to_numpy() - ref
                eps = np.random.default_rng(derive_seed(master, "a5", "seed_noise", "R5", s, met, m)).normal(0, np.sqrt(v), d.size)
                lo, hi = _ci(d + eps, 0.95)
                pt = ls["point"][s][m][met] - ref_pt
                rows.append({"fonte": s, "metrica": met, "metodo": m, "metodo_valor": ls["point"][s][m][met],
                             "erm_media_sementes": ref_pt, "dp_semente_erm": float(np.sqrt(sv["lodo"][met][s])),
                             "delta": pt, "ic_low": lo, "ic_high": hi,
                             "leitura": "melhora" if lo > 0 else ("piora" if hi < 0 else "compatível com igualdade")})
    return pd.DataFrame(rows)


def rg_table(rs: dict) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        for k, v in rs["point"][m].items():
            r = {"metodo": m, "medida": k, "valor": v}
            if m != "erm":
                d = rs["reps"][m][k] - rs["reps"]["erm"][k]
                lo, hi = _ci(d, 0.95)
                r.update({"delta_vs_erm": v - rs["point"]["erm"][k], "ic_low": lo, "ic_high": hi,
                          "leitura": "difere" if (lo > 0 or hi < 0) else "compatível com igualdade"})
            rows.append(r)
    return pd.DataFrame(rows)


def probes(paths: Paths, params: dict[str, Any], col: dict, src5: Path, src3: Path, master: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R1: decodificação da fonte (src6) e tarefa de controle na última camada (média), RG, mesmo
    procedimento de sonda do A2/A3 (``a3.analysis.probe_fold``)."""
    from provbias.a3.analysis import probe_fold, shim
    from provbias.e4.probes import control_labels

    corpus, splits = col["corpus"], col["splits"]
    sp = shim(params)
    sp["a2"]["probe"] = {**sp["a2"]["probe"], "levels": {"L0": list(params["a5"]["analysis"]["probe_tasks"])}}
    pos = pd.Series(np.arange(len(corpus)), index=corpus.index)
    control = control_labels(corpus, master)
    frames = []
    for f, tr, va, te in iter_folds(corpus, splits, "RG"):
        f = str(f)
        if f not in col["folds"]["RG"]:
            continue
        for m in MODELS:
            src, jid = (src3, f"RG_{f}_F1_r0") if m == "erm" else (src5, f"{m}_RG_{f}_r0")
            X = np.load(src / "jobs" / jid / "last.npy", mmap_mode="r")
            fr, _ = probe_fold(np.asarray(X)[:, None, :], pos, tr, va, te, f, sp, control)
            fr["model"] = m
            frames.append(fr)
        log.info("A5 sondas: fold %s concluído", f)
    P = pd.concat(frames, ignore_index=True)
    P["source"] = corpus["source"].loc[P["rid"].to_numpy()].to_numpy()
    P["control_true"] = control.loc[P["rid"]].to_numpy()
    tasks = list(params["a5"]["analysis"]["probe_tasks"])
    classes = sorted(corpus["source"].unique())
    nb = int(params["a5"]["analysis"]["n_boot_probe"])
    rows = []
    base = P[P["model"] == "erm"].sort_values("rid")
    strata = (base["source"] + "|" + base["fold"].astype(str)).to_numpy()
    arr = {}
    for m in MODELS:
        d = P[P["model"] == m].sort_values("rid")
        if not np.array_equal(d["rid"].to_numpy(), base["rid"].to_numpy()):
            raise RuntimeError(f"sondas: itens de teste diferentes ({m})")
        for t in tasks:
            arr[(m, t)] = ((d["source"] if t == "src6" else d["control_true"]).to_numpy(), d[t].to_numpy())
    reps = {k: np.empty(nb) for k in arr}
    pts = {k: EB.macro_f1_point(tt, pp, classes) for k, (tt, pp) in arr.items()}
    for b, w in enumerate(boot_counts(strata, nb, derive_seed(master, "a5", "boot", "probe"))):
        for k, (tt, pp) in arr.items():
            reps[k][b] = EB.macro_f1_replicates(tt, pp, classes, w[None, :])[0]
    for m in MODELS:
        reps[(m, "sel")] = reps[(m, "src6")] - reps[(m, "control")] if "control" in tasks else reps[(m, "src6")]
        pts[(m, "sel")] = pts[(m, "src6")] - pts.get((m, "control"), 0.0)
    for m in MODELS:
        for t in [*tasks, "sel"]:
            r = {"metodo": m, "tarefa": {"sel": "seletividade (src6 − controle)"}.get(t, t), "macro_f1": pts[(m, t)]}
            lo, hi = _ci(reps[(m, t)], 0.95)
            r.update({"ic_low": lo, "ic_high": hi})
            if m != "erm":
                dl, dh = _ci(reps[(m, t)] - reps[("erm", t)], 0.95)
                r.update({"delta_vs_erm": pts[(m, t)] - pts[("erm", t)], "delta_ic_low": dl, "delta_ic_high": dh,
                          "leitura": "difere" if (dl > 0 or dh < 0) else "compatível com igualdade"})
            rows.append(r)
    return pd.DataFrame(rows), P


def decomposition(paths: Paths, params: dict[str, Any], col: dict, eligible: list[str]) -> dict[str, Any]:
    """R3: decomposição do A4 (limiar × ranqueamento, K2@50), mesmo motor e mesmas sementes do A4."""
    from joblib import Parallel, delayed

    from provbias.a4.engine import Cfg, run_source
    from provbias.a4.report import aggregate, contrasts, derive, summarize

    cfg = Cfg.from_params(params)
    rg = col["rg"]
    data = {}
    for s in eligible:
        d = col["lodo"][s].sort_values("rid", kind="mergesort")
        r = rg.loc[d["rid"].to_numpy()]
        data[s] = (d["y"].to_numpy(), {m: (r[f"score_{m}"].to_numpy(float), d[f"score_{m}"].to_numpy(float)) for m in MODELS})
    res = Parallel(n_jobs=int(params["a5"]["analysis"]["n_jobs"]))(
        delayed(run_source)(y, sc, s, cfg) for s, (y, sc) in data.items())
    long = pd.DataFrame([r for rows in res for r in rows])
    D = derive(aggregate(long, eligible), cfg.k_grid)
    k = int(cfg.k_main)
    qs = ["drop", "rank_drop", "thr_component", "share_thr", "ID_FIX", "ID_O2", "OOD_FIX", "OOD_O2", f"OOD_K2@{k}",
          "oracle_gain", f"G_K2@{k}"]
    S = summarize(D[qs])
    C = contrasts(D, [(m, "erm") for m in MODELS[1:]], qs)
    return {"long": long, "summary": S, "contrasts": C}


def check_a4(long: pd.DataFrame, paths: Paths, tol: float = 1e-9) -> dict[str, Any]:
    """V5: as linhas do ERM coincidem com as do modelo ajustado no A4 (mesmo motor, mesmas sementes)."""
    f = paths.root / "data" / "processed" / "a4" / "replicates.parquet"
    if not f.exists():
        return {"ok": None, "nota": "replicates.parquet do A4 ausente; verificação não feita"}
    a4 = pd.read_parquet(f)
    a4 = a4[a4["model"] == "ft"].drop(columns="model")
    mine = long[long["model"] == "erm"].drop(columns="model")
    m = mine.merge(a4, on=["source", "metric", "rep"], how="left", suffixes=("", "_a4"))
    both = m["value"].notna() & m["value_a4"].notna()
    diff = (m.loc[both, "value"] - m.loc[both, "value_a4"]).abs()
    nan_mismatch = int((m["value"].isna() != m["value_a4"].isna()).sum())
    return {"ok": bool(diff.max() <= tol and nan_mismatch == 0 and m["value_a4"].notna().any()),
            "max_abs_diff": float(diff.max()) if len(diff) else np.nan, "n": int(len(m)), "nan_mismatch": nan_mismatch}


def sanity(params: dict[str, Any], col: dict, src5: Path, src3: Path) -> pd.DataFrame:
    """V4: a reexecução do ERM no Kaggle (mesma semente do A3) reproduz o A3 no mesmo teste."""
    tol = params["a5"]["sanity"]
    c = col["corpus"].set_index("rid")
    rows = []
    for s in params["a5"]["matrix"]["erm_sanity"]:
        p, f = s["protocol"], str(s["fold"])
        a = _preds(src3, f"{p}_{f}_F1_r0")
        b = _preds(src5, f"erm_{p}_{f}_r0").loc[a.index]
        y = (c.loc[a.index, "label"] == "fake").astype(int).to_numpy()
        da = abs(FB.point("auroc", y, b.to_numpy()) - FB.point("auroc", y, a.to_numpy()))
        dm = abs(FB.point("macro_f1", y, b.to_numpy()) - FB.point("macro_f1", y, a.to_numpy()))
        rows.append({"tarefa": f"{p}_{f}", "auroc_a3": FB.point("auroc", y, a.to_numpy()),
                     "auroc_a5": FB.point("auroc", y, b.to_numpy()), "abs_delta_auroc": da, "abs_delta_macro_f1": dm,
                     "max_abs_delta_score": float((a - b).abs().max()), "pearson": float(np.corrcoef(a, b)[0, 1]),
                     "epoca_a3": col["recs3"][f"{p}_{f}_F1_r0"]["best_epoch"],
                     "epoca_a5": col["recs5"][f"erm_{p}_{f}_r0"]["best_epoch"],
                     "ok": bool(da <= float(tol["max_abs_auroc"]) and dm <= float(tol["max_abs_macro_f1"]))})
    return pd.DataFrame(rows)


def check_representations(col: dict, src5: Path) -> dict[str, bool]:
    order = col["corpus"].index.to_numpy()
    out = {}
    for jid, r in col["recs5"].items():
        if r["job"]["store"] != "last":
            continue
        d = src5 / "jobs" / jid
        rid = pd.read_parquet(d / "rids.parquet")["rid"].to_numpy()
        X = np.load(d / "last.npy", mmap_mode="r")
        out[jid] = bool(np.array_equal(rid, order) and X.shape[0] == len(order) and np.isfinite(X).all())
        if not out[jid]:
            raise RuntimeError(f"{jid}: última camada desalinhada ou não finita")
    return out


def training_table(col: dict) -> pd.DataFrame:
    rows = []
    for jid, r in col["recs5"].items():
        cur = r["attempts"][-1]["curve"]
        ch = cur[r["best_epoch"] - 1]
        rows.append({"tarefa": jid, "metodo": r["job"]["method"], "protocolo": r["job"]["protocol"], "fold": r["job"]["fold"],
                     "replica": r["job"]["replicate"], "tentativas": len(r["attempts"]), "degenerada": r["degenerate"],
                     "epoca": r["best_epoch"], "val_macro_f1": r["best_val_macro_f1"],
                     "val_pior_grupo": ch.get("val_worst_group_acc"), "adv_val_acc_bal": ch.get("adv_val_balanced_acc"),
                     "adv_acaso": 1.0 / len(r["info"]["sources"]) if r["job"]["method"] == "adv" else None,
                     "treino_min": r["train_seconds"] / 60, "gpu": r["env"].get("gpu"), "worker": r.get("worker")})
    return pd.DataFrame(rows)


def selection_rule(params: dict[str, Any], col: dict, src5: Path, eligible: list[str], ls: dict, rs: dict) -> pd.DataFrame:
    """R7 (exploratória): época escolhida pelo pior grupo na validação em vez do macro-F1."""
    rows = []
    n_rep = col["n_rep"]
    ref_names = ["erm"] + [f"erm_r{r}" for r in range(1, n_rep + 1)]
    ref = {met: float(np.mean([np.mean([ls["point"][s][n][met] for s in eligible]) for n in ref_names]))
           for met in ("auroc", "macro_f1")}
    for m in params["a5"]["matrix"]["methods"]:
        lod = {"auroc": [], "macro_f1": []}
        changed = 0
        for s in eligible:
            rec = col["recs5"][f"{m}_LODO_{s}_r0"]
            cur = rec["attempts"][-1]["curve"]
            e = int(np.nanargmax([c["val_worst_group_acc"] for c in cur])) + 1
            changed += int(e != rec["best_epoch"])
            pe = pd.read_parquet(src5 / "jobs" / f"{m}_LODO_{s}_r0" / "preds_epochs.parquet")
            pe = pe[pe["epoch"] == e].set_index("rid").loc[col["lodo"][s]["rid"].to_numpy()]
            y = col["lodo"][s]["y"].to_numpy()
            for met in lod:
                lod[met].append(FB.point(met, y, pe["score"].to_numpy()))
        within = []
        for f in col["folds"]["RG"]:
            rec = col["recs5"][f"{m}_RG_{f}_r0"]
            cur = rec["attempts"][-1]["curve"]
            e = int(np.nanargmax([c["val_worst_group_acc"] for c in cur])) + 1
            changed += int(e != rec["best_epoch"])
            pe = pd.read_parquet(src5 / "jobs" / f"{m}_RG_{f}_r0" / "preds_epochs.parquet")
            d = col["rg"][col["rg"]["fold"] == f]
            sc = pe[pe["epoch"] == e].set_index("rid").loc[d["rid"].to_numpy(), "score"].to_numpy()
            within.append(EB.AucDecomposition(d["y"].to_numpy(), sc, d["source"].to_numpy()).point()["auc_within"])
        rows.append({"metodo": m, "regra": "pior grupo na validação", "tarefas_com_outra_epoca": changed,
                     "lodo_auroc_media": float(np.mean(lod["auroc"])), "delta_auroc_vs_erm": float(np.mean(lod["auroc"])) - ref["auroc"],
                     "lodo_macro_f1_media": float(np.mean(lod["macro_f1"])),
                     "delta_macro_f1_vs_erm": float(np.mean(lod["macro_f1"])) - ref["macro_f1"],
                     "rg_intrafonte_media": float(np.mean(within)),
                     "delta_intrafonte_vs_erm": float(np.mean(within)) - rs["point"]["erm"]["within_fold_mean"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- figuras
BLUE, GRAY, INK, INK2 = "#257de0", "#8a8a8a", "#191919", "#666666"


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c8c8c8")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def fig_decisions(H: pd.DataFrame, params: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = params["a5"]["hypotheses"]
    methods = list(params["a5"]["matrix"]["methods"])
    panels = (("H7a", "Δ AUROC fora da fonte", h["h7a"]["sesoi"]), ("H7b", "Δ AUROC intrafonte (RG)", -h["h7b"]["margin"]),
              ("H7c", "Δ macro-F1 fora da fonte (0,5)", h["h7c"]["sesoi"]))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
    for ax, (hid, title, thr) in zip(axes, panels, strict=True):
        d = H[H["hipotese"].str.startswith(hid)].set_index("metodo").loc[methods]
        yy = np.arange(len(methods))[::-1]
        ax.errorbar(d["estimativa"], yy, xerr=[d["estimativa"] - d["ic_low"], d["ic_high"] - d["estimativa"]], fmt="o",
                    color=BLUE, ms=6, elinewidth=1.6, capsize=0)
        for yi, (_, r) in zip(yy, d.iterrows(), strict=True):
            ax.text(r["ic_high"], yi + 0.22, f"{r['estimativa']:+.3f} ({r['decisao']})", fontsize=7, color=INK, ha="right")
        ax.axvline(0, color="#c8c8c8", lw=1)
        ax.axvline(thr, color=GRAY, ls="--", lw=1)
        ax.set_title(f"{hid}: {title}", fontsize=9, color=INK)
        ax.set_yticks(yy)
        ax.set_yticklabels([LABELS[m] for m in methods], fontsize=8)
        ax.set_ylim(-0.6, len(methods) - 0.4)
        _style(ax)
    fig.text(0.5, -0.02, "método − ERM; IC de Bonferroni (4 métodos) com bootstrap dos itens + variabilidade entre sementes; "
             "tracejado = limiar de decisão", ha="center", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_sources(R: pd.DataFrame, eligible: list[str], out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = [m for m in MODELS[1:] if m in set(R["metodo"])]
    fig, axes = plt.subplots(1, len(eligible), figsize=(2.6 * len(eligible), 2.6), sharey=True, sharex=True)
    for ax, s in zip(np.atleast_1d(axes), eligible, strict=True):
        d = R[(R["fonte"] == s) & (R["metrica"] == "auroc")].set_index("metodo").loc[methods]
        yy = np.arange(len(methods))[::-1]
        ax.errorbar(d["delta"], yy, xerr=[d["delta"] - d["ic_low"], d["ic_high"] - d["delta"]], fmt="o", color=BLUE,
                    ms=5, elinewidth=1.4, capsize=0)
        ax.axvline(0, color="#c8c8c8", lw=1)
        ax.set_title(f"{s}\nERM {d['erm_media_sementes'].iloc[0]:.3f} (dp {d['dp_semente_erm'].iloc[0]:.3f})", fontsize=8, color=INK)
        ax.set_yticks(yy)
        ax.set_yticklabels([LABELS[m] for m in methods], fontsize=8)
        _style(ax)
    fig.text(0.5, -0.03, "Δ AUROC fora da fonte (método − média das sementes do ERM); IC 95% com variabilidade de semente da fonte",
             ha="center", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------- execução
def run_analysis(paths: Paths, params: dict[str, Any], src5: Path, src3: Path) -> tuple[list, dict]:
    a = params["a5"]
    out = Path(params.get("_a5_out") or results_root(paths))
    proc = processed_root(paths) / ("exploratory" if params.get("_a5_out") else "")
    master = int(params["seed"])
    nb = int(a["analysis"]["n_boot"])
    mg = int(a["analysis"]["min_group_test"])
    col = collect(paths, params, src5, src3)
    reps_ok = check_representations(col, src5)
    eligible = sorted(s for s, d in col["lodo"].items()
                      if min(int(d["y"].sum()), int((1 - d["y"]).sum())) >= int(a["analysis"]["min_per_class"]))
    log.info("A5: fontes elegíveis no LODO: %s", eligible)
    ls = lodo_stats(col["lodo"], eligible, col["n_rep"], nb, master, mg)
    rs = rg_stats(col["rg"], nb, master, mg)
    if col["missing"]:
        log.warning("A5: DESVIO §7 — tarefas ausentes %s; referência = ERM do A3; variância de semente agrupada",
                    col["missing"])
        sv = seed_variance_pooled(col["lodo"], col["rep_avail"], eligible, col["seeds_rg"])
    else:
        sv = seed_variance(ls["point"], eligible, col["n_rep"], col["seeds_rg"])
    H, extra = hypothesis_rows(params, ls, rs, sv, eligible, n_rep_ref=col["n_rep"])
    R5 = per_source(ls, sv, eligible, col["n_rep"], master)
    S1 = sensitivity_reference(params, ls, sv, eligible, col["n_rep"])
    RG = rg_table(rs)
    probe_t, probe_p = probes(paths, params, col, src5, src3, master)
    dec = decomposition(paths, params, col, eligible)
    v5 = check_a4(dec["long"], paths)
    san = sanity(params, col, src5, src3)
    tr = training_table(col)
    sel = selection_rule(params, col, src5, eligible, ls, rs)
    lw = pd.DataFrame([{"metodo": n, "pior_grupo_lodo": v} for n, v in ls["worst_group"].items()])
    def _seed_pts(s, met):
        d = col["lodo"][s]
        y = d["y"].to_numpy()
        cs = [c for c in d.columns if c == "score_erm" or c.startswith("score_erm_r")]
        return {c.removeprefix("score_"): FB.point(met, y, d[c].to_numpy(float)) for c in cs}
    seeds = pd.DataFrame([{"fonte": s, "metrica": met, **_seed_pts(s, met),
                           "dp_usado": float(np.sqrt(sv["lodo"][met][s]))} for s in eligible for met in ("auroc", "macro_f1")])

    written = []
    pred = col["rg"].reset_index(drop=True).assign(protocol="RG")
    pl = pd.concat([d.assign(protocol="LODO", fold=s) for s, d in col["lodo"].items()], ignore_index=True)
    written.append(write_parquet(pd.concat([pred, pl], ignore_index=True).drop(columns=["label"]),
                                 proc / "predictions.parquet"))
    written.append(write_parquet(probe_p, proc / "probe_predictions.parquet"))
    written.append(write_parquet(dec["long"], proc / "decomposition_replicates.parquet"))
    for name, df in (("hypotheses_a5", H), ("mitigation_effective", extra["effective"]), ("per_source_lodo", R5),
                     ("rg_measures", RG), ("probe_source", probe_t), ("decomposition_summary", dec["summary"]),
                     ("decomposition_contrasts", dec["contrasts"]), ("check_v4_sanity", san), ("training", tr),
                     ("exploratory_selection_rule", sel), ("worst_group_lodo", lw), ("seed_variability_lodo", seeds),
                     ("sensitivity_reference_a5env", S1)):
        written += write_table(df, out / name)
    written.append(fig_decisions(H, params, out / "fig_a5_decisions.png"))
    written.append(fig_sources(R5, eligible, out / "fig_a5_lodo_sources.png"))
    checks = {"V2_representations_ok": all(reps_ok.values()), "V4_sanity_ok": bool(san["ok"].all()), "V5_a4_engine": v5,
              "restarts": int((tr["tentativas"] > 1).sum()), "degenerate": int(tr["degenerada"].sum())}
    summary = {"decisions": dict(zip(H["hipotese"], H["decisao"], strict=True)),
               "effective": dict(zip(extra["effective"]["metodo"], extra["effective"]["mitigacao_efetiva"], strict=True)),
               "eligible": eligible, "seed_variance": {k: v for k, v in sv.items()}, "checks": checks,
               "n_jobs_a5": len(col["recs5"]), "n_jobs_a3": len(col["recs3"]), "src5": str(src5), "src3": str(src3),
               "jobs_sha256": {jid: r["sha256"] for jid, r in col["recs5"].items()}}
    written.append(write_json(summary, out / "report_a5.json"))
    md = ["# A5 — mitigação do atalho de proveniência durante o treino\n",
          "Todas as diferenças são método − ERM (o ajuste do A3, mesma semente por fold; no LODO, média de "
          f"{1 + col['n_rep']} sementes). IC das decisões: Bonferroni em 4 métodos, bootstrap dos itens + variabilidade "
          "entre sementes.\n",
          *([f"\n**Desvio §7:** tarefas ausentes {col['missing']}. Referência = só o ERM do A3 (r0); variância "
             f"de semente do LODO agrupada nas fontes {sv.get('lodo_sources_used')} e aplicada a todas "
             f"(var. da diferença = 2σ²/S); S1 indisponível.\n"] if col["missing"] else []),
          "## Decisões\n", to_markdown(H.drop(columns=["ic_low_so_itens", "ic_high_so_itens"])),
          "\n## Mitigação efetiva (H7a e H7b suportadas)\n", to_markdown(extra["effective"]),
          "\n## R5 — por fonte (LODO)\n", to_markdown(R5),
          "\n## R1 — decodificação da fonte na última camada (RG)\n", to_markdown(probe_t),
          "\n## R2/R4 — medidas no RG agrupado\n", to_markdown(RG),
          "\n## R3 — decomposição do A4\n", to_markdown(dec["contrasts"]),
          "\n## R4 — pior grupo no LODO\n", to_markdown(lw),
          "\n## R6 — variabilidade entre sementes do ERM (LODO)\n", to_markdown(seeds),
          f"\nRG fold 0 (A3, {sv['n_seeds_rg']} sementes), AUROC intrafonte: {sv['rg_fold_within_values']}\n",
          "\n## R7 — regra de seleção pelo pior grupo (exploratória)\n", to_markdown(sel),
          "\n## S1 — referência só com o ERM do ambiente do A5\n", to_markdown(S1),
          "\n## Verificações\n", to_markdown(san), f"\nV5 (motor do A4 reproduz o A4 no ERM): {v5}\n",
          f"\nReinícios: {checks['restarts']}; degeneradas: {checks['degenerate']}\n",
          "\n## Treino\n", to_markdown(tr)]
    (out / "report_a5.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    written.append(out / "report_a5.md")
    return written, {k: v for k, v in summary.items() if k not in ("jobs_sha256", "seed_variance")}
