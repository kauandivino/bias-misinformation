"""Agregação, decisões (H6a–H6c), leituras (R1–R7), verificações (V2–V5), tabelas e figuras do A4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a4 import methods as M
from provbias.a4.common import check_reproduces_h3a, load_sources, processed_root, results_root
from provbias.a4.engine import Cfg, run_source
from provbias.eval.metrics import auroc
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger

log = get_logger(__name__)

SUP, REF, INC = "suportada", "refutada", "inconclusiva"
METHOD_DESC = {
    "FIX": "limiar fixo 0,5 (atual)",
    "O1": "oráculo: quantil com a prevalência verdadeira",
    "O2": "oráculo: limiar ótimo (ajuste cruzado)",
    "U1": "sem rótulos: EM (Saerens) + limiar 0,5",
    "U2": "sem rótulos: quantil com a priori do EM",
    "K1": "k rótulos: limiar ótimo nos k",
    "K2": "k rótulos: quantil com a prevalência dos k",
    "K3": "k rótulos: Platt balanceado",
}


def _ci(v: np.ndarray) -> tuple[float, float]:
    v = v[~np.isnan(v)]
    if v.size == 0:
        return np.nan, np.nan
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ------------------------------------------------------------------------------- agregação
def aggregate(long: pd.DataFrame, eligible: list[str]) -> pd.DataFrame:
    """Média sobre as fontes elegíveis, por (modelo, rep, métrica); wide por métrica."""
    d = long[long["source"].isin(eligible)]
    g = d.groupby(["model", "rep", "metric"], sort=True)["value"].mean().unstack("metric")
    return g


def derive(A: pd.DataFrame, k_grid: tuple[int, ...]) -> pd.DataFrame:
    """Quantidades derivadas por (modelo, rep) a partir das médias sobre fontes."""
    D = pd.DataFrame(index=A.index)
    D["drop"] = A["ID_FIX"] - A["OOD_FIX"]
    D["rank_drop"] = A["ID_O2"] - A["OOD_O2"]
    D["thr_component"] = D["drop"] - D["rank_drop"]
    D["share_thr"] = D["thr_component"] / D["drop"].where(D["drop"] > 0)
    D["id_thr_loss"] = A["ID_O2"] - A["ID_FIX"]
    D["oracle_gain"] = A["OOD_O2"] - A["OOD_FIX"]
    for m in ("O1", "U1", "U2"):
        D[f"gain_{m}"] = A[f"OOD_{m}"] - A["OOD_FIX"]
    for k in k_grid:
        for m in ("K1", "K2", "K3"):
            D[f"gain_{m}@{k}"] = A[f"OOD_G{m}@{k}"]
    for c in [c for c in D.columns if c.startswith("gain_")]:
        D["G_" + c[5:]] = D[c] / D["oracle_gain"]
    for c in A.columns:
        D[c] = A[c]
    return D


def summarize(D: pd.DataFrame) -> pd.DataFrame:
    """Pontual (rep −1) e IC percentil 95% (reps >= 0) de cada coluna, por modelo."""
    rows = []
    for m, g in D.groupby(level="model", sort=False):
        g = g.droplevel("model")
        pt, boot = g.loc[-1], g.loc[g.index >= 0]
        for col in D.columns:
            lo, hi = _ci(boot[col].to_numpy(dtype=float))
            rows.append({"model": m, "quantity": col, "point": float(pt[col]), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def contrasts(D: pd.DataFrame, pairs: list[tuple[str, str]], quantities: list[str]) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        for q in quantities:
            da, db = D.loc[a, q], D.loc[b, q]
            diff = (da - db)
            lo, hi = _ci(diff[diff.index >= 0].to_numpy(dtype=float))
            pt = float(diff.loc[-1])
            rows.append({"contrast": f"{a} − {b}", "quantity": q, "point": pt, "ci_low": lo, "ci_high": hi,
                         "reading": "difere" if (lo > 0 or hi < 0) else "compatível com igualdade"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- decisões
def decide(S: pd.DataFrame, model: str, crit: dict[str, Any], min_oracle_gain: float) -> list[dict[str, Any]]:
    def q(name):
        r = S[(S["model"] == model) & (S["quantity"] == name)].iloc[0]
        return float(r["point"]), float(r["ci_low"]), float(r["ci_high"])

    out = []
    h = crit["h6a"]
    p, lo, hi = q("share_thr")
    d = SUP if (p >= h["support"] and lo >= h["support_ci_low"]) else (REF if p < h["refute"] else INC)
    out.append({"hipotese": f"H6a·{model}", "estatistica": "fração da queda RG→LODO (macro-F1) devida ao limiar",
                "estimativa": p, "ic95": f"[{lo:.3f}, {hi:.3f}]",
                "criterio": f">= {h['support']} e IC inf >= {h['support_ci_low']}; refutação < {h['refute']}", "decisao": d})
    og = q("oracle_gain")[0]
    for hid, h in (("h6b", crit["h6b"]), ("h6c", crit["h6c"])):
        name = f"G_{h['method']}" + (f"@{h['k']}" if "k" in h else "")
        p, lo, hi = q(name)
        if og < min_oracle_gain:
            d, note = INC, f" (lacuna do oráculo {og:.3f} < {min_oracle_gain}: nada a fechar)"
        else:
            ok_low = lo >= h["support_ci_low"] if "support_ci_low" in h else lo > 0
            d = SUP if (p >= h["support"] and ok_low) else (REF if hi < h["refute_ci_high"] else INC)
            note = ""
        crit_txt = (f">= {h['support']} e IC inf " + (f">= {h['support_ci_low']}" if "support_ci_low" in h else "> 0")
                    + f"; refutação se IC sup < {h['refute_ci_high']}")
        out.append({"hipotese": f"H{hid[1:]}·{model}",
                    "estatistica": f"fração da lacuna de limiar fechada por {h['method']}"
                                   + (f" (k={h['k']})" if "k" in h else ""),
                    "estimativa": p, "ic95": f"[{lo:.3f}, {hi:.3f}]", "criterio": crit_txt + note, "decisao": d})
    return out


# ------------------------------------------------------------------------------- verificações
def verify_monotone(data: dict[str, dict[str, Any]], point_long: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    """V3 (AUROC invariante às transformações) e V4 (temperatura não muda decisões a 0,5), no OOD."""
    rows = []
    for s, e in data.items():
        y = e["y"]
        if y.min() == y.max():
            continue
        for m, (_, so) in e["scores"].items():
            pi = float(point_long.loc[(point_long["model"] == m) & (point_long["source"] == s)
                                      & (point_long["metric"] == "pi_em"), "value"].iloc[0])
            z = M.logit(so, cfg.clip)
            T = M.temperature_fit(z, y)
            a, b = M.platt_fit(z, y, lam=cfg.platt_lambda, balanced=False)
            base = auroc(y, so)
            tr = {"EM": M.adjust_posterior(so, pi, cfg.pi_train, cfg.clip), "TS": M.sigmoid(z / T)}
            if a > 0:
                tr["Platt"] = M.sigmoid(a * z + b)
            for name, p in tr.items():
                rows.append({"model": m, "source": s, "check": f"V3 AUROC {name}", "value": abs(auroc(y, p) - base),
                             "ok": bool(abs(auroc(y, p) - base) <= 1e-9)})
            mism = int(np.sum((M.sigmoid(z / T) >= 0.5) != (so >= 0.5)))
            rows.append({"model": m, "source": s, "check": "V4 decisões TS ≠ FIX", "value": float(mism), "ok": mism == 0})
            rows.append({"model": m, "source": s, "check": "AUROC OOD (contexto)", "value": base, "ok": True})
    return pd.DataFrame(rows)


def fallbacks(point_long: pd.DataFrame, k_grid: tuple[int, ...]) -> pd.DataFrame:
    """V5: fração de sorteios com recuo para FIX (amostra de uma classe; Platt com inclinação <= 0)."""
    rows = []
    for (m, s), g in point_long.groupby(["model", "source"], sort=True):
        g = g.set_index("metric")["value"]
        for k in k_grid:
            r1, r3 = float(g.get(f"fb1@{k}", np.nan)), float(g.get(f"fb3@{k}", np.nan))
            rows.append({"model": m, "source": s, "k": k, "fallback_K1": r1, "fallback_K3": r3,
                         "flag": bool(k >= 20 and max(r1, r3) > 0.05)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- figuras
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c8c8c8")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def fig_gap_k(S: pd.DataFrame, models: list[str], labels: dict[str, str], k_grid, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(models), figsize=(4.0 * len(models), 3.4), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models, strict=True):
        for meth, col in (("K1", BLUE), ("K2", ORANGE), ("K3", AQUA)):
            r = [S[(S["model"] == m) & (S["quantity"] == f"G_{meth}@{k}")].iloc[0] for k in k_grid]
            pt = [x["point"] for x in r]
            ax.fill_between(k_grid, [x["ci_low"] for x in r], [x["ci_high"] for x in r], color=col, alpha=0.12, lw=0)
            ax.plot(k_grid, pt, color=col, lw=2, marker="o", ms=4, label=METHOD_DESC[meth])
        u2 = S[(S["model"] == m) & (S["quantity"] == "G_U2")].iloc[0]["point"]
        ax.axhline(u2, color=GRAY, ls="--", lw=1.2, label=METHOD_DESC["U2"])
        ax.axhline(1.0, color="#c8c8c8", lw=0.8)
        ax.axhline(0.0, color="#c8c8c8", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks(k_grid)
        ax.set_xticklabels([str(k) for k in k_grid])
        ax.set_title(labels[m], fontsize=10, color=INK)
        ax.set_xlabel("k rótulos da fonte nova", fontsize=8, color=INK2)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("fração da lacuna de limiar fechada", fontsize=8, color=INK2)
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_decomposition(S: pd.DataFrame, models: list[str], labels: dict[str, str], out: Path, n_src: int) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = np.arange(len(models))
    w = 0.36
    for j, (q, col, lab) in enumerate((("rank_drop", BLUE, "ranqueamento (queda com limiar ótimo nos dois lados)"),
                                       ("thr_component", ORANGE, "limiar (excesso de perda de limiar fora da fonte)"))):
        r = [S[(S["model"] == m) & (S["quantity"] == q)].iloc[0] for m in models]
        pt = np.array([v["point"] for v in r])
        err = np.array([[v["point"] - v["ci_low"] for v in r], [v["ci_high"] - v["point"] for v in r]])
        ax.bar(x + (j - 0.5) * w, pt, w * 0.94, color=col, label=lab, yerr=err, capsize=3,
               error_kw={"elinewidth": 1, "ecolor": INK2})
        for xi, v in zip(x + (j - 0.5) * w, pt, strict=True):
            ax.text(xi, v + (0.006 if v >= 0 else -0.018), f"{v:.3f}", ha="center", fontsize=7, color=INK)
    tot = [S[(S["model"] == m) & (S["quantity"] == "drop")].iloc[0]["point"] for m in models]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{labels[m]}\nqueda total {t:.3f}" for m, t in zip(models, tot, strict=True)], fontsize=8)
    ax.axhline(0, color="#c8c8c8", lw=0.8)
    ax.set_ylabel(f"macro-F1 (média de {n_src} fontes)", fontsize=8, color=INK2)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------- execução
def run_calibration(paths, params: dict[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    a = params["a4"]
    cfg = Cfg.from_params(params)
    data, eligible = load_sources(paths, params)
    models = list(a["models"])
    labels = {m: a["models"][m]["label"] for m in models}
    log.info("A4: fontes %s; elegíveis %s; modelos %s", list(data), eligible, models)

    from joblib import Parallel, delayed

    parts = Parallel(n_jobs=int(a.get("n_jobs", 1)))(
        delayed(run_source)(e["y"], e["scores"], s, cfg) for s, e in data.items())
    long = pd.DataFrame([r for p in parts for r in p])
    out_p, out_r = processed_root(paths), results_root(paths)
    if params.get("_a4_out"):                          # modo exploratório: nunca sobrescreve o confirmatório
        out_r, out_p = Path(params["_a4_out"]), out_p / "exploratory"
    written = [write_parquet(long, out_p / "replicates.parquet")]
    point = long[long["rep"] == -1]

    v2 = check_reproduces_h3a(paths, params, point)
    written += write_table(v2, out_r / "check_v2_h3a")
    v34 = verify_monotone(data, point, cfg)
    written += write_table(v34, out_r / "check_v3_v4_monotone")
    fb = fallbacks(point, cfg.k_grid)
    written += write_table(fb, out_r / "check_v5_fallbacks")

    A = aggregate(long, eligible)
    D = derive(A, cfg.k_grid)
    S = summarize(D)
    written += write_table(S, out_r / "summary_aggregate")

    dec = []
    for m in models:
        dec += decide(S, m, a["hypotheses"], float(a["min_oracle_gain"]))
    dec_t = pd.DataFrame(dec)
    written += write_table(dec_t, out_r / "hypotheses_a4")

    pairs = [(x, y) for x, y in (("ft", "tfidf"), ("ft", "frozen"), ("frozen", "tfidf")) if x in models and y in models]
    km = cfg.k_main
    cq = ["OOD_FIX", "OOD_O2", "OOD_U2", f"OOD_K1@{km}", f"OOD_K3@{km}", "share_thr", "oracle_gain", f"G_K1@{km}", "G_U2"]
    con = contrasts(D, pairs, cq)
    written += write_table(con, out_r / "model_contrasts")

    # por fonte (todas, inclusive inelegíveis): pontual + IC
    ps_rows = []
    for (m, s, met), g in long.groupby(["model", "source", "metric"], sort=True):
        v = g.set_index("rep")["value"]
        lo, hi = _ci(v[v.index >= 0].to_numpy(dtype=float))
        ps_rows.append({"model": m, "source": s, "eligible": s in eligible, "metric": met, "point": float(v.loc[-1]),
                        "ci_low": lo, "ci_high": hi})
    ps = pd.DataFrame(ps_rows)
    written += write_table(ps, out_r / "per_source")

    figs = [fig_gap_k(S, models, labels, cfg.k_grid, out_r / "fig_a4_gap_k.png"),
            fig_decomposition(S, models, labels, out_r / "fig_a4_decomposition.png", len(eligible))]
    written += figs

    rep_md = report_md(S, dec_t, con, ps, v2, v34, fb, models, labels, eligible, cfg, a)
    p = out_r / "report_a4.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(rep_md, encoding="utf-8")
    written.append(p)
    notes = {"decisions": dict(zip(dec_t["hipotese"], dec_t["decisao"], strict=True)), "eligible": eligible,
             "v3_v4_ok": bool(v34[v34["check"].str.startswith(("V3", "V4"))]["ok"].all()),
             "v5_flags": int(fb["flag"].sum())}
    written.append(write_json(notes, out_r / "report_a4.json"))
    return written, notes


def _pick(S, m, q):
    r = S[(S["model"] == m) & (S["quantity"] == q)].iloc[0]
    return r["point"], r["ci_low"], r["ci_high"]


def report_md(S, dec_t, con, ps, v2, v34, fb, models, labels, eligible, cfg, a) -> str:
    km = cfg.k_main
    L = ["# Adendo A4 — calibração e limiar de decisão fora da fonte", "",
         f"Fontes elegíveis (média): {', '.join(eligible)}. Bootstrap: {cfg.n_boot} réplicas, estratificado por rótulo "
         "dentro da fonte; mesmas reamostras e sorteios para os três modelos (contrastes pareados).", "",
         "## Decisões", "", to_markdown(dec_t), ""]
    L += ["## Decomposição da queda RG→LODO (macro-F1, média das fontes)", ""]
    rows = []
    for m in models:
        r = {"modelo": labels[m]}
        for q in ("drop", "rank_drop", "thr_component", "share_thr", "id_thr_loss", "oracle_gain"):
            p, lo, hi = _pick(S, m, q)
            r[q] = f"{p:.3f} [{lo:.3f}; {hi:.3f}]"
        rows.append(r)
    L += [to_markdown(pd.DataFrame(rows)), ""]
    L += ["## Macro-F1 fora da fonte por método (média das fontes)", ""]
    rows = []
    for m in models:
        r = {"modelo": labels[m]}
        for q in ["OOD_FIX", "OOD_O1", "OOD_O2", "OOD_U1", "OOD_U2"] + [f"OOD_{x}@{k}" for x in ("K1", "K2", "K3")
                                                                           for k in cfg.k_grid]:
            p, lo, hi = _pick(S, m, q)
            r[q.replace("OOD_", "")] = f"{p:.3f} [{lo:.3f}; {hi:.3f}]"
        rows.append(r)
    t = pd.DataFrame(rows).set_index("modelo").T.reset_index().rename(columns={"index": "método"})
    L += [to_markdown(t), "", "Métodos: " + "; ".join(f"**{k}** = {v}" for k, v in METHOD_DESC.items()) + ".", ""]
    L += ["## R1 — fração da lacuna de limiar fechada (G) por k", ""]
    rows = []
    for m in models:
        for k in cfg.k_grid:
            r = {"modelo": labels[m], "k": k}
            best, bv = None, -np.inf
            for x in ("K1", "K2", "K3"):
                p, lo, hi = _pick(S, m, f"G_{x}@{k}")
                r[x] = f"{p:.3f} [{lo:.3f}; {hi:.3f}]"
                if p > bv:
                    best, bv = x, p
            r["melhor (pontual)"] = best
            rows.append(r)
    L += [to_markdown(pd.DataFrame(rows)), ""]
    for m in models:
        rr = []
        for x in ("O1", "U1", "U2"):
            p, lo, hi = _pick(S, m, f"G_{x}")
            rr.append(f"G_{x} = {p:.3f} [{lo:.3f}; {hi:.3f}]")
        L.append(f"- {labels[m]}: " + "; ".join(rr))
    L += ["", "## R2 — contrastes entre modelos (pareados)", "", to_markdown(con), ""]
    L += ["## R4 — diagnóstico de mudança de priori (por fonte, pontual)", ""]
    sub = ps[ps["metric"].isin(["pi_true", "pi_em", "pred_rate_fix", "em_interior"])]
    piv = sub.pivot_table(index=["source", "eligible"], columns=["model", "metric"], values="point").round(3)
    piv.columns = [f"{m}:{q}" for m, q in piv.columns]
    L += [to_markdown(piv.reset_index()), ""]
    L += ["## R5 — calibração fora da fonte (média das fontes; k = " + str(km) + " para TS/Platt)", ""]
    rows = []
    for m in models:
        r = {"modelo": labels[m]}
        for q in ("ece_raw", "ece_ts", "ece_platt", "ece_raw_all", "ece_em_all", "brier_raw", "brier_ts", "brier_platt",
                  "brier_raw_all", "brier_em_all", "T"):
            p, lo, hi = _pick(S, m, q)
            r[q] = f"{p:.3f} [{lo:.3f}; {hi:.3f}]"
        rows.append(r)
    L += [to_markdown(pd.DataFrame(rows).set_index("modelo").T.reset_index().rename(columns={"index": "medida"})), ""]
    L += ["## R6 — por fonte (macro-F1 OOD; pontual [IC])", ""]
    keys = ["ID_FIX", "ID_O2", "OOD_FIX", "OOD_O1", "OOD_O2", "OOD_U2", f"OOD_K1@{km}", f"OOD_K3@{km}"]
    sub = ps[ps["metric"].isin(keys)].copy()
    sub["v"] = sub.apply(lambda r: f"{r['point']:.3f} [{r['ci_low']:.3f}; {r['ci_high']:.3f}]", axis=1)
    piv = sub.pivot_table(index=["model", "source", "eligible"], columns="metric", values="v", aggfunc="first")
    L += [to_markdown(piv[keys].reset_index()), ""]
    L += ["## Verificações", "",
          f"- V2 (FIX reproduz o H3a): {'ok' if v2['ok'].all() else 'FALHOU'} (máx. |Δ| = {v2['abs_diff'].max():.2e}).",
          f"- V3 (AUROC invariante): {'ok' if v34[v34['check'].str.startswith('V3')]['ok'].all() else 'FALHOU'} "
          f"(máx. |Δ| = {v34[v34['check'].str.startswith('V3')]['value'].max():.2e}).",
          f"- V4 (temperatura não muda decisões a 0,5): {'ok' if v34[v34['check'].str.startswith('V4')]['ok'].all() else 'FALHOU'}.",
          f"- V5 (recuos para FIX > 5% com k >= 20): {int(fb['flag'].sum())} combinações sinalizadas.", ""]
    return "\n".join(L)
