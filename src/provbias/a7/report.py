"""Agregação, decisões (H9a–H9c), leituras (R1–R7), sensibilidades (S1–S5), controle negativo (N1) e
verificações do adendo A7. Os IC, o ruído de semente e as regras de decisão são os do A6 (importados)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a6.common import load_sources
from provbias.a6.report import (
    BLUE,
    GRAY,
    GREEN,
    INC,
    INK,
    INK2,
    ORANGE,
    REF,
    SUP,
    Estimator,
    Fn,
    Values,
    _row,
    _style,
    ci,
    decide,
    direction,
)
from provbias.a7.common import processed_root, results_root
from provbias.a7.engine import Cfg, run_all
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger

log = get_logger(__name__)

LABELS = {"erm": "ERM", "rw": "reponderação", "poe": "PoE", "adv": "adversário", "dro": "Group DRO"}
DESC = {"H9a": "conjunto − só os rótulos", "H9b": "conjunto − detector com o limiar ajustado",
        "H9c": "conjunto com o detector mitigado − conjunto com o ERM"}
CONJ = ("H9a", "H9b")


# ------------------------------------------------------------------------------- contrastes
def pre(V: Values, prefix: str, q: str) -> Fn:
    return lambda s, m: V.get(s, prefix + m, q)


def const(V: Values, model: str, q: str) -> Fn:
    return lambda s, _m: V.get(s, model, q)


def pieces(V: Values, k: int, q: str = "K2", joint: str = "joint_", only: str = "only_bert") -> dict[str, dict[str, Any]]:
    """Argumentos de ``Estimator.contrast`` de cada hipótese, para um orçamento k."""
    q = f"{q}@{k}"
    j, d = pre(V, joint, q), pre(V, "", q)
    return {"H9a": {"fa": j, "other": const(V, only, q)},
            "H9b": {"fa": lambda s, m: j(s, m) - d(s, m)},        # o mesmo detector dos dois lados
            "H9c": {"fa": j, "fb": j}}


def hypothesis_rows(a: dict[str, Any], a6: dict[str, Any], E: Estimator, pc: dict[str, dict[str, Any]], tag: str = "",
                    sources: list[str] | None = None, only: tuple[str, ...] = ("H9a", "H9b", "H9c")) -> pd.DataFrame:
    level = 1 - float(a6["alpha"]) / int(a6["family_size"])
    rows = []
    for hid in only:
        sesoi = float(a["hypotheses"][hid.lower()]["sesoi"])
        for m in a["methods"]:
            c = E.contrast(f"{tag}{hid}·{m}", m, sources=sources, **pc[hid])
            lo, hi = ci(c["boot"], level)
            lo_i, hi_i = ci(c["boot_items"], level)
            rows.append({"hipotese": f"{hid}·{m}", "metodo": m, "estatistica": "Δ macro-F1 fora da fonte: " + DESC[hid],
                         "estimativa": c["point"], "ic_low": lo, "ic_high": hi, "ic_low_so_itens": lo_i, "ic_high_so_itens": hi_i,
                         "dp_semente": c["sd_seed"], "nivel": level,
                         "criterio": f">= {sesoi} e IC inf > 0; refutação se IC sup < {sesoi}",
                         "decisao": decide(c["point"], lo, hi, sesoi), "direcao": direction(lo, hi)})
    return pd.DataFrame(rows)


def conjunction(H: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Uso conjunto justificado = supera os dois sinais separados (H9a e H9b)."""
    h = H.set_index("hipotese")
    rows = []
    for m in methods:
        d = [h.loc[f"{x}·{m}", "decisao"] for x in CONJ]
        rows.append({"metodo": m, **{f"{x}": f"{h.loc[f'{x}·{m}', 'decisao']} ({h.loc[f'{x}·{m}', 'direcao']})" for x in DESC},
                     "uso_conjunto": SUP if set(d) == {SUP} else (REF if REF in d else INC)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- leituras
def _level(E: Estimator, label: str, m: str, f: Fn, **kw) -> dict[str, Any]:
    r = _row(E.contrast(label, m, f), **kw)
    r.pop("leitura")
    return r


def budget(E: Estimator, a: dict[str, Any], k_grid) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R1: níveis e contrastes das três hipóteses em cada orçamento k."""
    V, lv, ct = E.V, [], []
    for k in k_grid:
        q = f"K2@{k}"
        lv.append(_level(E, f"R1|only|{k}", "only", const(V, "only_bert", q), k=k, receita="só os rótulos", detector="—"))
        for m in ["erm", *a["methods"]]:
            lv.append(_level(E, f"R1|det|{k}|{m}", m, pre(V, "", q), k=k, receita="detector, limiar ajustado", detector=m))
            lv.append(_level(E, f"R1|joint|{k}|{m}", m, pre(V, "joint_", q), k=k, receita="conjunto", detector=m))
        for hid, kw in pieces(V, k).items():
            for m in [*a["methods"], *(["erm"] if hid != "H9c" else [])]:
                ct.append(_row(E.contrast(f"R1|{hid}|{k}|{m}", m, **kw), k=k, contraste=DESC[hid], detector=m))
    return pd.DataFrame(lv), pd.DataFrame(ct)


def mixture(D: pd.DataFrame, a: dict[str, Any], a6: dict[str, Any]) -> pd.DataFrame:
    """R2: quanto o classificador conjunto usa o detector (média dos sorteios; o ERM é a média das sementes)."""
    P = D[(D["kind"] == "point") & D["model"].isin([f"joint_{m}" for m in (*a6["erm_seeds"], *a["methods"], "placebo")])].copy()
    P["detector"] = P["model"].str.removeprefix("joint_").replace({m: "erm" for m in a6["erm_seeds"]})
    g = P.groupby(["source", "k", "detector"], sort=True)
    return pd.DataFrame({"frac_ignora_detector": g["rho_zero"].mean(), "fracao_variancia_do_detector": g["det_share"].mean(),
                         "rho_mediano": g["rho"].median(), "alpha_mediano": g["alpha"].median(),
                         "frac_uma_classe": g["fallback"].mean()}).reset_index().rename(columns={"source": "fonte"})


def per_source(E: Estimator, a: dict[str, Any], k: int) -> pd.DataFrame:
    """R3: por fonte, níveis e contrastes das três hipóteses."""
    V, q, rows = E.V, f"K2@{k}", []
    for s in E.sources:
        for m in a["methods"]:
            for hid, kw in pieces(V, k).items():
                rows.append(_row(E.contrast(f"R3|{hid}|{s}|{m}", m, sources=[s], **kw), fonte=s, metodo=m, contraste=DESC[hid],
                                 conjunto=float(V.get(s, f"joint_{m}", q)[0]), so_rotulos=float(V.get(s, "only_bert", q)[0]),
                                 detector_limiar=float(V.get(s, m, q)[0]), conjunto_erm=float(E.ref(pre(V, "joint_", q), s)[0])))
    return pd.DataFrame(rows)


def ranking(E: Estimator, a: dict[str, Any], k: int) -> pd.DataFrame:
    """R4: AUROC nos itens avaliados (o que muda a ordenação, sem depender do limiar)."""
    V, q, rows = E.V, f"auc@{k}", []
    r = _level(E, "R4|only", "only", const(V, "only_bert", q), medida="nível: só os rótulos", detector="—")
    rows.append(r)
    for m in ["erm", *a["methods"]]:
        rows.append(_level(E, f"R4|det|{m}", m, pre(V, "", q), medida="nível: detector", detector=m))
        rows.append(_level(E, f"R4|joint|{m}", m, pre(V, "joint_", q), medida="nível: conjunto", detector=m))
    for hid, kw in pieces(V, k, "auc").items():
        for m in a["methods"]:
            rows.append(_row(E.contrast(f"R4|{hid}|{m}", m, **kw), medida="Δ " + DESC[hid], detector=m))
    return pd.DataFrame(rows)


def recovered_drop(E: Estimator, a: dict[str, Any], k: int) -> pd.DataFrame:
    """R5: fração da queda dentro → fora da fonte (ERM, limiar 0,5) recuperada (IC só dos itens)."""
    V, q = E.V, f"K2@{k}"
    ref = np.mean([E.ref(pre(V, "", "FIX"), s) for s in E.sources], axis=0)
    drop = np.mean([V.get(s, "erm", "ID_FIX") for s in E.sources], axis=0) - ref
    rows = []

    def add(name, f):
        v = np.mean([f(s) for s in E.sources], axis=0)
        r = (v - ref) / drop
        lo, hi = ci(r[1:], 0.95)
        rows.append({"receita": name, "macro_f1": float(v[0]), "fracao_recuperada": float(r[0]), "ic_low": lo, "ic_high": hi})

    add("só os rótulos", lambda s: V.get(s, "only_bert", q))
    add("ERM, limiar ajustado", lambda s: E.ref(pre(V, "", q), s))
    add("conjunto com o ERM", lambda s: E.ref(pre(V, "joint_", q), s))
    for m in a["methods"]:
        add(f"{LABELS[m]}, limiar ajustado", lambda s, m=m: V.get(s, m, q))
        add(f"conjunto com {LABELS[m]}", lambda s, m=m: V.get(s, f"joint_{m}", q))
    return pd.DataFrame(rows)


def draw_risk(D: pd.DataFrame, a: dict[str, Any]) -> pd.DataFrame:
    """R6: num único sorteio, com que frequência o conjunto perde para cada sinal separado, e por quanto."""
    P = D[D["kind"] == "point"].pivot_table(index=["source", "k", "rep"], columns="model", values="K2")
    rows = []
    for (s, k), g in P.groupby(level=["source", "k"], sort=True):
        for m in a["methods"]:
            j, best = g[f"joint_{m}"], np.maximum(g["only_bert"], g[m])
            rows.append({"fonte": s, "k": k, "metodo": m, "media": j.mean(), "p05": j.quantile(0.05), "p95": j.quantile(0.95),
                         "frac_abaixo_so_rotulos": float((j < g["only_bert"]).mean()), "frac_abaixo_detector": float((j < g[m]).mean()),
                         "p05_vs_melhor_dos_dois": float((j - best).quantile(0.05))})
    return pd.DataFrame(rows)


def descriptive_methods(E: Estimator, a: dict[str, Any], k: int) -> pd.DataFrame:
    """R7: adversário e Group DRO nos mesmos contrastes (sem decisão)."""
    return pd.DataFrame([_row(E.contrast(f"R7|{hid}|{m}", m, **kw), metodo=m, contraste=DESC[hid])
                         for hid, kw in pieces(E.V, k).items() for m in a["descriptive_methods"]])


# ------------------------------------------------------------------------------- sensibilidades
def sensitivities(V: Values, names: list[str], a: dict[str, Any], a6: dict[str, Any], k: int, master: int) -> pd.DataFrame:
    erm = list(a6["erm_seeds"])
    E = Estimator(V, names, erm, master)
    env = Estimator(V, names, erm[1:], master, erm_all=erm)
    pc = pieces(V, k)
    parts = [("S1: ERM só com as sementes r1 e r2", hypothesis_rows(a, a6, env, pc, "S1|", only=("H9c",))),
             ("S2: soma simples dos dois escores (nada aprendido)", hypothesis_rows(a, a6, E, pieces(V, k, joint="avg_"), "S2|"))]
    for s in names:
        parts.append((f"S3: sem a fonte {s}", hypothesis_rows(a, a6, E, pc, f"S3|{s}|", [x for x in names if x != s])))
    parts.append(("S4: TF-IDF no lugar do embedding", hypothesis_rows(a, a6, E, pieces(V, k, joint="tjoint_", only="only_tfidf"), "S4|")))
    parts.append(("S5: avaliação sem quase-duplicatas dos rotulados", hypothesis_rows(a, a6, E, pieces(V, k, "K2x"), "S5|")))
    out = pd.concat([t.assign(sensibilidade=n) for n, t in parts], ignore_index=True)
    return out[["sensibilidade", "hipotese", "estimativa", "ic_low", "ic_high", "decisao", "direcao"]]


def placebo(E: Estimator, k: int) -> pd.DataFrame:
    """N1: conjunto com o escore EMBARALHADO − só os rótulos. Positivo = o ganho viria da flexibilidade.
    Sem ruído de semente (não há o que um detector sem informação transfira), o que torna o teste mais exigente."""
    rows = []
    for q, name in ((f"K2@{k}", "macro-F1"), (f"auc@{k}", "AUROC")):
        rows.append(_row(E.contrast(f"N1|{name}", "placebo", const(E.V, "joint_placebo", q), None, const(E.V, "only_bert", q)), medida=name))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- verificações
def check_a6(D: pd.DataFrame, A: pd.DataFrame, tol: float = 1e-9) -> dict[str, Any]:
    """V2: detectores com limiar ajustado e controles iguais aos gravados pelo A6, sorteio a sorteio."""
    key = ["source", "kind", "k", "rep", "model"]
    mine = D[D["model"].isin(set(A["model"].unique()))]
    m = mine.merge(A[[*key, "K2", "K2x"]], on=key, how="left", suffixes=("", "_a6"), validate="one_to_one")
    worst = 0.0
    for q in ("K2", "K2x"):
        if (m[q].isna() != m[f"{q}_a6"].isna()).any():
            raise RuntimeError(f"V2 falhou: linhas de {q} ausentes no A6")
        worst = max(worst, float((m[q] - m[f"{q}_a6"]).abs().max()))
    if len(m) == 0 or worst > tol:
        raise RuntimeError(f"V2 falhou: o A7 não reproduz o A6 (|Δ| máx = {worst:.2e}, n = {len(m)})")
    return {"ok": True, "max_abs_diff": worst, "n": int(len(m))}


# ------------------------------------------------------------------------------- figuras
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def fig_budget(L: pd.DataFrame, k_grid, n_src: int, method: str, out: Path) -> Path:
    """R1: macro-F1 médio por orçamento de rótulos."""
    plt = _plt()
    series = [("conjunto", method, f"conjunto: {LABELS[method]} + rótulos", BLUE, "s"),
              ("conjunto", "erm", "conjunto: ERM + rótulos", GRAY, "o"),
              ("só os rótulos", "—", "só os rótulos", GREEN, "^"),
              ("detector, limiar ajustado", method, f"{LABELS[method]}, só o limiar ajustado", ORANGE, "D")]
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    for rec, det, lab, col, mk in series:
        r = L[(L["receita"] == rec) & (L["detector"] == det)].sort_values("k")
        ax.plot(r["k"], r["estimativa"], color=col, lw=2, marker=mk, ms=7, mec="white", mew=1, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(list(k_grid))
    ax.set_xticklabels([str(k) for k in k_grid])
    ax.minorticks_off()
    ax.set_xlabel("k itens rotulados da fonte nova", fontsize=8, color=INK2)
    ax.set_ylabel(f"macro-F1 fora da fonte\n(média de {n_src} fontes)", fontsize=8, color=INK2)
    _style(ax, "y")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_sources(R: pd.DataFrame, method: str, k: int, out: Path) -> Path:
    """R3: por fonte, o conjunto contra cada sinal separado."""
    plt = _plt()
    T = R[R["metodo"] == method].drop_duplicates("fonte")
    yy = np.arange(len(T))[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(T) + 1.5))
    cols = (("detector_limiar", f"{LABELS[method]}, só o limiar ajustado", ORANGE, "D"), ("so_rotulos", "só os rótulos", GREEN, "^"),
            ("conjunto", "conjunto", BLUE, "s"))
    lo, hi = T[[c for c, *_ in cols]].min(axis=1), T[[c for c, *_ in cols]].max(axis=1)
    ax.hlines(yy, lo, hi, color="#d6d6d6", lw=2)
    for c, lab, col, mk in cols:
        ax.plot(T[c], yy, mk, color=col, ms=8, mec="white", mew=1, label=lab)
    for y, v, h in zip(yy, T["conjunto"], hi, strict=True):
        ax.text(h + 0.012, y, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(yy)
    ax.set_yticklabels(T["fonte"], fontsize=8, color=INK)
    ax.set_ylim(-0.6, len(T) - 0.4)
    ax.margins(x=0.1)
    ax.set_xlabel(f"macro-F1 na fonte nova, com {k} rótulos (número = conjunto)", fontsize=8, color=INK2)
    _style(ax, "x")
    ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------- execução
def run_joint(paths, params: dict[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    a, a6 = params["a7"], params["a6"]
    cfg = Cfg.from_params(params)
    k, k_grid, master = cfg.a4.k_main, cfg.a4.k_grid, int(params["seed"])
    out, proc = results_root(paths), processed_root(paths)
    if params.get("_a7_out"):                          # modo exploratório: nunca sobrescreve o confirmatório
        out, proc = Path(params["_a7_out"]), proc / "exploratory"
    src = load_sources(paths, params)
    names = sorted(src)
    log.info("A7: fontes elegíveis %s", names)
    D = run_all(src, cfg, int(a["n_jobs"]), int(a["chunk"]))
    v2 = check_a6(D, pd.read_parquet(paths.root / a["a6_draws"]))
    log.info("A7: V2 %s", v2)
    V = Values(D, pd.read_parquet(paths.root / a["a6_base"]))
    E = Estimator(V, names, list(a6["erm_seeds"]), master)

    H = hypothesis_rows(a, a6, E, pieces(V, k))
    J = conjunction(H, list(a["methods"]))
    L, C = budget(E, a, k_grid)
    R3 = per_source(E, a, k)
    N1 = placebo(E, k)
    tabs = {"hypotheses_a7": (H, "Decisões"), "joint_use": (J, "Uso conjunto (H9a e H9b)"),
            "n1_placebo": (N1, "N1 — controle negativo: escore do detector embaralhado − só os rótulos"),
            "sensitivity": (sensitivities(V, names, a, a6, k, master), "Sensibilidades (S1–S5)"),
            "r1_budget_levels": (L, "R1 — orçamento de rótulos: níveis"),
            "r1_budget_contrasts": (C, "R1 — orçamento de rótulos: contrastes"),
            "r2_mixture": (mixture(D, a, a6), "R2 — quanto o conjunto usa o detector"),
            "r3_per_source": (R3, "R3 — por fonte"), "r4_auroc": (ranking(E, a, k), "R4 — ranqueamento (AUROC)"),
            "r5_recovered_drop": (recovered_drop(E, a, k), "R5 — fração da queda recuperada"),
            "r6_draw_risk": (draw_risk(D, a), "R6 — risco de um único sorteio"),
            "r7_other_methods": (descriptive_methods(E, a, k), "R7 — adversário e Group DRO")}
    written = [write_parquet(D, proc / "draws.parquet")]
    for n, (t, _) in tabs.items():
        written += write_table(t, out / n)
    written += [fig_budget(L, k_grid, len(names), a["figure_method"], out / "fig_a7_budget.png"),
                fig_sources(R3, a["figure_method"], k, out / "fig_a7_sources.png")]
    notes = {"decisions": dict(zip(H["hipotese"], H["decisao"], strict=True)),
             "directions": dict(zip(H["hipotese"], H["direcao"], strict=True)),
             "joint_use": dict(zip(J["metodo"], J["uso_conjunto"], strict=True)), "eligible": names,
             "checks": {"V2_a6": v2, "N1_placebo_ok": bool((N1["leitura"] != "positivo").all())}}
    written.append(write_json(notes, out / "report_a7.json"))
    md = ["# A7 — detector mitigado e rótulos locais juntos\n",
          f"Média de {len(names)} fontes nunca vistas no treino do detector. ERM = média de {len(a6['erm_seeds'])} sementes. Decisões "
          f"com IC de {100 * (1 - float(a6['alpha']) / int(a6['family_size'])):.2f}%; leituras com IC de 95%. Os IC somam a amostragem "
          "dos itens, o sorteio dos rótulos e a variabilidade entre sementes de treino.\n"]
    for t, title in tabs.values():
        md += [f"\n## {title}\n", to_markdown(t)]
    md += ["\n## Verificações\n", f"- V2 (reproduz o A6 sorteio a sorteio): {v2}",
           f"- N1 (controle negativo não positivo): {notes['checks']['N1_placebo_ok']}\n"]
    p = out / "report_a7.md"
    p.write_text("\n".join(md), encoding="utf-8", newline="\n")
    written.append(p)
    return written, notes
