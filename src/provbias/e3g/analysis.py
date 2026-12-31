"""Decisões H4a–H4d·G, leituras e verificações da parte G do A10, a partir das saídas da GPU.

As quantidades, os critérios e o bootstrap são os da parte L (``e3.analysis``). A diferença é o **ruído de semente**: cada
detector ajustado é um sorteio. A variância entre sementes vem dos ajustes do A3 e do A5 no texto original (3 sementes) e é
somada a cada réplica, por (protocolo, fonte, condição de treino). Assim ela entra em toda diferença entre dois detectores e
some quando o detector é o mesmo. As trocas (iii) usam um só detector, e a sua variação entre sementes não é conhecida.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a6.report import BLUE, GRAY, INK, INK2, _style, ci
from provbias.a9.common import a9_paths
from provbias.e3.analysis import (
    HYP,
    INC,
    NAMES,
    REF,
    SUP,
    Cells,
    decide,
    multi_f1,
    p_two_sided,
    quantities,
)
from provbias.e3.analysis import row as _row
from provbias.e3.common import SINGLES, col, coverage_path
from provbias.e3.texts import ARTIFACTS
from provbias.e3g.common import (
    inversion_jobs,
    inversion_reference,
    is_done,
    main_jobs,
    placebo_jobs,
    placebo_plan,
    protocol_preds,
    results_root,
    seed_reference,
)
from provbias.eval import fast_bootstrap as FB
from provbias.eval.stats import holm
from provbias.experiments.common import load_inputs
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.io import read_json, to_markdown, write_json, write_table
from provbias.utils.seeds import derive_seed

D = "ft"
SOURCE_NAMES = {"faketrue_br": "FakeTrue.Br", "whavax": "WhaVax", "faketweet_br": "FakeTweet.Br", "brace_br": "BRACE.br"}


def row(v: np.ndarray | None, level: float, tag: str) -> dict[str, Any]:
    """Como na parte L; sem fonte com itens tocados suficientes, consta como não calculado."""
    return _row(None if v is None or np.isnan(v).all() else v, level, tag)


# ------------------------------------------------------------------------------------ ruído de semente
def _score(y: np.ndarray, p: np.ndarray, q: str) -> float:
    return FB.point("macro_f1" if q == "f1" else "auroc", y, p)


def seed_table(paths: Paths, params: dict[str, Any], items: pd.DataFrame) -> pd.DataFrame:
    """Medida por (protocolo, fonte, semente) nos ajustes do A3 e do A5 no texto original."""
    it, rows = items.set_index("rid"), []
    for (p, f, r), path in seed_reference(paths, params).items():
        if p == "RG" and f != "0":
            continue
        s = pd.read_parquet(path).set_index("rid")["score"]
        for src in params["e3"]["sources"] if p == "RG" else [f]:
            x = s[it["source"].loc[s.index].to_numpy() == src]
            y = (it["label"].loc[x.index] == "fake").to_numpy().astype(int)
            rows += [{"protocolo": p, "fonte": src, "semente": r, "medida": q, "valor": _score(y, x.to_numpy(float), q)} for q in ("f1", "auc")]
    return pd.DataFrame(rows)


def seed_sd(S: pd.DataFrame, n_folds: int) -> tuple[dict[tuple[str, str], float], int]:
    """Desvio por fonte, comum às fontes, e graus de liberdade.

    No LODO cada fonte tem o seu detector. No RG um detector atende todas as fontes e a predição reúne ``n_folds`` deles:
    vale o maior entre a variância da média das fontes medida direto e a que se teria com fontes independentes."""
    out, df = {}, 0
    for (p, q), g in S.groupby(["protocolo", "medida"]):
        V = g.pivot(index="semente", columns="fonte", values="valor")
        v, k = float(V.var(ddof=1).mean()), V.shape[1]
        if p == "RG":
            v = max(v, k * float(V.mean(axis=1).var(ddof=1))) / n_folds
        out[(p, q)], df = float(np.sqrt(v)), k * (V.shape[0] - 1)
    return out, df


def add_seed_noise(C: Cells, sd: dict[tuple[str, str], float], df: int, master: int) -> None:
    """Soma o ruído às réplicas (a linha 0, pontual, não muda). A incerteza do próprio desvio entra como t de Student."""
    for q, V in (("f1", C.f1), ("auc", C.auc)):
        for (d, p, s, c), v in V.items():
            n = v.size - 1
            k = np.sqrt(df / np.random.default_rng(derive_seed(master, "e3g", "seed_df", q, p)).chisquare(df, n))
            z = np.random.default_rng(derive_seed(master, "e3g", "seed", q, p, s, c.split(">")[0])).normal(size=n)
            V[(d, p, s, c)] = np.concatenate([v[:1], v[1:] + sd[(p, q)] * k * z])


# ------------------------------------------------------------------------------------ saídas da GPU
def load_outputs(paths: Paths, params: dict[str, Any], src: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, Any]]:
    """Confere tudo (tarefas, SHA-256 e a regra do placebo, refeita aqui) e devolve as predições por protocolo."""
    plan = placebo_plan(paths, params, src)                    # exige os 50 ajustes
    pl = placebo_jobs(params, plan["placebos"])
    missing = [j.id for j in pl if not is_done(src, j)]
    if missing:
        raise RuntimeError(f"faltam {len(missing)} ajustes de placebo: {missing}")
    inv = inversion_jobs(params)
    use = [*main_jobs(params), *pl, *(inv if all(is_done(src, j) for j in inv) else [])]
    recs = {}
    for j in use:
        r = read_json(src / "jobs" / j.id / "job.json")
        for n, h in r["sha256"].items():
            if sha256_file(src / "jobs" / j.id / n) != h:
                raise RuntimeError(f"{j.id}: {n} corrompido (SHA-256 diferente do registrado)")
        recs[j.id] = r
    conds = ["orig", *ARTIFACTS, *[f"p_{a}_0" for a in plan["placebos"]]]
    return {p: protocol_preds(src, params, p, conds) for p in ("RG", "LODO")}, plan, recs


# ------------------------------------------------------------------------------------ tabelas
def hypotheses(C: Cells, e: dict[str, Any], sources=None, every: bool = False) -> pd.DataFrame:
    level, rows = 1 - float(e["alpha"]) / int(e["family_size"]), []
    for a in ARTIFACTS:
        q = quantities(C, a, [D], sources, every)
        dec, why = decide(q, e["criteria"], level)
        rows.append({"hipotese": f"{HYP[a]}·G", "artefato": NAMES[a], **row(q["delta_id"], level, "queda_id"), **row(q["gap_reduction"], level, "reducao_distancia"),
                     **row(q["flip"], level, "trocas"), **row(q["specific"], level, "queda_especifica"), **row(q["specific_gap"], level, "reducao_especifica"),
                     "decisao": dec, "falta": why, "p_queda": p_two_sided(q["delta_id"])})
    H = pd.DataFrame(rows)
    H["p_queda_holm"] = holm(H["p_queda"].to_numpy())
    return H


def overall(H: pd.DataFrame) -> str:
    d = set(H["decisao"])
    return SUP if SUP in d else REF if d == {REF} else INC


def effects(C: Cells, sources=None, q: str = "f1", **tag) -> list[dict[str, Any]]:
    out = []
    for a in ARTIFACTS:
        v = quantities(C, a, [D], sources, False, q)
        r = {**tag, "artefato": NAMES[a]}
        for n, k in (("queda_id", "delta_id"), ("queda_id_placebo", "placebo_id"), ("queda_especifica", "specific"), ("reducao_distancia", "gap_reduction"),
                     ("reducao_distancia_placebo", "placebo_gap"), ("reducao_especifica", "specific_gap")):
            r |= row(v[k], 0.95, n)
        r |= row(C.drop(D, "LODO", a, sources, q), 0.95, "queda_ood")
        out.append(r | (row(v["flip"], 0.95, "trocas") if q == "f1" else {}))
    return out


def tables(C: Cells, C0: Cells, e: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """``C``: com ruído de semente (decisões e leituras); ``C0``: sem (só a sensibilidade S4)."""
    T = {"hypotheses": hypotheses(C, e)}
    gap = C.mean(D, "RG", "orig>orig") - C.mean(D, "LODO", "orig>orig")
    T["r2_effects"] = pd.DataFrame(effects(C))
    T["r2_effects"]["parte_da_distancia"] = [float(C.gap_cut(D, a)[0] / gap[0]) for a in ARTIFACTS]
    rows = []
    for a in SINGLES:
        for p, n in (("RG", "dentro da fonte"), ("LODO", "fora da fonte")):
            g = lambda c, p=p: float(C.mean(D, p, c)[0]) if (D, p, C.sources[0], c) in C.f1 else np.nan  # noqa: E731
            rows.append({"artefato": NAMES[a], "avaliacao": n, "original>original": g("orig>orig"), "original>neutralizado": g(col("orig", a)),
                         "neutralizado>original": g(col(a, "orig")), "neutralizado>neutralizado": g(col(a, a))})
    T["r2_cells"] = pd.DataFrame(rows)
    rows = []
    for a in SINGLES:
        pl = [c for c in C.placebo_conds if c.startswith(f"p_{a}_")]
        for n, every in (("tocados", False), ("todos", True)):
            rows.append({"artefato": NAMES[a], "itens": n, **row(C.flips(D, a, None, every), 0.95, "trocas"),
                         **row(np.mean([C.flips(D, p, None, every) for p in pl], axis=0) if pl else None, 0.95, "trocas_placebo")})
    T["r2_flips"] = pd.DataFrame(rows)
    T["r4_by_source"] = pd.DataFrame([r for s in C.sources for r in effects(C, [s], fonte=s)])
    T["r5_auroc"] = pd.DataFrame(effects(C, q="auc"))
    S = [(f"S1 sem {s}", C, [x for x in C.sources if x != s], False) for s in C.sources]
    S += [("S3 trocas em todos os itens", C, None, True), ("S4 sem ruído de semente", C0, None, False)]
    T["sensitivity"] = pd.concat([hypotheses(c, e, src, ev).assign(sensibilidade=n) for n, c, src, ev in S], ignore_index=True)[
        ["sensibilidade", "hipotese", "queda_id", "queda_id_ic", "reducao_distancia", "reducao_distancia_ic", "trocas", "decisao", "falta"]]
    return T


def make_cells(preds: dict[str, pd.DataFrame], items, cov, e, master: int) -> Cells:
    C = Cells({D: preds}, items, cov, list(e["sources"]), int(e["n_boot"]), master, int(e["n_boot_auroc"]), int(e["min_touched"]))
    C.placebo_conds = [c.split(">")[1] for c in preds["RG"].columns if c.startswith("orig>p_")]
    return C


# ------------------------------------------------------------------------------------ verificação e leituras à parte
def reproduction(paths: Paths, params: dict[str, Any], preds: dict[str, pd.DataFrame], items: pd.DataFrame) -> pd.DataFrame:
    """V2: no texto original, a parte G repete os ajustes do A3 (mesma semente, outra GPU). Compara a média das 5 fontes."""
    ref, rows = seed_reference(paths, params), []
    for p in ("RG", "LODO"):
        a = pd.concat([pd.read_parquet(f).set_index("rid")["score"] for (q, _, r), f in ref.items() if q == p and r == 0])
        b, it = preds[p].set_index("rid")["orig>orig"], items.set_index("rid")
        M = []
        for s in params["e3"]["sources"]:
            i = it.index[it["source"] == s]
            y = (it.loc[i, "label"] == "fake").to_numpy().astype(int)
            M.append([_score(y, x.loc[i].to_numpy(float), q) for x in (a, b) for q in ("f1", "auc")])
        m, tol = np.mean(M, axis=0), float(params["e3g"]["reproduction_tol"][p])
        rows.append({"avaliacao": p, "macro_f1_a3": m[0], "macro_f1_g": m[2], "dif_macro_f1": m[2] - m[0], "auroc_a3": m[1], "auroc_g": m[3],
                     "maior_dif_por_fonte": float(np.abs(np.array(M)[:, 2] - np.array(M)[:, 0]).max()), "tolerancia": tol, "ok": bool(abs(m[2] - m[0]) <= tol)})
    return pd.DataFrame(rows)


def source_probe(params: dict[str, Any], src: Path, items: pd.DataFrame, conds: list[str]) -> pd.DataFrame:
    """R8: identificar a fonte (5 classes, como no E1) a partir da representação interna, dentro de cada fold do RG.

    Sonda linear treinada em metade dos itens de teste do fold e avaliada na outra metade, e vice-versa."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    master, it, H = int(params["seed"]), items.set_index("rid"), {}
    for c in conds:
        parts = []
        for f in params["e3g"]["rg_folds"]:
            d = src / "jobs" / f"{c}_RG_{f}"
            rid = pd.read_parquet(d / "preds.parquet", columns=["rid"])["rid"].to_numpy()
            y = it["source"].loc[rid].replace(params["e3"]["source_id"]["class_map"]).to_numpy(object)
            X, h = np.load(d / f"rep_{c}.npy").astype(np.float32), np.empty(rid.size, dtype=object)
            for a, b in StratifiedKFold(2, shuffle=True, random_state=derive_seed(master, "e3g", "probe", str(f)) % 2**31).split(X, y):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=float(params["e3g"]["probe_c"]), class_weight="balanced", max_iter=500))
                h[b] = m.fit(X[a], y[a]).predict(X[b])
            parts.append(pd.DataFrame({"rid": rid, "y": y, "h": h}))
        H[c] = pd.concat(parts).sort_values("rid", kind="mergesort")
    y = H["orig"]["y"].to_numpy(object)
    W = np.concatenate([np.ones((1, y.size)), FB.stratified_weights(y, 300, derive_seed(master, "e3g", "boot", "probe"))])
    F = {c: multi_f1(y, d["h"].to_numpy(object), W) for c, d in H.items()}
    return pd.DataFrame([{"artefato": NAMES[a], "macro_f1_original": F["orig"][0], "macro_f1_neutralizado": F[a][0], **row(F["orig"] - F[a], 0.95, "queda"),
                          **row(F["orig"] - F[f"p_{a}_0"] if f"p_{a}_0" in F else None, 0.95, "queda_placebo")} for a in ARTIFACTS])


def inversion(paths: Paths, params: dict[str, Any], src: Path) -> pd.DataFrame:
    """Exploratório: AUROC do RoBERTaCrawlPT nas fontes novas do A9, treinado sem cada artefato. A faixa das sementes do A9
    no texto original dá a escala do ruído."""
    c = load_inputs(a9_paths(paths))[0][["source", "label"]]
    ref = {r: pd.read_parquet(f).set_index("rid")["score"] for r, f in inversion_reference(paths, params).items()}
    P = {j.cond: pd.read_parquet(src / "jobs" / j.id / "preds.parquet").set_index("rid") for j in inversion_jobs(params)}
    rows, X0 = [], P["orig"]
    for s in sorted(c["source"].loc[X0.index].unique()):
        i = X0.index[c["source"].loc[X0.index] == s]
        y = (c["label"].loc[i] == "fake").to_numpy().astype(int)
        W = FB.stratified_weights(y, 1000, derive_seed(int(params["seed"]), "e3g", "inv", s))
        old = [FB.point("auroc", y, x.loc[i].to_numpy(float)) for x in ref.values()]

        def reps(v, y=y, W=W):
            k = FB._AucPrep(y, v)
            return np.array([k.auc(w) for w in [np.ones(y.size), *W]])

        o = reps(X0.loc[i, "orig>orig"].to_numpy(float))
        for a in ["orig", *ARTIFACTS]:
            v = reps(P[a].loc[i, col(a, a)].to_numpy(float))
            rows.append({"fonte": SOURCE_NAMES.get(s, s), "treino_e_teste": "original" if a == "orig" else f"sem {NAMES[a]}", **row(v, 0.95, "auroc"),
                         **row(v - o, 0.95, "ganho"), "so_teste_neutralizado": float(FB.point("auroc", y, X0.loc[i, col("orig", a)].to_numpy(float))),
                         "sementes_a9": f"{min(old):.3f} a {max(old):.3f}"})
    return pd.DataFrame(rows)


def figure(C: Cells, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    y = np.arange(len(ARTIFACTS))[::-1]
    for i, (t, fn) in enumerate((("Queda dentro da fonte (macro-F1)", lambda c: C.drop(D, "RG", c)), ("Redução da distância dentro − fora (macro-F1)", lambda c: C.gap_cut(D, c)))):
        first = True
        for j, a in enumerate(ARTIFACTS):
            pts = [(fn(a), BLUE, "o", 0.13, "artefato removido" if j == 0 else None)]
            if C.has(D, f"p_{a}_0"):
                pts.append((fn(f"p_{a}_0"), GRAY, "s", -0.13, "placebo (mesma quantidade de palavras)" if first else None))
                first = False
            for x, c, mk, dy, lab in pts:
                lo, hi = ci(x[1:], 0.95)
                ax[i].plot([lo, hi], [y[j] + dy] * 2, color=c, lw=2, solid_capstyle="round")
                ax[i].plot(x[0], y[j] + dy, mk, color=c, ms=8, mec="white", mew=1.5, label=lab)
        ax[i].axvline(0, color=INK2, lw=0.8)
        ax[i].set_xlabel(t, fontsize=8, color=INK2)
        _style(ax[i], "x")
    ax[0].axvline(0.03, color=INK2, lw=0.8, ls=":")
    ax[0].text(0.031, y[0] + 0.42, "critério: 0,03", fontsize=7, color=INK2, va="center")
    ax[0].set_yticks(y, [NAMES[a] for a in ARTIFACTS], fontsize=8.5, color=INK)
    ax[0].set_ylim(-0.5, y[0] + 0.6)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


TITLES = {"hypotheses": "Decisões (H4a–H4d·G)", "r2_effects": "R2 — efeitos por artefato", "r2_cells": "R2 — as quatro células treino × teste",
          "r2_flips": "R2 — trocas de predição", "r4_by_source": "R4 — por fonte", "r5_auroc": "R5 — os mesmos efeitos em AUROC",
          "r8_probe": "R8 — identificar a fonte pela representação interna", "inversion": "Exploratório — RoBERTaCrawlPT nas fontes novas, sem cada artefato",
          "sensitivity": "Sensibilidades (S1, S3 e S4)", "seed_noise": "Ruído de semente usado nos IC", "reproduction": "V2 — reprodução do A3 no texto original",
          "training": "Treinos"}


def run_analysis(paths: Paths, params: dict[str, Any], src: Path, out: Path | None = None) -> tuple[list[Path], dict[str, Any]]:
    e, master, out = params["e3"], int(params["seed"]), out or results_root(paths)
    preds, plan, recs = load_outputs(paths, params, src)
    items = load_inputs(paths)[0][["rid", "source", "label"]].reset_index(drop=True)
    cov = pd.read_parquet(coverage_path(paths))
    S = seed_table(paths, params, items)
    sd, df = seed_sd(S, len(params["e3g"]["rg_folds"]))
    C0, C = (make_cells(preds, items, cov, e, master) for _ in range(2))
    add_seed_noise(C, sd, df, master)
    T = tables(C, C0, e)
    T["seed_noise"] = pd.DataFrame([{"avaliacao": p, "medida": q, "desvio_por_fonte": v, "graus_de_liberdade": df} for (p, q), v in sd.items()])
    T["reproduction"] = reproduction(paths, params, preds, items)
    T["r8_probe"] = source_probe(params, src, items, ["orig", *ARTIFACTS, *[f"p_{a}_0" for a in plan["placebos"]]])
    if all(j.id in recs for j in inversion_jobs(params)):
        T["inversion"] = inversion(paths, params, src)
    T["training"] = pd.DataFrame([{"tarefa": i, "gpu": r["env"].get("gpu", r["env"]["device"]), "epoca": r["best_epoch"], "val_macro_f1": r["best_val_macro_f1"],
                                   "degenerado": r["degenerate"], "minutos": r["seconds"] / 60, "pesos": r["weights"].get("dtype", "não"),
                                   "pesos_max_dif": (r["weights"].get("releitura") or {}).get("max_abs_diff", np.nan)} for i, r in recs.items()])
    checks = {"V2_reproduz_o_A3": bool(T["reproduction"]["ok"].all()), "V3_degenerados": [i for i, r in recs.items() if r["degenerate"]], "placebos": plan["placebos"],
              "pesos_salvos": sum(bool(r["weights"]["salvo"]) for r in recs.values()), "horas_gpu": round(sum(r["seconds"] for r in recs.values()) / 3600, 2)}
    H = T["hypotheses"]
    notes = {"decisoes": dict(zip(H["hipotese"], H["decisao"], strict=True)), "H4·G": overall(H), "suspensas": not checks["V2_reproduz_o_A3"], "checks": checks}
    w = [p for n in TITLES if n in T for p in write_table(T[n], out / n)]
    w += [figure(C, out / "fig_e3_g.png"), write_json(notes, out / "report.json")]
    lv = 100 * (1 - float(e["alpha"]) / int(e["family_size"]))
    md = [f"# E3, parte G — efeito de cada artefato no BERTimbau ajustado\n\nDecisões e sensibilidades com IC de {lv:.3f}%; leituras com IC de 95%. Os IC somam o ruído de "
          "semente. macro-F1 por fonte, média das 5 fontes.\n", *[f"\n## {TITLES[n]}\n\n{to_markdown(T[n])}" for n in TITLES if n in T], f"\n## Verificações\n\n{notes}\n"]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    return [*w, out / "report.md"], notes

