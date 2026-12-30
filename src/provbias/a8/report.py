"""Decisões (H10a–H10c, H11), leituras (R1–R8), sensibilidades (S1–S5), controle negativo (N1) e
verificações do adendo A8. O mesmo relatório serve às partes L (lineares) e G (GPU).

Cada estatística é a média, sobre fontes, membros (encoders ou representações) e sementes, de uma diferença
pareada nos mesmos sorteios. O ruído de semente de treino entra somado às réplicas, com a variância medida
entre as sementes r1 e r2 na PRÓPRIA diferença, por fonte e membro (parte L: detectores determinísticos).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a6.report import BLUE, GRAY, GREEN, INK, INK2, ORANGE, _style, ci, decide, direction
from provbias.a8.engine import Cfg, Det, PartSource
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

DESC = {"H10a": "soma(PoE) − só os rótulos", "H10b": "soma(PoE) − detector PoE com o limiar ajustado",
        "H10c": "soma(PoE) − soma(ERM)", "H11": "treino sobre a representação do PoE − sobre o encoder congelado"}
NAMES = {"tfidf": "TF-IDF", "bert": "BERTimbau congelado", "bertimbau_base": "BERTimbau", "xlmr_base": "XLM-R",
         "crawlpt_base": "RoBERTaCrawlPT", "albertina_100m": "Albertina 100M", "bertimbau_large": "BERTimbau-large"}


class Store:
    """``get(fonte, modelo, k, medida)`` -> vetor [pontual, réplicas...]."""

    def __init__(self, D: pd.DataFrame):
        self.v = {}
        for (s, m, k), g in D.groupby(["source", "model", "k"], sort=True):
            pt, bo = g[g["kind"] == "point"], g[g["kind"] == "boot"].sort_values("rep")
            for q in ("f1", "f1x", "auc"):
                self.v[(s, m, k, q)] = np.concatenate([[pt[q].mean()], bo[q].to_numpy(float)])
            self.v[(s, m, k, "f1_first")] = np.concatenate([[pt["f1"].mean()], bo["f1_first"].to_numpy(float)])

    def get(self, s: str, m: str, k: int, q: str) -> np.ndarray:
        return self.v[(s, m, k, q)]


class Est:
    """Contrastes sobre um conjunto de detectores (``dets``: os mesmos em todas as fontes)."""

    def __init__(self, V: Store, sources: list[str], dets: list[Det], master: int, part: str):
        self.V, self.sources, self.dets, self.master, self.part = V, sources, dets, master, part

    def members(self, role: str = "decision") -> list[str]:
        return list(dict.fromkeys(d.member for d in self.dets if d.role == role))

    def _dets(self, member: str, method: str) -> list[Det]:
        r = [d for d in self.dets if d.member == member and d.method == method and d.role != "check"]
        if not r:
            raise KeyError(f"{member}: sem detector {method}")
        return sorted(r, key=lambda d: d.replicate)

    def terms(self, what: str, member: str, method: str = "poe") -> dict[int, str]:
        """réplica -> nome do modelo no motor (``only`` não depende do detector)."""
        ds = self._dets(member, method)
        return {d.replicate: (f"only|{d.local}" if what == "only" else f"{what}|{d.name}") for d in ds}

    def contrast(self, label: str, A: tuple[str, str], B: tuple[str, str] | None, k: int, q: str = "f1",
                 sources: list[str] | None = None, members: list[str] | None = None) -> dict[str, Any]:
        src, mem = sources or self.sources, members or self.members()
        tot, var = 0.0, 0.0
        for s in src:
            for e in mem:
                a, b = self.terms(A[0], e, A[1]), self.terms(B[0], e, B[1]) if B else {}
                if B and set(a) != set(b):
                    raise RuntimeError(f"{e}: sementes diferentes entre os termos ({sorted(a)} e {sorted(b)})")
                d = [self.V.get(s, a[r], k, q) - (self.V.get(s, b[r], k, q) if B else 0.0) for r in a]
                tot = tot + np.mean(d, axis=0)
                if len(d) > 1:
                    var += float(np.var([x[0] for x in d], ddof=1)) / len(d)
        n = len(src) * len(mem)
        tot, sd = tot / n, float(np.sqrt(var)) / n
        rng = np.random.default_rng(derive_seed(self.master, "a8", "seed_noise", self.part, label))
        return {"point": float(tot[0]), "boot": tot[1:] + rng.normal(0, sd, tot.size - 1), "sd_seed": sd}


CON = {"H10a": (("sum", "poe"), ("only", "poe")), "H10b": (("sum", "poe"), ("det", "poe")),
       "H10c": (("sum", "poe"), ("sum", "erm")), "H11": (("rep", "poe"), ("only", "poe"))}


def hyp_ids(part: str) -> list[str]:
    return ["H10a", "H10b", "H10c"] + (["H11"] if part == "g" else [])


def hypothesis_rows(E: Est, a: dict[str, Any], tag: str = "", q: str = "f1", sesoi: float | None = None, only=None, **kw) -> pd.DataFrame:
    level, rows = 1 - float(a["alpha"]) / int(a["family_size"]), []
    for h in only or hyp_ids(E.part):
        c = E.contrast(f"{tag}{h}", *CON[h], int(a["k_main"]), q, **kw)
        lo, hi = ci(c["boot"], level)
        th = float(a["hypotheses"][h.lower()]["sesoi"]) if sesoi is None else sesoi
        rows.append({"hipotese": f"{h}·{E.part.upper()}", "estatistica": DESC[h], "estimativa": c["point"], "ic_low": lo, "ic_high": hi,
                     "dp_semente": c["sd_seed"], "nivel": level, "sesoi": th, "decisao": decide(c["point"], lo, hi, th), "direcao": direction(lo, hi)})
    return pd.DataFrame(rows)


def conclusion(H: pd.DataFrame, part: str) -> dict[str, str]:
    """Soma confirmada = H10a e H10b suportadas (interseção-união: cada uma no nível da família)."""
    d = dict(zip(H["hipotese"], H["decisao"], strict=True))
    ab = [d[f"{h}·{part.upper()}"] for h in ("H10a", "H10b")]
    soma = "confirmada" if all(x == "suportada" for x in ab) else ("refutada" if "refutada" in ab else "inconclusiva")
    return {"soma": soma, "mitigacao": d[f"H10c·{part.upper()}"], **({"representacao": d["H11·G"]} if part == "g" else {})}


def _row(c: dict[str, Any], **kw) -> dict[str, Any]:
    lo, hi = ci(c["boot"], 0.95)
    return {**kw, "estimativa": c["point"], "ic_low": lo, "ic_high": hi, "dp_semente": c["sd_seed"], "leitura": direction(lo, hi)}


# ------------------------------------------------------------------------------- leituras
LEVELS = {"só os rótulos": ("only", "poe"), "PoE, limiar ajustado": ("det", "poe"), "soma com PoE": ("sum", "poe"),
          "ERM, limiar ajustado": ("det", "erm"), "soma com ERM": ("sum", "erm"), "treino sobre a representação do PoE": ("rep", "poe")}


def level_items(E: Est) -> dict[str, tuple[str, str]]:
    return {n: t for n, t in LEVELS.items() if E.part == "g" or t[0] != "rep"}


def levels(E: Est, k_grid, q: str = "f1", members: list[str] | None = None, role: str = "decision") -> pd.DataFrame:
    rows = []
    for e in [None, *(members or E.members(role))]:
        for k in k_grid:
            for n, t in level_items(E).items():
                if role == "optional" and (t[1] == "erm" or e is None):
                    continue
                c = E.contrast(f"nível|{q}|{e}|{k}|{n}", t, None, k, q, members=[e] if e else members)
                r = _row(c, membro=NAMES.get(e, e) if e else "média", k=k, receita=n)
                r.pop("leitura")
                rows.append(r)
    return pd.DataFrame(rows)


def contrasts(E: Est, k_grid, q: str = "f1", by: str | None = None, role: str = "decision") -> pd.DataFrame:
    """R1 (média), R2 (``by='membro'``), R3 (``by='fonte'``), R4 (``q='auc'``), R8 (``role='optional'``)."""
    groups = {None: [("média", {})], "membro": [(NAMES.get(e, e), {"members": [e]}) for e in E.members(role)],
              "fonte": [(s, {"sources": [s]}) for s in E.sources]}[by]
    hs = [h for h in hyp_ids(E.part) if role == "decision" or h != "H10c"]
    return pd.DataFrame([_row(E.contrast(f"R|{q}|{g}|{k}|{h}", *CON[h], k, q, **kw), grupo=g, k=k, contraste=DESC[h])
                         for g, kw in groups for k in k_grid for h in hs])


def extra_contrasts(E: Est, k_grid) -> pd.DataFrame:
    """R6 (só G): a representação contra a soma, e a representação do PoE contra a do ERM (sem o BERTimbau,
    cujo ERM do A5 não guardou a representação)."""
    rows = []
    for k in k_grid:
        rows.append(_row(E.contrast(f"R6|rs|{k}", ("rep", "poe"), ("sum", "poe"), k), k=k, contraste="representação do PoE − soma com PoE"))
        m = [e for e in E.members() if all(d.rep is not None for d in E._dets(e, "erm"))]
        if m:
            rows.append(_row(E.contrast(f"R6|re|{k}", ("rep", "poe"), ("rep", "erm"), k, members=m), k=k,
                             contraste="representação do PoE − representação do ERM"))
    return pd.DataFrame(rows)


def draw_risk(D: pd.DataFrame, E: Est) -> pd.DataFrame:
    """R5: em que fração dos sorteios a soma fica abaixo de cada sinal separado."""
    P = D[D["kind"] == "point"].set_index(["source", "k", "rep", "model"])["f1"].unstack("model")
    rows = []
    for e in E.members():
        su, de, on = (E.terms(w, e) for w in ("sum", "det", "only"))
        for (s, k), g in P.groupby(level=["source", "k"]):
            d1 = np.concatenate([(g[su[r]] - g[on[r]]).to_numpy() for r in su])
            d2 = np.concatenate([(g[su[r]] - g[de[r]]).to_numpy() for r in su])
            rows.append({"membro": NAMES.get(e, e), "fonte": s, "k": k, "frac_abaixo_so_rotulos": float((d1 < 0).mean()),
                         "frac_abaixo_detector": float((d2 < 0).mean()), "frac_abaixo_dos_dois": float(((d1 < 0) & (d2 < 0)).mean()),
                         "p05_vs_melhor": float(np.quantile(np.minimum(d1, d2), 0.05))})
    return pd.DataFrame(rows)


def sensitivities(E: Est, a: dict[str, Any]) -> pd.DataFrame:
    parts = [(f"S1: sem a fonte {s}", hypothesis_rows(E, a, f"S1|{s}|", sources=[x for x in E.sources if x != s])) for s in E.sources]
    mem = E.members()
    parts += [(f"S2: sem {NAMES.get(e, e)}", hypothesis_rows(E, a, f"S2|{e}|", members=[x for x in mem if x != e])) for e in mem]
    parts.append(("S3: um sorteio por réplica", hypothesis_rows(E, a, "S3|", q="f1_first")))
    parts.append(("S4: sem quase-duplicatas dos rotulados", hypothesis_rows(E, a, "S4|", q="f1x")))
    parts.append(("S5: tamanho de interesse 0,03 (= A6, A7)", hypothesis_rows(E, a, sesoi=0.03)))
    out = pd.concat([t.assign(sensibilidade=n) for n, t in parts], ignore_index=True)
    return out[["sensibilidade", "hipotese", "estimativa", "ic_low", "ic_high", "decisao", "direcao"]]


def placebo(E: Est, k: int) -> pd.DataFrame:
    return pd.DataFrame([_row(E.contrast(f"N1|{q}", ("plc", "poe"), ("only", "poe"), k, q), medida=n)
                         for q, n in (("f1", "macro-F1"), ("auc", "AUROC"))])


# ------------------------------------------------------------------------------- verificação V2
def check_a7(D: pd.DataFrame, A: pd.DataFrame, names: dict[str, str], tol: float = 1e-9) -> dict[str, Any]:
    """Sorteios pontuais iguais aos do A7: ``names`` = modelo do A8 -> modelo do A7."""
    P = D[(D["kind"] == "point") & D["model"].isin(names)].assign(model=lambda d: d["model"].map(names))
    m = P.merge(A[A["kind"] == "point"][["source", "k", "rep", "model", "K2"]], on=["source", "k", "rep", "model"], how="left", validate="one_to_one")
    worst = float((m["f1"] - m["K2"]).abs().max()) if len(m) else np.inf
    if m["K2"].isna().any() or not worst <= tol:
        raise RuntimeError(f"V2 falhou: o A8 não reproduz o A7 (|Δ| máx = {worst:.2e}, n = {len(m)})")
    return {"ok": True, "max_abs_diff": worst, "n": int(len(m))}


# ------------------------------------------------------------------------------- figura
def fig_members(L: pd.DataFrame, k_grid, part: str, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [("soma com PoE", BLUE, "s"), ("só os rótulos", GREEN, "^"), ("PoE, limiar ajustado", ORANGE, "D")]
    if part == "g":
        series.append(("treino sobre a representação do PoE", GRAY, "o"))
    mem = [m for m in L["membro"].unique() if m != "média"]
    fig, axes = plt.subplots(1, len(mem), figsize=(3.1 * len(mem) + 0.6, 3.3), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], mem, strict=True):
        for n, col, mk in series:
            r = L[(L["membro"] == m) & (L["receita"] == n)].sort_values("k")
            ax.plot(r["k"], r["estimativa"], color=col, lw=2, marker=mk, ms=7, mec="white", mew=1, label=n)
        ax.set_xscale("log")
        ax.set_xticks(list(k_grid))
        ax.set_xticklabels([str(k) for k in k_grid])
        ax.minorticks_off()
        ax.set_title(m, fontsize=9, color=INK, loc="left")
        _style(ax, "y")
    axes[0][0].set_ylabel("macro-F1 na fonte nova\n(média de 5 fontes)", fontsize=8, color=INK2)
    fig.supxlabel("k itens rotulados da fonte nova", fontsize=8, color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, lab, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=len(series))
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------- relatório
def build(D: pd.DataFrame, sources: list[PartSource], params: dict[str, Any], part: str, out: Path, proc: Path,
          checks: dict[str, Any], extra: dict[str, tuple[pd.DataFrame, str]]) -> tuple[list[Path], dict[str, Any]]:
    a, cfg = params["a8"], Cfg.from_params(params)
    E = Est(Store(D), sorted(s.name for s in sources), sources[0].dets, cfg.master, part)
    H = hypothesis_rows(E, a)
    L, N1 = levels(E, cfg.k_grid), placebo(E, cfg.k_main)
    tabs = {"hypotheses": (H, "Decisões"), "n1_placebo": (N1, "N1 — controle negativo: soma com o escore embaralhado − só os rótulos"),
            "sensitivity": (sensitivities(E, a), "Sensibilidades (S1–S5)"), "r1_levels": (L, "R1 — níveis de macro-F1 por k"),
            "r1_contrasts": (contrasts(E, cfg.k_grid), "R1 — contrastes por k"),
            "r2_members": (contrasts(E, cfg.k_grid, by="membro"), "R2 — por modelo"),
            "r3_sources": (contrasts(E, [cfg.k_main], by="fonte"), "R3 — por fonte"),
            "r4_auroc": (contrasts(E, [cfg.k_main], q="auc"), "R4 — ranqueamento (AUROC): contrastes"),
            "r4_auroc_levels": (levels(E, [cfg.k_main], q="auc"), "R4 — ranqueamento (AUROC): níveis"),
            "r5_draw_risk": (draw_risk(D, E), "R5 — risco de um único sorteio"), **extra}
    if part == "g":
        tabs["r6_representation"] = (extra_contrasts(E, cfg.k_grid), "R6 — representação interna")
        if E.members("optional"):
            tabs["r8_optional"] = (pd.concat([contrasts(E, cfg.k_grid, by="membro", role="optional")], ignore_index=True), "R8 — modelos opcionais")
    written = [write_parquet(D, proc / part / "replicates.parquet")]
    for n, (t, _) in tabs.items():
        written += write_table(t, out / n)
    written.append(fig_members(L, cfg.k_grid, part, out / f"fig_a8_{part}.png"))
    notes = {"decisions": dict(zip(H["hipotese"], H["decisao"], strict=True)), "directions": dict(zip(H["hipotese"], H["direcao"], strict=True)),
             "conclusion": conclusion(H, part), "sources": E.sources, "members": E.members(),
             "checks": {**checks, "N1_placebo_ok": bool((N1["leitura"] != "positivo").all())}}
    written.append(write_json(notes, out / "report.json"))
    title = {"l": "detectores lineares (CPU)", "g": "sementes novas e outros modelos pré-treinados (GPU)"}[part]
    md = [f"# A8, parte {part.upper()} — {title}\n",
          f"Média de {len(E.sources)} fontes nunca vistas no treino do detector e de {len(E.members())} modelos. Decisões com IC de "
          f"{100 * (1 - float(a['alpha']) / int(a['family_size'])):.0f}% em k = {cfg.k_main}; leituras com IC de 95%.\n",
          "\n## Conclusões\n", *(f"- {k}: **{v}**" for k, v in notes["conclusion"].items())]
    for t, name in tabs.values():
        md += [f"\n## {name}\n", to_markdown(t)]
    md += ["\n## Verificações\n", *(f"- {k}: {v}" for k, v in notes["checks"].items()), ""]
    p = out / "report.md"
    p.write_text("\n".join(md), encoding="utf-8", newline="\n")
    return [*written, p], notes
