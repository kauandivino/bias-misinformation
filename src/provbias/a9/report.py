"""Decisões (H12a–H12c), leituras (R1–R8), sensibilidades (S1–S6) e controle negativo (N1) do adendo A9.

Reaproveita o motor e as tabelas do A8. A diferença está no ruído de semente: no A9 o MESMO detector atende todas
as fontes novas, então o erro de semente é comum às fontes. A variância é medida entre sementes na média das
fontes (por modelo), e não somada fonte a fonte como se fosse independente.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a6.report import BLUE, GREEN, INK, INK2, ORANGE, _style, ci, decide, direction
from provbias.a8.engine import Cfg, PartSource
from provbias.a8.report import NAMES, Est, Store, _row, draw_risk, placebo
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table
from provbias.utils.seeds import derive_seed

SOURCE_NAMES = {"whavax": "WhaVax", "faketweet_br": "FakeTweet.Br", "faketrue_br": "FakeTrue.Br", "brace_br": "BRACE.br"}
GROUP_NAMES = {"same_origin": "mesma origem para os dois rótulos", "different_origin": "origem diferente por rótulo"}

# hipótese -> (termo A, termo B, medida, descrição)
HYP = {"H12a": (("sum", "poe"), ("only", "poe"), "f1", "soma(PoE) − só os rótulos (macro-F1)"),
       "H12b": (("sum", "poe"), ("det", "poe"), "f1", "soma(PoE) − detector PoE com o limiar ajustado (macro-F1)"),
       "H12c": (("det", "poe"), ("det", "erm"), "auc", "detector PoE − detector ERM, sem rótulos (AUROC)")}
EXTRA = {"soma(PoE) − soma(ERM) (macro-F1)": (("sum", "poe"), ("sum", "erm"), "f1"),
         "soma(PoE) − só os rótulos (AUROC)": (("sum", "poe"), ("only", "poe"), "auc"),
         "soma(PoE) − detector PoE (AUROC)": (("sum", "poe"), ("det", "poe"), "auc")}
LEVELS = {"só os rótulos": ("only", "poe"), "PoE, limiar ajustado": ("det", "poe"), "soma com PoE": ("sum", "poe"),
          "ERM, limiar ajustado": ("det", "erm"), "soma com ERM": ("sum", "erm")}


class Est9(Est):
    """Contrastes com o ruído de semente comum às fontes."""

    def contrast(self, label, A, B, k, q="f1", sources=None, members=None) -> dict[str, Any]:
        src, mem = sources or self.sources, members or self.members()
        tot, var = 0.0, 0.0
        for e in mem:
            a, b = self.terms(A[0], e, A[1]), self.terms(B[0], e, B[1]) if B else {}
            if B and set(a) != set(b):
                raise RuntimeError(f"{e}: sementes diferentes entre os termos ({sorted(a)} e {sorted(b)})")
            d = np.array([np.mean([self.V.get(s, a[r], k, q) - (self.V.get(s, b[r], k, q) if B else 0.0) for s in src], axis=0) for r in a])
            tot = tot + d.mean(axis=0)
            if len(d) > 1:
                var += float(np.var(d[:, 0], ddof=1)) / len(d)
        tot, sd = tot / len(mem), float(np.sqrt(var)) / len(mem)
        rng = np.random.default_rng(derive_seed(self.master, "a9", "seed_noise", self.part, label))
        return {"point": float(tot[0]), "boot": tot[1:] + rng.normal(0, sd, tot.size - 1), "sd_seed": sd}


def hypothesis_rows(E: Est9, a: dict[str, Any], tag: str = "", only=None, suffix: str = "", sesoi: float | None = None, **kw) -> pd.DataFrame:
    level, rows = 1 - float(a["alpha"]) / int(a["family_size"]), []
    for h in only or HYP:
        A, B, q, desc = HYP[h]
        c = E.contrast(f"{tag}{h}", A, B, int(a["k_main"]), q + suffix, **kw)
        lo, hi = ci(c["boot"], level)
        th = float(a["hypotheses"][h.lower()]["sesoi"]) if sesoi is None else sesoi
        rows.append({"hipotese": f"{h}·{E.part.upper()}", "estatistica": desc, "estimativa": c["point"], "ic_low": lo, "ic_high": hi,
                     "dp_semente": c["sd_seed"], "nivel": level, "sesoi": th, "decisao": decide(c["point"], lo, hi, th), "direcao": direction(lo, hi)})
    return pd.DataFrame(rows)


def conclusion(H: pd.DataFrame, S: pd.DataFrame, part: str) -> dict[str, Any]:
    """Soma confirmada = H12a E H12b suportadas (interseção-união). ``depende`` = retiradas (S1, S2) que mudam a decisão."""
    d = dict(zip(H["hipotese"], H["decisao"], strict=True))
    ab = [d[f"{h}·{part.upper()}"] for h in ("H12a", "H12b")]
    soma = "confirmada" if all(x == "suportada" for x in ab) else ("refutada" if "refutada" in ab else "inconclusiva")
    lo = S[S["sensibilidade"].str.startswith(("S1", "S2"))]
    dep = {h: [n for n, x in zip(g["sensibilidade"], g["decisao"], strict=True) if x != d[h]] for h, g in lo.groupby("hipotese")}
    return {"soma": soma, "mitigacao": d[f"H12c·{part.upper()}"], "depende": {h: v for h, v in dep.items() if v}}


def _groups(E: Est9, a: dict[str, Any]) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    return {"média": [("média", {})], "fonte": [(SOURCE_NAMES.get(s, s), {"sources": [s]}) for s in E.sources],
            "grupo": [(GROUP_NAMES[g], {"sources": list(v)}) for g, v in a["groups"].items()],
            "modelo": [(NAMES.get(e, e), {"members": [e]}) for e in E.members()]}


def levels(E: Est9, a: dict[str, Any], by: str, k_grid, q: str = "f1") -> pd.DataFrame:
    rows = []
    for g, kw in _groups(E, a)[by]:
        for k in k_grid:
            for n, t in LEVELS.items():
                r = _row(E.contrast(f"nível|{q}|{g}|{k}|{n}", t, None, k, q, **kw), grupo=g, k=k, receita=n)
                r.pop("leitura")
                rows.append(r)
    return pd.DataFrame(rows)


def contrasts(E: Est9, a: dict[str, Any], by: str, k_grid) -> pd.DataFrame:
    """Contrastes das hipóteses, em ``by``. A AUROC só existe em ``k_main``: H12c aparece uma vez."""
    return pd.DataFrame([_row(E.contrast(f"R|{by}|{g}|{k}|{h}", A, B, k, q, **kw), grupo=g, k=k, contraste=desc)
                         for g, kw in _groups(E, a)[by] for k in k_grid for h, (A, B, q, desc) in HYP.items() if q == "f1" or k == int(a["k_main"])])


def extra(E: Est9, a: dict[str, Any]) -> pd.DataFrame:
    k = int(a["k_main"])
    return pd.DataFrame([_row(E.contrast(f"R8|{by}|{g}|{n}", A, B, k, q, **kw), grupo=g, contraste=n)
                         for by in ("média", "grupo") for g, kw in _groups(E, a)[by] for n, (A, B, q) in EXTRA.items()])


def sensitivities(E: Est9, a: dict[str, Any], E_untied: Est9 | None) -> pd.DataFrame:
    ab, mem = ["H12a", "H12b"], E.members()
    parts = [(f"S1: sem {SOURCE_NAMES.get(s, s)}", hypothesis_rows(E, a, f"S1|{s}|", sources=[x for x in E.sources if x != s])) for s in E.sources]
    parts += [(f"S2: sem {NAMES.get(e, e)}", hypothesis_rows(E, a, f"S2|{e}|", members=[x for x in mem if x != e])) for e in mem]
    parts += [("S3: um sorteio por réplica", hypothesis_rows(E, a, "S3|", ab, "_first")),
              ("S4: sem quase-duplicatas dos rotulados", hypothesis_rows(E, a, "S4|", ab, "x")),
              ("S5: tamanho de interesse 0,03", hypothesis_rows(E, a, sesoi=0.03))]
    if E_untied is not None:
        parts.append(("S6: WhaVax sem os empates dos anotadores", hypothesis_rows(E_untied, a, "S6|")))
    out = pd.concat([t.assign(sensibilidade=n) for n, t in parts], ignore_index=True)
    return out[["sensibilidade", "hipotese", "estimativa", "ic_low", "ic_high", "decisao", "direcao"]]


def fig_sources(L: pd.DataFrame, k_grid, out: Path) -> Path:
    """Macro-F1 em cada fonte nova, por número de rótulos (média dos modelos)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [("soma com PoE", BLUE, "s"), ("só os rótulos", GREEN, "^"), ("PoE, limiar ajustado", ORANGE, "D")]
    gs = list(dict.fromkeys(L["grupo"]))
    fig, axes = plt.subplots(1, len(gs), figsize=(2.6 * len(gs) + 0.6, 3.3), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], gs, strict=True):
        for n, col, mk in series:
            r = L[(L["grupo"] == g) & (L["receita"] == n)].sort_values("k")
            ax.plot(r["k"], r["estimativa"], color=col, lw=2, marker=mk, ms=7, mec="white", mew=1, label=n)
        ax.set_xscale("log")
        ax.set_xticks(list(k_grid))
        ax.set_xticklabels([str(k) for k in k_grid])
        ax.minorticks_off()
        ax.set_title(g, fontsize=9, color=INK, loc="left")
        _style(ax, "y")
    axes[0][0].set_ylabel("macro-F1 na fonte nova\n(média dos modelos)", fontsize=8, color=INK2)
    fig.supxlabel("k itens rotulados da fonte nova", fontsize=8, color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, lab, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=len(series))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def build(D: pd.DataFrame, D_untied: pd.DataFrame | None, sources: list[PartSource], a: dict[str, Any], cfg: Cfg, part: str, out: Path, proc: Path,
          checks: dict[str, Any], more: dict[str, tuple[pd.DataFrame, str]]) -> tuple[list[Path], dict[str, Any]]:
    names, dets = [s.name for s in sources], sources[0].dets
    E = Est9(Store(D), names, dets, cfg.master, part)
    U = None
    if D_untied is not None:
        U = Est9(Store(pd.concat([D[D["source"] != "whavax"], D_untied], ignore_index=True)), names, dets, cfg.master, part)
    H, S, N1 = hypothesis_rows(E, a), sensitivities(E, a, U), placebo(E, cfg.k_main)
    LS, km = levels(E, a, "fonte", cfg.k_grid), [cfg.k_main]
    tabs = {"hypotheses": (H, "Decisões"), "n1_placebo": (N1, "N1 — controle negativo: soma com o escore embaralhado − só os rótulos"),
            "sensitivity": (S, "Sensibilidades (S1–S6)"),
            "r1_levels": (levels(E, a, "média", cfg.k_grid), "R1 — níveis de macro-F1 por k"),
            "r1_contrasts": (contrasts(E, a, "média", cfg.k_grid), "R1 — contrastes por k"),
            "r2_models": (contrasts(E, a, "modelo", km), "R2 — por modelo"),
            "r3_sources": (contrasts(E, a, "fonte", km), "R3 — por fonte"), "r3_levels": (LS, "R3 — níveis por fonte e k"),
            "r4_groups": (contrasts(E, a, "grupo", km), "R4 — por tipo de fonte"),
            "r4_levels": (levels(E, a, "grupo", km), "R4 — níveis por tipo de fonte"),
            "r5_auroc_levels": (levels(E, a, "fonte", km, "auc"), "R5 — ranqueamento (AUROC) por fonte"),
            "r6_draw_risk": (draw_risk(D, E), "R6 — risco de um único sorteio"), "r8_extra": (extra(E, a), "R8 — contrastes de apoio"), **more}
    written = [write_parquet(D, proc / part / "replicates.parquet")]
    if D_untied is not None:
        written.append(write_parquet(D_untied, proc / part / "replicates_whavax_untied.parquet"))
    for n, (t, _) in tabs.items():
        written += write_table(t, out / n)
    written.append(fig_sources(LS, cfg.k_grid, out / f"fig_a9_{part}.png"))
    notes = {"decisions": dict(zip(H["hipotese"], H["decisao"], strict=True)), "directions": dict(zip(H["hipotese"], H["direcao"], strict=True)),
             "conclusion": conclusion(H, S, part), "sources": names, "members": E.members(),
             "checks": {**checks, "N1_placebo_ok": bool((N1["leitura"] != "positivo").all())}}
    written.append(write_json(notes, out / "report.json"))
    title = {"l": "detectores lineares (CPU)", "g": "detectores ajustados (GPU)"}[part]
    md = [f"# A9, parte {part.upper()} — {title}\n",
          f"Média de {len(names)} fontes que nunca entraram no projeto antes e de {len(E.members())} modelos. Decisões com IC de "
          f"{100 * (1 - float(a['alpha']) / int(a['family_size'])):.2f}% em k = {cfg.k_main}; leituras com IC de 95%.\n",
          "\n## Conclusões\n", *(f"- {k}: **{v}**" for k, v in notes["conclusion"].items())]
    for t, name in tabs.values():
        md += [f"\n## {name}\n", to_markdown(t)]
    md += ["\n## Verificações\n", *(f"- {k}: {v}" for k, v in notes["checks"].items()), ""]
    p = out / "report.md"
    p.write_text("\n".join(md), encoding="utf-8", newline="\n")
    return [*written, p], notes
