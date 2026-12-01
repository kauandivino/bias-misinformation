"""Decisões e relatório do adendo A2 — aplicação MECÂNICA dos critérios de ``params.a2.criteria``.

Lê as saídas de ``a2-probe``, ``a2-erasure``, ``a2-tension`` e ``a2-cgrid`` e produz uma tabela única:
- H5a·C (seletividade máxima da sonda de fonte entre as camadas de L0);
- H5b·C (queda ID − queda OOD após o apagamento condicional, com o controle aleatório como validade);
- H5·C (conjunção, como o H5 do pré-projeto);
- leituras pré-registradas P1–P3 da tensão E1 × E2 e das brechas G1–G3.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from provbias.e4.common import a2_results
from provbias.paths import Paths
from provbias.utils.io import read_json, to_markdown, write_json, write_table

SUP, REF, INC = "suportada", "refutada", "inconclusiva"


def h5a(probe_summary: dict, crit: dict) -> dict[str, Any]:
    s = probe_summary["selectivity"]["L0"]
    ctrl = probe_summary["control_max_macro_f1"]
    valid = ctrl <= crit["control_max_macro_f1"]
    v = s["max_selectivity"]
    dec = INC if not valid else (SUP if v >= crit["h5a_support"] else (REF if v < crit["h5a_refute"] else INC))
    return {"hipotese": "H5a·C", "estimativa": v, "ic95": f"[{s['ci'][0]:.3f}, {s['ci'][1]:.3f}] (camada {s['layer']})",
            "criterio": f"máx. seletividade >= {crit['h5a_support']}; refutação < {crit['h5a_refute']}; "
                        f"validade: controle <= {crit['control_max_macro_f1']} (obs. {ctrl:.3f})",
            "decisao": dec}


def h5b(h5b_summary: dict, crit: dict) -> dict[str, Any]:
    d = h5b_summary["cond:macro_f1"]
    r = h5b_summary["rand:macro_f1"]
    delta = crit["h5b_delta"]
    invalid = abs(r["diff"]) >= delta and (r["ci"][0] > 0 or r["ci"][1] < 0)
    lo, hi = d["ci"]
    if invalid:
        dec = INC
    elif d["diff"] >= delta and lo > 0:
        dec = SUP
    elif hi < delta:
        dec = REF
    else:
        dec = INC
    return {"hipotese": "H5b·C", "estimativa": d["diff"], "ic95": f"[{lo:.3f}, {hi:.3f}]",
            "criterio": f"queda ID − queda OOD >= {delta} e IC inf > 0; refutação se IC sup < {delta}; "
                        f"validade: controle aleatório {r['diff']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]",
            "decisao": dec}


def p3(contrasts: pd.DataFrame) -> str:
    c = contrasts[contrasts["level"] == "L0"].set_index(["task", "metric"])
    fine, coarse = c.loc[("prov5", "macro_f1")], c.loc[("b4r", "auroc")]
    if fine["ci_high"] < 0 and coarse["ci_low"] > 0:
        return "favorável"
    if fine["ci_low"] > 0 and coarse["ci_high"] < 0:
        return "contrária"
    return "mista"


def _a1_decisions(paths: Paths, rep: str) -> dict[str, str]:
    base = paths.root / "results" / "encoders" / rep
    out = {}
    for f in (base / "e1" / "hypotheses_e1.csv", base / "e2" / "main" / "hypotheses_e2.csv"):
        t = pd.read_csv(f)
        out.update(dict(zip(t["hipotese"], t["decisao"], strict=True)))
    return out


def bridge(paths: Paths, rep: str, metrics: pd.DataFrame) -> pd.DataFrame:
    """Ponte descritiva: sonda ridge na última camada (float16) × estimadores do A1 (float32)."""
    base = paths.root / "results" / "encoders" / rep
    det = pd.read_csv(base / "compare" / "compare_e2_detector.csv")
    e1 = pd.read_csv(base / "e1" / "e1_summary.csv")
    m = metrics[(metrics["level"] == "L0") & (metrics["layer"] == metrics["layer"].max())].set_index(["task", "metric"])
    rows = []
    for task, model in (("veracity", "F1"), ("b4r", "B4"), ("b2r", "B2")):
        a1 = det.query("protocol == 'RG' and model == @model and metric == 'auroc'")["emb"]
        rows.append({"medida": f"AUROC RG agrupado: sonda {task} × A1 {model}", "sonda_ultima_camada": m.loc[(task, "auroc"), "point"],
                     "a1": float(a1.iloc[0]) if len(a1) else float("nan")})
    for task in ("prov5", "src6"):
        a1 = e1.query("task == @task and variant == 'all' and level == 'L0'")["macro_f1_mean"]
        rows.append({"medida": f"macro-F1 {task} L0: sonda (agrupado) × A1 E1 (média dos folds, LinearSVC)",
                     "sonda_ultima_camada": m.loc[(task, "macro_f1"), "point"],
                     "a1": float(a1.iloc[0]) if len(a1) else float("nan")})
    return pd.DataFrame(rows)


def run_report(paths: Paths, params: dict[str, Any], exploratory: bool = False) -> tuple[list, dict]:
    a2 = params["a2"]
    rep, crit = a2["representation"], a2["criteria"]
    R = {k: a2_results(paths, rep, k, exploratory) for k in ("probe", "erasure", "tension", "cgrid")}
    probe = read_json(R["probe"] / "probe_summary.json")
    contrasts = pd.read_csv(R["probe"] / "probe_contrasts.csv")
    er = read_json(R["erasure"] / "h5b_summary.json")
    ten = read_json(R["tension"] / "tension_summary.json")
    cg = read_json(R["cgrid"] / "cgrid_summary.json")
    a, b = h5a(probe, crit), h5b(er, crit)
    both = (SUP if a["decisao"] == SUP and b["decisao"] == SUP
            else REF if REF in (a["decisao"], b["decisao"]) else INC)
    rows = [a, b, {"hipotese": "H5·C", "estimativa": float("nan"), "ic95": "",
                   "criterio": "H5a·C e H5b·C suportadas; refutada se alguma for refutada", "decisao": both}]
    hyp = pd.DataFrame(rows)
    a1d = _a1_decisions(paths, rep)
    trunc = pd.read_csv(R["tension"] / "g3_truncation_decisions.csv")
    sens = []
    for name, dec in {**cg["e1"]["decisions"], **cg["e2"]["decisions"]}.items():
        sens.append({"analise": "G1 grade estendida", "hipotese": f"{name}·B", "a1": a1d.get(name), "a2": dec,
                     "mudou": a1d.get(name) != dec})
    for row in trunc[trunc["rep"] == "emb"].itertuples():
        sens.append({"analise": "G3 sem truncados (BERT)", "hipotese": f"{row.hipotese}·B", "a1": a1d.get(row.hipotese),
                     "a2": row.decisao, "mudou": a1d.get(row.hipotese) != row.decisao})
    sens_t = pd.DataFrame(sens)
    readings = {"P1": ten["outcomes"]["P1"], "P2": ten["outcomes"]["P2"], "P3": p3(contrasts)}
    br = bridge(paths, rep, pd.read_csv(R["probe"] / "probe_metrics.csv"))
    out = a2_results(paths, rep, "report", exploratory)
    written = write_table(hyp, out / "hypotheses_a2")
    written += write_table(sens_t, out / "sensitivity_a2")
    written += write_table(br, out / "bridge_a1")
    md = ("# Adendo A2 — decisões (aplicação mecânica dos critérios congelados)\n\n" + to_markdown(hyp)
          + "\n## Leituras pré-registradas da tensão E1 × E2\n\n"
          + "\n".join(f"- **{k}**: {v}" for k, v in readings.items())
          + "\n\n## Brechas do A1 — as decisões mudam?\n\n" + to_markdown(sens_t)
          + "\n## Ponte com o A1 (descritiva)\n\n" + to_markdown(br)
          + f"\n## Verificações\n\n```\ncgrid: {cg}\ntension: {ten['checks']}\n```\n")
    rp = out / "report_a2.md"
    rp.write_text(md, encoding="utf-8", newline="\n")
    written.append(rp)
    summary = {"decisions": dict(zip(hyp["hipotese"], hyp["decisao"], strict=True)), "readings": readings,
               "sensitivity_changed": sens_t.loc[sens_t["mudou"], "hipotese"].tolist()}
    written.append(write_json(summary, out / "report_a2.json"))
    return written, summary
