"""Conferências da parte L do A10, feitas DEPOIS dos resultados; não decidem nenhuma hipótese.

    independent      efeitos principais recalculados com o scikit-learn, sem o código da análise
    first_run        decisões da primeira rodada do TF-IDF (1 thread de BLAS; desvio do §7) ao lado das da rodada que vale
    placebo_draws    quanto a queda do placebo muda só por trocar o sorteio (contexto da falha da V4)
    comp_by_group    H4a com e sem o LLM4BR-300, e a queda fora da fonte do placebo, por fonte
    gap_share        parte da distância dentro − fora que some com cada artefato e com o placebo do corte

A primeira rodada fica em ``data/processed/e3_rodada1`` (fora do git). Sem essa pasta, ``first_run`` é pulada.
Uso:  python -m provbias.exploratory.a10_checks
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from provbias.config import load_params
from provbias.e3.analysis import NAMES, Cells, avg, ci, hypotheses, p_two_sided, quantities, row
from provbias.e3.common import SINGLES, col, placebos, processed_root
from provbias.e3.texts import ALL, ARTIFACTS
from provbias.experiments.common import load_inputs
from provbias.paths import Paths
from provbias.utils.io import write_table

DETS = ["tfidf", "bert"]


def load(root) -> dict[str, dict[str, pd.DataFrame]]:
    return {d: {p: pd.read_parquet(root / d / f"{p}.parquet") for p in ("RG", "LODO")} for d in DETS}


def cells(P, items, cov, e, master) -> Cells:
    P = {d: {p: Q if p == "RG" else Q[Q["rid"].isin(items["rid"])] for p, Q in by.items()} for d, by in P.items()}
    return Cells(P, items, cov, list(e["sources"]), int(e["n_boot"]), master, 0, int(e["min_touched"]))


def independent(P, items: pd.DataFrame, sources: list[str]) -> pd.DataFrame:
    lab = items.set_index("rid")
    J = {(d, p): Q.set_index("rid").join(lab) for d, by in P.items() for p, Q in by.items()}

    def m(d, p, c):
        x = J[d, p]
        return np.mean([f1_score(g["label"] == "fake", g[col(c, c)] >= 0.5, average="macro") for s in sources for g in [x[x["source"] == s]]])

    rows = []
    for c in [*ARTIFACTS, ALL, "p_comp_0"]:
        a, b = (float(np.mean([m(d, p, "orig") - m(d, p, c) for d in DETS])) for p in ("RG", "LODO"))
        rows.append({"condicao": NAMES.get(c, "placebo do corte"), "queda_id": a, "queda_ood": b, "reducao_distancia": a - b})
    return pd.DataFrame(rows)


def main() -> None:
    paths = Paths.discover()
    params = load_params(paths)
    e, master, root = params["e3"], int(params["seed"]), processed_root(paths)
    out, src = paths.results / "a10_exploratory", list(e["sources"])
    items = load_inputs(paths)[0][["rid", "source", "label"]].reset_index(drop=True)
    cov = pd.read_parquet(root / "coverage.parquet")
    P = load(root)
    write_table(independent(P, items, src), out / "independent", floatfmt=".4f")
    C = cells(P, items, cov, e, master)

    old = root.parent / "e3_rodada1"
    if old.exists():
        P1 = load(old)
        H, H1 = hypotheses(C, e, DETS), hypotheses(cells(P1, items, cov, e, master), e, DETS)
        x, y = (pd.concat([v["tfidf"][p].set_index("rid").sort_index() for p in ("RG", "LODO")], keys=("RG", "LODO")) for v in (P, P1))
        dmax, sw = float((x - y).abs().max().max()), float(((x >= 0.5) != (y >= 0.5)).to_numpy().sum() / x.size)
        q = ["queda_id", "reducao_distancia", "trocas", "queda_especifica", "reducao_especifica"]
        write_table(pd.DataFrame({"hipotese": H["hipotese"], "decisao": H["decisao"], "decisao_rodada1": H1["decisao"],
                                  "maior_diferenca_nas_estimativas": (H[q] - H1[q]).abs().max(axis=1), "maior_diferenca_no_escore_tfidf": dmax,
                                  "fracao_de_trocas_tfidf": sw}), out / "first_run", floatfmt=".2e")

    rows = []
    for a in ARTIFACTS[1:]:
        for p, n in (("RG", "dentro da fonte"), ("LODO", "fora da fonte")):
            V = [C.drop("tfidf", p, c) for c in placebos(a, 99) if C.has("tfidf", c)]
            pv = [p_two_sided(V[i] - V[j]) for i in range(len(V)) for j in range(i)]
            rows.append({"artefato": NAMES[a], "avaliacao": n, **{f"sorteio_{i}": float(v[0]) for i, v in enumerate(V)},
                         "desvio_padrao": float(np.std([v[0] for v in V], ddof=1)), "menor_p_entre_sorteios": min(pv)})
    write_table(pd.DataFrame(rows), out / "placebo_draws", floatfmt=".4f")

    rows = []
    for tag, s in [("5 fontes", src), ("sem LLM4BR-300", [x for x in src if x != "llm4br300"]), *[(x, [x]) for x in src]]:
        q = quantities(C, "comp", DETS, s)
        rows.append({"grupo": tag, **row(q["specific"], 0.95, "queda_especifica"), **row(q["specific_gap"], 0.95, "reducao_especifica"),
                     **row(avg(lambda d, s=s: C.drop(d, "LODO", "comp", s), DETS), 0.95, "queda_ood"),
                     **row(avg(lambda d, s=s: C.drop(d, "LODO", "p_comp_0", s), DETS), 0.95, "queda_ood_placebo")})
    write_table(pd.DataFrame(rows), out / "comp_by_group", floatfmt=".3f")

    gap = avg(lambda d: C.mean(d, "RG", "orig>orig") - C.mean(d, "LODO", "orig>orig"), DETS)
    rows = [{"condicao": "distância no texto original", **row(gap, 0.95, "macro_f1")}]
    for c in [*SINGLES, "p_comp_0"]:
        v = avg(lambda d, c=c: C.gap_cut(d, c), DETS)
        lo, hi = ci((v / gap)[1:], 0.95)
        rows.append({"condicao": NAMES.get(c, "placebo do corte"), **row(v, 0.95, "macro_f1"), "parte": float(v[0] / gap[0]), "parte_ic": f"[{lo:+.2f}; {hi:+.2f}]"})
    s4 = sum(avg(lambda d, c=c: C.gap_cut(d, c), DETS) for c in ARTIFACTS)
    rows.append({"condicao": "soma dos quatro isolados", **row(s4, 0.95, "macro_f1"), "parte": float(s4[0] / gap[0])})
    write_table(pd.DataFrame(rows), out / "gap_share", floatfmt=".3f")


if __name__ == "__main__":
    main()
