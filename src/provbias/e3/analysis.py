"""Decisões da H4, leituras (R1–R9), sensibilidades e controles do adendo A10, a partir das predições de ``fit``.

Notação: ``M(treino>teste)`` é o macro-F1 por fonte (limiar 0,5), depois a média das 5 fontes elegíveis.
    queda dentro da fonte   ΔID(a)  = M_RG(orig>orig) − M_RG(a>a)
    queda fora da fonte     ΔOOD(a) = M_LODO(orig>orig) − M_LODO(a>a)
    redução da distância    ΔID(a) − ΔOOD(a)
    trocas                  parte das predições de RG que mudam entre orig>orig e orig>a, nos itens tocados
    efeito específico       ΔID(a) − ΔID(placebo de a), e o mesmo para a redução da distância

O placebo faz parte da decisão porque ruído puro já reduz ΔID, reduz a distância e troca predições (pré-registro §0.2).
"""

# ruff: noqa: B023  (as funções criadas nos laços são consumidas na mesma iteração)
from __future__ import annotations

from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a6.report import BLUE, GRAY, INK, INK2, _style, ci
from provbias.a9.common import a9_paths
from provbias.e3.common import SINGLES, col, placebos, processed_root, results_root
from provbias.e3.texts import ALL, ARTIFACTS, subsets
from provbias.eval import fast_bootstrap as FB
from provbias.eval.stats import holm
from provbias.experiments.common import load_inputs
from provbias.paths import Paths
from provbias.utils.io import to_markdown, write_json, write_table
from provbias.utils.seeds import derive_seed

SUP, REF, INC = "suportada", "refutada", "inconclusiva"
HYP = {"comp": "H4a", "meta": "H4b", "marc": "H4c", "ent": "H4d"}
NAMES = {"comp": "comprimento", "meta": "metatexto de checagem", "marc": "marcas de plataforma e veículo", "ent": "entidades e datas", ALL: "os quatro juntos"}
DET = {"tfidf": "TF-IDF", "bert": "BERTimbau congelado"}


def macro_f1_reps(y: np.ndarray, P: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(réplicas, colunas) para predições binárias ``P`` (itens × colunas)."""
    y, P = y.astype(float), P.astype(float)
    tp, pp = W @ (P * y[:, None]), W @ P
    pos, n = (W @ y)[:, None], W.sum(axis=1)[:, None]
    tn = n - pos - pp + tp
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(pp + pos > 0, 2 * tp / (pp + pos), 0.0)
        b = np.where(2 * n - pp - pos > 0, 2 * tn / (2 * n - pp - pos), 0.0)
    return (a + b) / 2


class Cells:
    """Réplicas por (detector, protocolo, fonte, célula). A linha 0 é a estimativa pontual; os pesos são os mesmos para todas
    as células de uma fonte, em todos os detectores e protocolos (comparações pareadas)."""

    def __init__(self, preds: dict[str, dict[str, pd.DataFrame]], items: pd.DataFrame, cov: pd.DataFrame, sources: list[str],
                 n_boot: int, master: int, n_auc: int = 0, min_touched: int = 30, chunk: int = 250):
        self.sources, self.f1, self.auc, self.flip, self.flip_all = sources, {}, {}, {}, {}
        items, cov = items.set_index("rid"), cov.set_index("rid")
        for s in sources:
            it = items[items["source"] == s]
            y = (it["label"] == "fake").to_numpy().astype(int)
            blocks = {(d, p): Q.set_index("rid").loc[it.index] for d, by in preds.items() for p, Q in by.items()}
            acc: dict[tuple, list] = {}
            seed, done, first = derive_seed(master, "e3", "boot", s), 0, True
            while done < n_boot or first:
                b = min(chunk, n_boot - done)
                W = np.concatenate([np.ones((1, y.size)), FB.stratified_weights(y, b, derive_seed(seed, done))] if first else
                                   [FB.stratified_weights(y, b, derive_seed(seed, done))])
                for (d, p), Q in blocks.items():
                    H = Q.to_numpy(float) >= 0.5
                    acc.setdefault(("f1", d, p), []).append(macro_f1_reps(y, H, W))
                    if p == "RG":
                        t = [c.split(">")[1] for c in Q.columns if c.startswith("orig>") and c != "orig>orig"]
                        F = np.column_stack([H[:, Q.columns.get_loc(col("orig", c))] != H[:, Q.columns.get_loc("orig>orig")] for c in t]).astype(float)
                        C = np.column_stack([cov[f"{c}|{'touched_words' if d == 'tfidf' else 'touched'}"].loc[it.index].to_numpy() for c in t]).astype(float)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            acc.setdefault(("flip", d), []).append(np.where(C.sum(0) >= min_touched, (W @ (F * C)) / (W @ C), np.nan))
                        acc.setdefault(("flip_all", d), []).append(W @ F / W.sum(axis=1)[:, None])
                        acc[("cols", d)] = t
                    if done < n_auc:                                            # AUROC: só as células treino = teste
                        J = [j for j, c in enumerate(Q.columns) if c.split(">")[0] == c.split(">")[1]]
                        prep = [FB._AucPrep(y, Q.iloc[:, j].to_numpy(float)) for j in J]
                        acc.setdefault(("auc", d, p), []).append(np.array([[q.auc(w) for q in prep] for w in W[:n_auc - done + first]]))
                        acc[("auc_cols", d, p)] = [Q.columns[j] for j in J]
                done, first = done + b, False
            for (d, p), Q in blocks.items():
                for store, k in ((self.f1, "f1"), (self.auc, "auc")):
                    if (k, d, p) in acc:
                        V = np.concatenate(acc[(k, d, p)])
                        store.update({(d, p, s, c): V[:, j] for j, c in enumerate(Q.columns if k == "f1" else acc[("auc_cols", d, p)])})
                if p == "RG":
                    for store, k in ((self.flip, "flip"), (self.flip_all, "flip_all")):
                        V = np.concatenate(acc[(k, d)])
                        store.update({(d, s, c): V[:, j] for j, c in enumerate(acc[("cols", d)])})

    def mean(self, d: str, p: str, cell: str, sources=None, q: str = "f1") -> np.ndarray:
        V = self.f1 if q == "f1" else self.auc
        return np.mean([V[(d, p, s, cell)] for s in sources or self.sources], axis=0)

    def has(self, d: str, cond: str) -> bool:
        return (d, "RG", self.sources[0], col(cond, cond)) in self.f1

    # ---- estatísticas
    def drop(self, d: str, p: str, cond: str, sources=None, q="f1") -> np.ndarray:
        return self.mean(d, p, "orig>orig", sources, q) - self.mean(d, p, col(cond, cond), sources, q)

    def gap_cut(self, d, cond, sources=None, q="f1") -> np.ndarray:
        return self.drop(d, "RG", cond, sources, q) - self.drop(d, "LODO", cond, sources, q)

    def flips(self, d, cond, sources=None, every=False) -> np.ndarray:
        V = [(self.flip_all if every else self.flip)[(d, s, cond)] for s in sources or self.sources]
        V = [v for v in V if not np.isnan(v[0])]
        return np.mean(V, axis=0) if V else np.full(next(iter(self.f1.values())).size, np.nan)

    def placebo(self, fn, d, art, *a, **k) -> np.ndarray | None:
        ps = [p for p in placebos(art, 99) if self.has(d, p)] if art != ALL else []
        return np.mean([fn(d, *a, p, **k) for p in ps], axis=0) if ps else None


    def placebo_ext(self, art, sources, q) -> np.ndarray | None:
        ps = [p for p in placebos(art, 99) if ("tfidf", "EXT", self.sources[0], col(p, p)) in self.f1] if art != ALL else []
        return np.mean([self.drop("tfidf", "EXT", p, sources, q) for p in ps], axis=0) if ps else None


def avg(fn, dets) -> np.ndarray | None:
    v = [fn(d) for d in dets]
    return None if any(x is None for x in v) else np.mean(v, axis=0)


def row(v: np.ndarray | None, level: float, tag: str) -> dict[str, Any]:
    if v is None:
        return {tag: np.nan, f"{tag}_ic": "não calculado"}
    lo, hi = ci(v[1:], level)
    return {tag: float(v[0]), f"{tag}_ic": f"[{lo:+.3f}; {hi:+.3f}]"}


def decide(q: dict[str, np.ndarray | None], crit: dict[str, float], level: float) -> tuple[str, str]:
    """Suportada: os cinco critérios atingidos. Refutada: o IC exclui algum deles. Devolve também o que falhou."""
    ok, out, fail = True, False, []
    for k, need_ci in (("delta_id", True), ("gap_reduction", True), ("flip", False), ("specific", True), ("specific_gap", True)):
        v, c = q[k], float(crit[k])
        if v is None or np.isnan(v[0]):
            ok = False
            fail.append(f"{k}: não calculado")
            continue
        lo, hi = ci(v[1:], level)
        good = v[0] >= c and (lo > 0 if need_ci else True)
        ex = hi < c if c > 0 else hi <= 0
        if not good:
            fail.append(f"{k}: {'excluído' if ex else 'não demonstrado'}")
        ok, out = ok and good, out or ex
    return (SUP if ok else REF if out else INC), "; ".join(fail) or "—"


def p_two_sided(v: np.ndarray) -> float:
    b = v[1:]
    return float(min(1.0, 2 * max(min(np.mean(b <= 0), np.mean(b >= 0)), 1 / b.size)))


def quantities(C: Cells, a: str, dets: list[str], sources=None, every=False, q="f1") -> dict[str, np.ndarray | None]:
    did = avg(lambda d: C.drop(d, "RG", a, sources, q), dets)
    plc = avg(lambda d: C.placebo(lambda d2, c: C.drop(d2, "RG", c, sources, q), d, a), dets)
    gap = avg(lambda d: C.gap_cut(d, a, sources, q), dets)
    gpl = avg(lambda d: C.placebo(lambda d2, c: C.gap_cut(d2, c, sources, q), d, a), dets)
    return {"delta_id": did, "gap_reduction": gap, "flip": avg(lambda d: C.flips(d, a, sources, every), dets), "placebo_id": plc, "placebo_gap": gpl,
            "specific": None if plc is None else did - plc, "specific_gap": None if gpl is None else gap - gpl}


def hypotheses(C: Cells, e: dict[str, Any], dets: list[str]) -> pd.DataFrame:
    level, rows = 1 - float(e["alpha"]) / int(e["family_size"]), []
    for a in ARTIFACTS:
        q = quantities(C, a, dets)
        dec, why = decide(q, e["criteria"], level)
        rows.append({"hipotese": f"{HYP[a]}·L", "artefato": NAMES[a], **row(q["delta_id"], level, "queda_id"), **row(q["gap_reduction"], level, "reducao_distancia"),
                     **row(q["flip"], level, "trocas"), **row(q["specific"], level, "queda_especifica"),
                     **row(q["specific_gap"], level, "reducao_especifica"), "decisao": dec, "falta": why,
                     "p_queda": p_two_sided(q["delta_id"])})
    H = pd.DataFrame(rows)
    H["p_queda_holm"] = holm(H["p_queda"].to_numpy())
    return H


def shapley(v: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Contribuição média de cada artefato em todas as ordens de remoção. ``v[""] = 0``."""
    key = lambda S: "+".join(a for a in ARTIFACTS if a in S)                    # noqa: E731
    out, orders = dict.fromkeys(ARTIFACTS, 0.0), list(permutations(ARTIFACTS))
    for o in orders:
        for i, a in enumerate(o):
            out[a] = out[a] + (v[key(o[:i + 1])] - v[key(o[:i])]) / len(orders)
    return out


def strata(n: np.ndarray, bins: int = 20) -> np.ndarray:
    return np.unique(np.quantile(n, np.linspace(0, 1, bins + 1)[1:-1])).searchsorted(n, side="right")


def matched_auroc_reps(y, v, g, W) -> np.ndarray:
    """AUROC só entre pares falsa × verdadeira da mesma faixa de tamanho (faixas pesadas pelo nº de pares)."""
    num = den = np.zeros(len(W))
    for b in np.unique(g):
        m = g == b
        if 0 < y[m].sum() < m.sum():
            prep, w = FB._AucPrep(y[m], v[m]), W[:, m]
            k = w[:, y[m] == 1].sum(1) * w[:, y[m] == 0].sum(1)
            num, den = num + k * np.nan_to_num([prep.auc(x) for x in w]), den + k
    return np.divide(num, den, out=np.full(len(W), np.nan), where=den > 0)


def multi_f1(y: np.ndarray, p: np.ndarray, W: np.ndarray) -> np.ndarray:
    F = []
    for c in np.unique(y):
        a, b = (y == c).astype(float), (p == c).astype(float)
        F.append(2 * (W @ (a * b)) / (W @ a + W @ b))
    return np.mean(F, axis=0)


# ------------------------------------------------------------------------------------ verificações
def check_reference(paths: Paths, e: dict[str, Any], preds, tol: float = 1e-6) -> dict[str, float]:
    """V2: com o texto original, as predições são as do E2 e do A1."""
    out = {}
    for d, by in preds.items():
        R = pd.read_parquet(paths.root / e["detectors"][d]["reference"])
        for p in ("RG", "LODO"):
            r = R[(R["protocol"] == p) & (R["scenario"] == "main")].set_index("rid")["score_F1"]
            q = by[p].set_index("rid")["orig>orig"]
            out[f"{d}_{p}"] = float(np.abs(q - r.loc[q.index]).max())
    if not max(out.values()) <= tol:
        raise RuntimeError(f"V2 falhou: predições no texto original diferem das congeladas ({out})")
    return out


# ------------------------------------------------------------------------------------ montagem
def tables(C: Cells, e: dict[str, Any], dets: list[str], master: int) -> dict[str, pd.DataFrame]:
    L95, T = 0.95, {"hypotheses": hypotheses(C, e, dets)}
    level = 1 - float(e["alpha"]) / int(e["family_size"])
    gap0 = {d: C.mean(d, "RG", "orig>orig") - C.mean(d, "LODO", "orig>orig") for d in dets}
    rows = []
    for d in dets:
        for a in SINGLES:
            for p in ("RG", "LODO"):
                rows.append({"detector": DET[d], "artefato": NAMES[a], "avaliacao": "dentro da fonte" if p == "RG" else "fora da fonte",
                             **{n: float(C.mean(d, p, c)[0]) for n, c in (("original>original", "orig>orig"), ("original>neutralizado", col("orig", a)),
                                                                          ("neutralizado>original", col(a, "orig")), ("neutralizado>neutralizado", col(a, a)))}})
    T["r2_cells"] = pd.DataFrame(rows)

    def effects(ds, sources=None, q="f1", every=False, **tag):
        out = []
        for a in SINGLES:
            v = quantities(C, a, ds, sources, every, q)
            r = {**tag, "artefato": NAMES[a], **row(v["delta_id"], L95, "queda_id"), **row(v["placebo_id"], L95, "queda_id_placebo"), **row(v["specific"], L95, "queda_especifica"),
                 **row(avg(lambda d: C.drop(d, "LODO", a, sources, q), ds), L95, "queda_ood"), **row(v["gap_reduction"], L95, "reducao_distancia"),
                 **row(v["placebo_gap"], L95, "reducao_distancia_placebo"), **row(v["specific_gap"], L95, "reducao_especifica")}
            if q == "f1":
                r |= row(v["flip"], L95, "trocas")
            out.append(r)
        return out

    T["r2_effects"] = pd.DataFrame(effects(dets, detector="média" if len(dets) > 1 else DET[dets[0]]))
    if len(dets) > 1:
        T["r3_by_detector"] = pd.DataFrame([r for d in dets for r in effects([d], detector=DET[d])])
        T["r2_effects"]["parte_da_distancia"] = [float(np.mean([C.gap_cut(d, a)[0] / gap0[d][0] for d in dets])) for a in SINGLES]
    T["r4_by_source"] = pd.DataFrame([r for s in C.sources for r in effects(dets, [s], fonte=s)])
    T["r5_auroc"] = pd.DataFrame(effects(dets, q="auc", medida="AUROC"))
    f = pd.DataFrame([{"artefato": NAMES[a], "itens": n, **row(avg(lambda d: C.flips(d, a, None, ev), dets), L95, "trocas"),
                       **row(avg(lambda d: C.placebo(lambda d2, c: C.flips(d2, c, None, ev), d, a), dets), L95, "trocas_placebo")}
                      for a in SINGLES for n, ev in (("tocados", False), ("todos", True))])
    T["r2_flips"] = f

    # R6 — fatorial (só TF-IDF)
    rows = []
    for name, fn in (("queda dentro da fonte", lambda c: C.drop("tfidf", "RG", c)), ("queda fora da fonte", lambda c: C.drop("tfidf", "LODO", c)),
                     ("redução da distância", lambda c: C.gap_cut("tfidf", c))):
        v = {"": 0.0, **{s: fn(s) for s in subsets()}}
        S = shapley(v)
        rows += [{"medida": name, "termo": f"{NAMES[a]} (média das ordens)", **row(S[a], L95, "valor")} for a in ARTIFACTS]
        rows.append({"medida": name, "termo": "soma = os quatro juntos", **row(v[ALL], L95, "valor")})
        rows.append({"medida": name, "termo": "interação (juntos − soma dos isolados)", **row(v[ALL] - sum(v[a] for a in ARTIFACTS), L95, "valor")})
        done: list[str] = []
        for a in sorted(ARTIFACTS, key=lambda a: -float(C.drop("tfidf", "RG", a)[0])):
            done.append(a)
            rows.append({"medida": name, "termo": "cumulativo: " + " + ".join(done), **row(v["+".join(x for x in ARTIFACTS if x in done)], L95, "valor")})
    T["r6_factorial"] = pd.DataFrame(rows)

    # R7 — dose do corte (só TF-IDF)
    rows = []
    for w, c in [(int(e["texts"]["window"]), "comp"), *[(int(w), f"comp{w}") for w in e["texts"]["window_doses"]]]:
        x, y = C.drop("tfidf", "RG", c), C.drop("tfidf", "RG", f"p_{c}_0")
        rows.append({"palavras": w, **row(x, L95, "queda_id"), **row(y, L95, "queda_id_placebo"), **row(x - y, L95, "queda_especifica"),
                     **row(C.gap_cut("tfidf", c), L95, "reducao_distancia"), **row(C.gap_cut("tfidf", f"p_{c}_0"), L95, "reducao_distancia_placebo")})
    T["r7_dose"] = pd.DataFrame(rows).sort_values("palavras")

    # sensibilidades e controles
    rows = []
    for tag, ds, src, ev, q in [*[(f"S1 sem {s}", dets, [x for x in C.sources if x != s], False, "f1") for s in C.sources],
                                *[(f"S2 só {DET[d]}", [d], None, False, "f1") for d in dets], ("S3 trocas em todos os itens", dets, None, True, "f1")]:
        for a in ARTIFACTS:
            v = quantities(C, a, ds, src, ev, q)
            dec, why = decide(v, e["criteria"], level)
            rows.append({"sensibilidade": tag, "hipotese": HYP[a], **row(v["delta_id"], level, "queda_id"), **row(v["gap_reduction"], level, "reducao_distancia"),
                         "trocas": float(v["flip"][0]), "decisao": dec, "falta": why})
    T["sensitivity"] = pd.DataFrame(rows)
    pl = {"delta_id": C.mean("tfidf", "RG", "plant>plant") - C.mean("tfidf", "RG", "orig>orig")}
    pl["gap_reduction"] = pl["delta_id"] - (C.mean("tfidf", "LODO", "plant>orig") - C.mean("tfidf", "LODO", "orig>orig"))
    rows = [{"controle": "positivo: atalho artificial", "medida": k, **row(v, level, "valor")} for k, v in pl.items()]
    for a in ARTIFACTS[1:]:
        ps = [p for p in placebos(a, 99) if C.has("tfidf", p)]
        rows += [{"controle": f"negativo: placebo × placebo ({NAMES[a]})", "medida": "delta_id", **row(C.drop("tfidf", "RG", ps[0]) - C.drop("tfidf", "RG", p), level, "valor")}
                 for p in ps[1:]]
    T["controls"] = pd.DataFrame(rows)
    return T


def plant_flip(P: pd.DataFrame, cov: pd.DataFrame, items: pd.DataFrame, sources: list[str]) -> float:
    d = P.set_index("rid")[["plant>plant", "plant>orig"]].join(cov.set_index("rid")["plant|touched_words"]).join(items.set_index("rid")["source"])
    d = d[d["plant|touched_words"] & d["source"].isin(sources)]
    return float(((d["plant>plant"] >= 0.5) != (d["plant>orig"] >= 0.5)).groupby(d["source"]).mean().mean())


def extra_tables(paths: Paths, e, preds, items, cov, dets, master) -> dict[str, pd.DataFrame]:
    T, nb, root = {}, int(e["n_boot_auroc"]), processed_root(paths) / "tfidf"
    # R5b — fontes novas (EXT)
    c9 = load_inputs(a9_paths(paths))[0][["rid", "source", "label"]].reset_index(drop=True)
    X = pd.read_parquet(root / "EXT.parquet")
    new = c9[c9["rid"].isin(X["rid"])]
    src = sorted(new["source"].unique())
    E = Cells({"tfidf": {"EXT": X}}, new, cov, src, nb, master, n_auc=nb)
    rows = []
    for s in [None, *src]:
        for a in SINGLES:
            r = {"fonte": s or "média das 4", "artefato": NAMES[a]}
            for q, n in (("f1", "macro_f1"), ("auc", "auroc")):
                g = -E.drop("tfidf", "EXT", a, [s] if s else None, q)
                p = E.placebo_ext(a, [s] if s else None, q)
                r |= {f"{n}_original": float(E.mean("tfidf", "EXT", "orig>orig", [s] if s else None, q)[0]), **row(g, 0.95, f"ganho_{n}"), **row(None if p is None else -p, 0.95, f"ganho_{n}_placebo")}
            rows.append(r)
    T["r5_new_sources"] = pd.DataFrame(rows)
    # R7b — pareamento por tamanho, sem mexer no texto
    rows, n = [], cov.set_index("rid")["n_words"]
    for s in e["sources"]:
        it = items[items["source"] == s]
        y, g = (it["label"] == "fake").to_numpy().astype(int), strata(n.loc[it["rid"]].to_numpy(float))
        W = np.concatenate([np.ones((1, y.size)), FB.stratified_weights(y, 300, derive_seed(master, "e3", "pair", s))])
        for d in dets:
            for p in ("RG", "LODO"):
                v = preds[d][p].set_index("rid")["orig>orig"].loc[it["rid"]].to_numpy(float)
                prep, b = FB._AucPrep(y, v), matched_auroc_reps(y, v, g, W)
                a = np.array([prep.auc(w) for w in W])
                mixed = sum(int((g == b).sum()) for b in np.unique(g) if 0 < y[g == b].sum() < (g == b).sum())
                rows.append({"fonte": s, "detector": DET[d], "avaliacao": p, "itens_em_faixas_mistas": mixed / y.size, "auroc": a[0], "auroc_tamanho_parecido": b[0], **row(a - b, 0.95, "diferenca")})
    T["r7_length_matched"] = pd.DataFrame(rows)
    # R8 — quanto cada artefato carrega a fonte
    S = pd.read_parquet(root / "source.parquet").merge(items[["rid", "source"]], on="rid")
    y = S["source"].replace(e["source_id"]["class_map"]).to_numpy(object)
    W = np.concatenate([np.ones((1, y.size)), FB.stratified_weights(y, 300, derive_seed(master, "e3", "boot", "source"))])
    F = {c: multi_f1(y, S[c].to_numpy(object), W) for c in S.columns if c not in ("rid", "source")}
    T["r8_source_id"] = pd.DataFrame([{"artefato": NAMES[a], "macro_f1_original": F["orig"][0], "macro_f1_neutralizado": F[a][0], **row(F["orig"] - F[a], 0.95, "queda"),
                                       **row(F["orig"] - F[f"p_{a}_0"] if f"p_{a}_0" in F else None, 0.95, "queda_placebo")} for a in SINGLES])
    # R9 — massa de atribuição
    A = pd.read_parquet(root / "attribution.parquet").merge(items[["rid", "source"]], on="rid").merge(cov, on="rid")
    A = A[A["source"].isin(e["sources"])]
    rows = []
    for a in ARTIFACTS:
        g = A[A[f"{a}|touched_words"]].groupby("source")
        m, h, k = g[f"{a}|mass"].mean(), g[f"{a}|share"].mean(), g.size()
        rows += [{"artefato": NAMES[a], "fonte": s, "itens_tocados": int(k[s]), "peso_no_escore": m[s], "parte_das_palavras": h[s], "razao": m[s] / h[s]} for s in k.index]
    T["r9_attribution"] = pd.DataFrame(rows)
    return T


def id_drop(preds: dict[str, pd.DataFrame], items: pd.DataFrame, sources: list[str]) -> dict[str, float]:
    """Regra do placebo (§2.4): queda pontual dentro da fonte por artefato, média dos detectores."""
    out = {}
    for a in ARTIFACTS:
        v = []
        for P in preds.values():
            d = items.merge(P[["rid", "orig>orig", col(a, a)]], on="rid")
            for s in sources:
                g = d[d["source"] == s]
                y, one = (g["label"] == "fake").to_numpy().astype(int), np.ones((1, len(g)))
                f = macro_f1_reps(y, g[["orig>orig", col(a, a)]].to_numpy(float) >= 0.5, one)[0]
                v.append(f[0] - f[1])
        out[a] = float(np.mean(v))
    return out


def figure(C: Cells, dets: list[str], path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    y = np.arange(len(ARTIFACTS))[::-1]
    for i, (t, fn) in enumerate((("Queda dentro da fonte (macro-F1)", lambda d, c: C.drop(d, "RG", c)), ("Redução da distância dentro − fora (macro-F1)", C.gap_cut))):
        for j, a in enumerate(ARTIFACTS):
            v, p = avg(lambda d, a=a: fn(d, a), dets), avg(lambda d, a=a: C.placebo(fn, d, a), dets)
            for x, c, mk, dy, lab in ((v, BLUE, "o", 0.13, "artefato removido"), (p, GRAY, "s", -0.13, "placebo (mesma quantidade de palavras)")):
                if x is not None:
                    lo, hi = ci(x[1:], 0.95)
                    ax[i].plot([lo, hi], [y[j] + dy] * 2, color=c, lw=2, solid_capstyle="round")
                    ax[i].plot(x[0], y[j] + dy, mk, color=c, ms=8, mec="white", mew=1.5, label=lab if j == 0 else None)
        ax[i].axvline(0, color=INK2, lw=0.8)
        ax[i].set_xlabel(t, fontsize=8, color=INK2)
        _style(ax[i], "x")
    ax[0].axvline(0.03, color=INK2, lw=0.8, ls=":")
    ax[0].text(0.031, y[0] + 0.42, "critério: 0,03", fontsize=7, color=INK2, va="center")
    ax[0].set_yticks(y, [NAMES[a] for a in ARTIFACTS], fontsize=8.5, color=INK)
    ax[0].set_ylim(-0.5, y[0] + 0.6)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


TITLES = {"hypotheses": "Decisões (H4a–H4d)", "r2_effects": "R2 — efeitos por artefato, média dos detectores", "r2_cells": "R2 — as quatro células treino × teste",
          "r2_flips": "R2 — trocas de predição", "r3_by_detector": "R3 — por detector", "r4_by_source": "R4 — por fonte", "r5_auroc": "R5 — os mesmos efeitos em AUROC",
          "r5_new_sources": "R5 — remover o artefato ajuda nas fontes novas do A9? (TF-IDF)", "r6_factorial": "R6 — fatorial: contribuição, interação e ordem cumulativa (TF-IDF)",
          "r7_dose": "R7 — dose do corte (TF-IDF)", "r7_length_matched": "R7 — AUROC entre itens de tamanho parecido", "r8_source_id": "R8 — identificar a fonte sem o artefato (TF-IDF)",
          "r9_attribution": "R9 — peso do artefato no escore (TF-IDF)", "sensitivity": "Sensibilidades (S1–S3)", "controls": "Controles"}


def run_analysis(paths: Paths, params: dict[str, Any], out: Path | None = None) -> tuple[list[Path], dict[str, Any]]:
    e, master, root = params["e3"], int(params["seed"]), processed_root(paths)
    out = out or results_root(paths, "l")
    dets = list(e["detectors"])
    preds = {d: {p: pd.read_parquet(root / d / f"{p}.parquet") for p in ("RG", "LODO")} for d in dets}
    v2 = check_reference(paths, e, preds)
    items = load_inputs(paths)[0][["rid", "source", "label"]].reset_index(drop=True)
    cov = pd.read_parquet(root / "coverage.parquet")
    C = Cells({d: {p: P[p] if p == "RG" else P[p][P[p]["rid"].isin(items["rid"])] for p in P} for d, P in preds.items()}, items, cov, list(e["sources"]),
              int(e["n_boot"]), master, int(e["n_boot_auroc"]), int(e["min_touched"]))
    T = {**tables(C, e, dets, master), **extra_tables(paths, e, preds, items, cov, dets, master)}
    fl = plant_flip(preds["tfidf"]["RG"], cov, items, list(e["sources"]))
    T["controls"] = pd.concat([T["controls"], pd.DataFrame([{"controle": "positivo: atalho artificial", "medida": "flip", "valor": fl, "valor_ic": ""}])], ignore_index=True)
    pos, cr = T["controls"].iloc[:2]["valor"].to_numpy(), e["criteria"]
    neg = T["controls"][T["controls"]["controle"].str.startswith("negativo")]
    checks = {"V2_max_abs_diff": v2, "V3_controle_positivo_ok": bool(pos[0] >= cr["delta_id"] and pos[1] > 0 and fl >= cr["flip"]),
              "V4_controle_negativo_ok": bool(all(float(i.split(";")[0][1:]) <= 0 <= float(i.split(";")[1][:-1]) for i in neg["valor_ic"]))}
    w = [p for n in TITLES if n in T for p in write_table(T[n], out / n)]
    w.append(figure(C, dets, out / "fig_e3_l.png"))
    H = T["hypotheses"]
    notes = {"decisoes": dict(zip(H["hipotese"], H["decisao"], strict=True)), "checks": checks, "detectores": dets, "fontes": list(e["sources"])}
    w.append(write_json(notes, out / "report.json"))
    lv = 100 * (1 - float(e["alpha"]) / int(e["family_size"]))
    md = [f"# E3, parte L — efeito de cada artefato nos detectores lineares\n\nDecisões e sensibilidades com IC de {lv:.3f}%; leituras com IC de 95%. macro-F1 por fonte, média das 5 fontes.\n",
          *[f"\n## {TITLES[n]}\n\n{to_markdown(T[n])}" for n in TITLES if n in T], f"\n## Verificações\n\n{checks}\n"]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    return [*w, out / "report.md"], notes
