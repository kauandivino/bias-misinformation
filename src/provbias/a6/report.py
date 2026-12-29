"""Agregação, decisões (H8a, H8b), leituras (R1–R7), sensibilidades (S1–S5) e verificações do adendo A6."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a6.common import load_sources, processed_root, results_root
from provbias.a6.engine import Cfg, run_all
from provbias.utils.io import to_markdown, write_json, write_parquet, write_table
from provbias.utils.logging import get_logger
from provbias.utils.seeds import derive_seed

log = get_logger(__name__)

SUP, REF, INC = "suportada", "refutada", "inconclusiva"
LABELS = {"erm": "ERM", "rw": "reponderação", "poe": "PoE", "adv": "adversário", "dro": "Group DRO",
          "only_bert": "só os rótulos (BERTimbau congelado)", "only_tfidf": "só os rótulos (TF-IDF)"}


def ci(v: np.ndarray, level: float) -> tuple[float, float]:
    v = np.asarray(v, dtype=float)
    a = (1 - level) / 2
    lo, hi = np.quantile(v[~np.isnan(v)], [a, 1 - a])
    return float(lo), float(hi)


# ------------------------------------------------------------------------------- valores por fonte
class Values:
    """``get(fonte, modelo, medida)`` -> vetor [pontual, réplica 0, ..., réplica B−1].

    Medidas: FIX, O2, ID_FIX (sem rótulos) e <q>@<k> (média dos sorteios no pontual; um sorteio por
    réplica no bootstrap)."""

    def __init__(self, D: pd.DataFrame, B: pd.DataFrame):
        self.v: dict[tuple[str, str, str], np.ndarray] = {}
        for (s, m), g in B.groupby(["source", "model"], sort=True):
            g = g.sort_values("rep")
            for q in ("FIX", "O2", "ID_FIX"):
                if g[q].notna().any():
                    self.v[(s, m, q)] = g[q].to_numpy(float)
        cols = [c for c in D.columns if c not in ("source", "kind", "k", "rep", "model", "alpha")]
        for (s, m, k), g in D.groupby(["source", "model", "k"], sort=True):
            pt = g[g["kind"] == "point"]
            bo = g[g["kind"] == "boot"].sort_values("rep")
            for q in cols:
                if pt[q].notna().any():
                    self.v[(s, m, f"{q}@{k}")] = np.concatenate([[pt[q].mean()], bo[q].to_numpy(float)])

    def get(self, s: str, m: str, q: str) -> np.ndarray:
        return self.v[(s, m, q)]


Fn = Callable[[str, str], np.ndarray]        # (fonte, modelo) -> vetor


class Estimator:
    """Contrastes A(modelo) − média_r B(ERM_r), médias sobre fontes, com o ruído de semente do A5.

    A variância entre sementes de cada termo é medida nas 3 sementes do ERM, na MESMA quantidade e na
    mesma fonte (estimativa pontual); o termo do ERM entra dividido pelo nº de sementes."""

    def __init__(self, V: Values, sources: list[str], erm: list[str], master: int, erm_all: list[str] | None = None):
        self.V, self.sources, self.erm, self.master = V, sources, erm, master
        self.erm_all = erm_all or erm             # sementes usadas na variância (S1 muda só a referência)

    def q(self, name: str) -> Fn:
        return lambda s, m: self.V.get(s, m, name)

    def seed_var(self, f: Fn, s: str) -> float:
        return float(np.var([f(s, e)[0] for e in self.erm_all], ddof=1))

    def ref(self, f: Fn, s: str) -> np.ndarray:
        return np.mean([f(s, e) for e in self.erm], axis=0)

    def contrast(self, label: str, m: str, fa: Fn, fb: Fn | None = None, other: Fn | None = None,
                 sources: list[str] | None = None) -> dict[str, Any]:
        """Δ = média_s [A(m) − ERM(B)] (se ``fb``), − outro termo determinístico (se ``other``)."""
        src = sources or self.sources
        tot, var = 0.0, 0.0
        for s in src:
            d = fa(s, m)
            is_erm = m == "erm"
            if is_erm:                                   # o próprio ERM: média das sementes
                d = self.ref(fa, s)
            var += self.seed_var(fa, s) / (len(self.erm) if is_erm else 1)
            if fb is not None:
                d = d - self.ref(fb, s)
                var += self.seed_var(fb, s) / len(self.erm)
            if other is not None:
                d = d - other(s, m)
            tot = tot + d
        tot, sd = tot / len(src), float(np.sqrt(var)) / len(src)
        eps = np.random.default_rng(derive_seed(self.master, "a6", "seed_noise", label)).normal(0, sd, tot.size - 1)
        return {"point": float(tot[0]), "boot": tot[1:] + eps, "boot_items": tot[1:], "sd_seed": sd}


def decide(point: float, lo: float, hi: float, sesoi: float) -> str:
    return SUP if (point >= sesoi and lo > 0) else (REF if hi < sesoi else INC)


def direction(lo: float, hi: float) -> str:
    return "positivo" if lo > 0 else ("negativo" if hi < 0 else "compatível com igualdade")


# ------------------------------------------------------------------------------- decisões
def specs(a: dict[str, Any], k: int, E: Estimator, rule: str, ctl: str, suffix: str = "") -> dict[str, dict[str, Any]]:
    q = f"{rule}{suffix}@{k}"
    qc = f"K2{suffix}@{k}"
    return {"H8a": {"fa": E.q(q), "fb": E.q(q), "other": None, "sesoi": float(a["hypotheses"]["h8a"]["sesoi"]),
                    "desc": f"sem a mitigação: método + {k} rótulos − ERM + {k} rótulos"},
            "H8b": {"fa": E.q(q), "fb": None, "other": lambda s, m: E.V.get(s, f"only_{ctl}", qc),
                    "sesoi": float(a["hypotheses"]["h8b"]["sesoi"]),
                    "desc": f"sem o detector: método + {k} rótulos − treinado só nos {k} rótulos"}}


def hypothesis_rows(a: dict[str, Any], E: Estimator, k: int, rule: str, ctl: str, tag: str = "", suffix: str = "",
                    sources: list[str] | None = None, only: tuple[str, ...] = ("H8a", "H8b")) -> pd.DataFrame:
    level = 1 - float(a["alpha"]) / int(a["family_size"])
    rows = []
    for hid, sp in specs(a, k, E, rule, ctl, suffix).items():
        if hid not in only:
            continue
        for m in a["methods"]:
            c = E.contrast(f"{tag}{hid}·{m}", m, sp["fa"], sp["fb"], sp["other"], sources)
            lo, hi = ci(c["boot"], level)
            lo_i, hi_i = ci(c["boot_items"], level)
            rows.append({"hipotese": f"{hid}·{m}", "metodo": m, "estatistica": "Δ macro-F1 fora da fonte, " + sp["desc"],
                         "estimativa": c["point"], "ic_low": lo, "ic_high": hi, "ic_low_so_itens": lo_i,
                         "ic_high_so_itens": hi_i, "dp_semente": c["sd_seed"], "nivel": level,
                         "criterio": f">= {sp['sesoi']} e IC inf > 0; refutação se IC sup < {sp['sesoi']}",
                         "decisao": decide(c["point"], lo, hi, sp["sesoi"]), "direcao": direction(lo, hi)})
    return pd.DataFrame(rows)


def conjunction(H: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    dec, dr = dict(zip(H["hipotese"], H["decisao"], strict=True)), dict(zip(H["hipotese"], H["direcao"], strict=True))
    rows = []
    for m in methods:
        d = (dec[f"H8a·{m}"], dec[f"H8b·{m}"])
        rows.append({"metodo": m, "H8a": d[0], "H8a_direcao": dr[f"H8a·{m}"], "H8b": d[1], "H8b_direcao": dr[f"H8b·{m}"],
                     "receita_completa": SUP if d == (SUP, SUP) else (REF if REF in d else INC)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- leituras
def _row(c: dict[str, Any], **kw) -> dict[str, Any]:
    lo, hi = ci(c["boot"], 0.95)
    return {**kw, "estimativa": c["point"], "ic_low": lo, "ic_high": hi, "dp_semente": c["sd_seed"], "leitura": direction(lo, hi)}


def level_of(E: Estimator, label: str, m: str, f: Fn) -> dict[str, Any]:
    """Valor (não diferença) de um modelo, com ruído de semente; o controle não tem semente de treino."""
    if m.startswith("only_"):
        t = np.mean([f(s, m) for s in E.sources], axis=0)
        return {"point": float(t[0]), "boot": t[1:], "sd_seed": 0.0}
    return E.contrast(label, m, f)


def ladder(E: Estimator, a: dict[str, Any], k: int, rule: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R1: níveis de cada receita e o efeito de cada ingrediente; R2: interação mitigação × rótulos."""
    ctl = f"only_{a['control']['primary']}"
    ms = [*a["methods"], *a["descriptive_methods"]]
    lv = []
    for m in ["erm", *ms]:
        for q, rec in (("FIX", "limiar 0,5"), (f"{rule}@{k}", f"{k} rótulos no limiar"), ("O2", "limiar ótimo (oráculo)")):
            r = _row(level_of(E, f"R1|{m}|{q}", m, E.q(q)), modelo=m, receita=rec)
            r.pop("leitura")
            lv.append(r)
    r = _row(level_of(E, "R1|ctl", ctl, E.q(f"K2@{k}")), modelo=ctl, receita=f"treinado só nos {k} rótulos")
    r.pop("leitura")
    lv.append(r)
    ef = []
    qk, fx = E.q(f"{rule}@{k}"), E.q("FIX")

    def gain(s, m):
        return qk(s, m) - fx(s, m)

    for m in ms:
        ef.append(_row(E.contrast(f"R1|mitig_fix|{m}", m, fx, fx), metodo=m, efeito="mitigação, com limiar 0,5"))
        ef.append(_row(E.contrast(f"R1|mitig_k|{m}", m, qk, qk), metodo=m, efeito=f"mitigação, com {k} rótulos (H8a)"))
        ef.append(_row(E.contrast(f"R1|rotulos|{m}", m, gain), metodo=m, efeito=f"{k} rótulos no limiar, no modelo mitigado"))
        ef.append(_row(E.contrast(f"R1|total|{m}", m, qk, fx), metodo=m, efeito="receita completa − ERM com limiar 0,5"))
        ef.append(_row(E.contrast(f"R2|{m}", m, gain, gain), metodo=m, efeito="interação mitigação × rótulos (R2)"))
    ef.append(_row(E.contrast("R1|rotulos|erm", "erm", gain), metodo="erm", efeito=f"{k} rótulos no limiar, no ERM"))
    return pd.DataFrame(lv), pd.DataFrame(ef)


def budget_curve(E: Estimator, a: dict[str, Any], k_grid, k_main: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """R3: macro-F1 por k e regra; Δ método − ERM por k; e k rótulos com mitigação × k_main sem ela."""
    ctl = f"only_{a['control']['primary']}"
    lv, dl, eq = [], [], []
    for k in k_grid:
        for rule in ("K1", "K2", "K3"):
            f = E.q(f"{rule}@{k}")
            for m in ["erm", *a["methods"]]:
                r = _row(level_of(E, f"R3|{rule}|{k}|{m}", m, f), modelo=m, regra=rule, k=k)
                r.pop("leitura")
                lv.append(r)
            for m in a["methods"]:
                dl.append(_row(E.contrast(f"R3d|{rule}|{k}|{m}", m, f, f), metodo=m, regra=rule, k=k, contraste="método − ERM"))
        r = _row(level_of(E, f"R3|ctl|{k}", ctl, E.q(f"K2@{k}")), modelo=ctl, regra="K2", k=k)
        r.pop("leitura")
        lv.append(r)
        for m in a["methods"]:
            q = E.q(f"{a['rule']}@{k}")
            dl.append(_row(E.contrast(f"R3c|{k}|{m}", m, q, None, lambda s, _m, k=k: E.V.get(s, ctl, f"K2@{k}")), metodo=m,
                           regra=a["rule"], k=k, contraste="método − só os rótulos"))
            eq.append(_row(E.contrast(f"R3e|{k}|{m}", m, q, E.q(f"{a['rule']}@{k_main}")), metodo=m, k_com_mitigacao=k,
                           k_sem_mitigacao=k_main))
    return pd.DataFrame(lv), pd.DataFrame(dl), pd.DataFrame(eq)


def per_source(E: Estimator, a: dict[str, Any], k: int) -> pd.DataFrame:
    """R4: por fonte, os níveis e os contrastes das duas hipóteses (IC 95% com o ruído da fonte)."""
    ctl = f"only_{a['control']['primary']}"
    q, fx = E.q(f"{a['rule']}@{k}"), E.q("FIX")
    rows = []
    for s in E.sources:
        for m in [*a["methods"], *a["descriptive_methods"]]:
            for nome, c in (("método − ERM (k rótulos)", E.contrast(f"R4a|{s}|{m}", m, q, q, None, [s])),
                            ("método − só os rótulos", E.contrast(f"R4b|{s}|{m}", m, q, None,
                                                                  lambda s_, _m: E.V.get(s_, ctl, f"K2@{k}"), [s])),
                            ("receita completa − ERM com 0,5", E.contrast(f"R4c|{s}|{m}", m, q, fx, None, [s]))):
                rows.append(_row(c, fonte=s, metodo=m, contraste=nome, metodo_valor=float(q(s, m)[0]),
                                 erm_k=float(E.ref(q, s)[0]), erm_fix=float(E.ref(fx, s)[0]),
                                 so_rotulos=float(E.V.get(s, ctl, f"K2@{k}")[0])))
    return pd.DataFrame(rows)


def draw_risk(D: pd.DataFrame, a: dict[str, Any]) -> pd.DataFrame:
    """R5: risco de UM sorteio de k rótulos (quem aplica a receita só sorteia uma vez). Fração dos
    sorteios em que a receita fica abaixo do ERM com limiar 0,5 e do mesmo modelo com limiar 0,5, nos
    mesmos itens avaliados; percentis 5 e 95 do macro-F1."""
    P = D[D["kind"] == "point"]
    erm = P[P["model"].isin(a["erm_seeds"])].groupby(["source", "k", "rep"])["fix_sub"].mean()
    rows = []
    for (s, k, m), g in P[P["model"].isin(["erm", *a["methods"]])].groupby(["source", "k", "model"], sort=True):
        v = g[a["rule"]].to_numpy()
        base = erm.loc[(s, k)].reindex(g["rep"]).to_numpy()
        rows.append({"fonte": s, "k": k, "modelo": m, "media": v.mean(), "p05": np.quantile(v, 0.05), "p95": np.quantile(v, 0.95),
                     "frac_abaixo_erm_fixo": float(np.mean(v < base)),
                     "frac_abaixo_proprio_fixo": float(np.mean(v < g["fix_sub"].to_numpy()))})
    return pd.DataFrame(rows)


def recovered_drop(E: Estimator, a: dict[str, Any], k: int) -> pd.DataFrame:
    """R6: fração da queda dentro → fora da fonte (ERM, limiar 0,5) recuperada por cada receita. IC só
    dos itens (razão); numerador e denominador nas mesmas reamostras."""
    fx, q = E.q("FIX"), E.q(f"{a['rule']}@{k}")
    ref = np.mean([E.ref(fx, s) for s in E.sources], axis=0)
    drop = np.mean([E.V.get(s, "erm", "ID_FIX") for s in E.sources], axis=0) - ref
    rows = [{"receita": "queda total (ERM, 0,5)", "macro_f1": float(drop[0]), **dict(zip(("ic_low", "ic_high"), ci(drop[1:], 0.95), strict=True))}]

    def add(name, v):
        r = (v - ref) / drop
        lo, hi = ci(r[1:], 0.95)
        rows.append({"receita": name, "macro_f1": float(v[0]), "fracao_recuperada": float(r[0]), "ic_low": lo, "ic_high": hi})

    add(f"ERM + {k} rótulos", np.mean([E.ref(q, s) for s in E.sources], axis=0))
    for m in a["methods"]:
        add(f"{LABELS[m]}, limiar 0,5", np.mean([fx(s, m) for s in E.sources], axis=0))
        add(f"{LABELS[m]} + {k} rótulos", np.mean([q(s, m) for s in E.sources], axis=0))
    ctl = f"only_{a['control']['primary']}"
    add(LABELS[ctl], np.mean([E.V.get(s, ctl, f"K2@{k}") for s in E.sources], axis=0))
    return pd.DataFrame(rows)


def descriptive_methods(E: Estimator, a: dict[str, Any], k: int) -> pd.DataFrame:
    """R7: adv e dro nos mesmos dois contrastes das hipóteses (IC 95%; sem decisão)."""
    rows = []
    for hid, sp in specs(a, k, E, a["rule"], a["control"]["primary"]).items():
        for m in a["descriptive_methods"]:
            rows.append(_row(E.contrast(f"R7|{hid}|{m}", m, sp["fa"], sp["fb"], sp["other"]), metodo=m, contraste=sp["desc"]))
    return pd.DataFrame(rows)


def control_table(V: Values, D: pd.DataFrame, a: dict[str, Any], sources: list[str], k_grid, k_main: int) -> pd.DataFrame:
    rows = []
    P = D[(D["kind"] == "point") & D["model"].str.startswith("only_")]
    for (s, m, k), g in P.groupby(["source", "model", "k"], sort=True):
        r = {"fonte": s, "controle": m, "k": k, "macro_f1": V.get(s, m, f"K2@{k}")[0], "frac_uma_classe": g["fb1"].mean(),
             "penalidade_mediana": g["alpha"].median()}
        if k == k_main:
            r["auroc"] = V.get(s, m, f"auc@{k}")[0]
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- sensibilidades
def sensitivities(V: Values, sources: list[str], a: dict[str, Any], k: int, master: int) -> pd.DataFrame:
    erm = list(a["erm_seeds"])
    ctl = a["control"]["primary"]

    full = Estimator(V, sources, erm, master)
    env = Estimator(V, sources, erm[1:], master, erm_all=erm)
    parts = [("S1: referência só com as sementes r1 e r2", hypothesis_rows(a, env, k, a["rule"], ctl, "S1|", only=("H8a",))),
             (f"S2: regra {a['rule_sensitivity']} no lugar de {a['rule']}", hypothesis_rows(a, full, k, a["rule_sensitivity"], ctl, "S2|"))]
    for s in sources:
        rest = [x for x in sources if x != s]
        parts.append((f"S3: sem a fonte {s}", hypothesis_rows(a, full, k, a["rule"], ctl, f"S3|{s}|", sources=rest)))
    for c in a["control"]["sensitivity"]:
        parts.append((f"S4: controle {c}", hypothesis_rows(a, full, k, a["rule"], c, f"S4|{c}|", only=("H8b",))))
    parts.append(("S5: avaliação sem quase-duplicatas dos rotulados", hypothesis_rows(a, full, k, a["rule"], ctl, "S5|", suffix="x")))
    out = pd.concat([t.assign(sensibilidade=n) for n, t in parts], ignore_index=True)
    return out[["sensibilidade", "hipotese", "estimativa", "ic_low", "ic_high", "decisao", "direcao"]]


# ------------------------------------------------------------------------------- verificações
def check_a5_engine(paths, a: dict[str, Any], V: Values, k_grid, sources: list[str], tol: float = 1e-9) -> dict[str, Any]:
    """V2: FIX, O2, K1–K3 e fix_sub dos 5 modelos do A5 iguais às réplicas gravadas pelo A5 (pontual e
    as réplicas em comum). Falha = as sementes, os dados ou o motor não são os mesmos: a execução para."""
    A = pd.read_parquet(paths.root / a["a5_replicates"])
    names = {"FIX": "OOD_FIX", "O2": "OOD_O2", "ID_FIX": "ID_FIX"}
    names.update({f"{q}@{k}": f"OOD_{q}@{k}" for q in ("K1", "K2", "K3", "fix_sub") for k in k_grid})
    inv = {v: k for k, v in names.items()}
    A = A[A["metric"].isin(inv)]
    worst, n = 0.0, 0
    for (s, m, met), g in A.groupby(["source", "model", "metric"], sort=True):
        if s not in sources or (s, m, inv[met]) not in V.v:
            continue
        g = g.sort_values("rep")
        mine = V.get(s, m, inv[met])[: len(g)]
        if len(mine) != len(g):
            raise RuntimeError("V2: menos réplicas que o A5")
        worst = max(worst, float(np.max(np.abs(mine - g["value"].to_numpy()))))
        n += len(g)
    models = [a["erm_seeds"][0], *a["methods"], *a["descriptive_methods"]]
    want = len(sources) * (len(models) * (len(names) - 1) + 1)
    got = sum((s, m, q) in V.v for s in sources for m in models for q in names)
    if n == 0 or got != want or worst > tol:
        raise RuntimeError(f"V2 falhou: o A6 não reproduz as réplicas do A5 (|Δ| máx = {worst:.2e}, n = {n}, {got}/{want} séries)")
    return {"ok": True, "max_abs_diff": worst, "n": n}


def check_seed_table(paths, a: dict[str, Any], V: Values, sources: list[str], tol: float = 1e-9) -> dict[str, Any]:
    """V3: macro-F1 com limiar 0,5 dos 7 modelos (inclusive r1 e r2) igual à tabela publicada no A5."""
    t = pd.read_csv(paths.root / a["a5_seed_table"])
    t = t[t["metrica"] == "macro_f1"].set_index("fonte")
    models = [*a["erm_seeds"], *a["methods"], *a["descriptive_methods"]]
    worst = max(abs(V.get(s, m, "FIX")[0] - float(t.loc[s, m])) for s in sources for m in models)
    if worst > tol:
        raise RuntimeError(f"V3 falhou: limiar 0,5 não reproduz a tabela do A5 (|Δ| máx = {worst:.2e})")
    return {"ok": True, "max_abs_diff": float(worst), "n": len(sources) * len(models)}


def fallback_table(D: pd.DataFrame, a: dict[str, Any]) -> pd.DataFrame:
    """V4: sorteios com uma classe só (sem ordenação possível no controle; recuo do K1)."""
    P = D[(D["kind"] == "point") & (D["model"] == a["erm_seeds"][0])]
    t = P.groupby(["source", "k"], sort=True)["fb1"].mean().rename("frac_uma_classe").reset_index()
    t["sinalizado"] = (t["k"] >= 20) & (t["frac_uma_classe"] > 0.05)
    return t


# ------------------------------------------------------------------------------- figuras
BLUE, ORANGE, GREEN, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a", "#191919", "#666666"
SERIES = {"erm": (GRAY, "o"), "rw": (BLUE, "s"), "poe": (ORANGE, "D"), "only_bert": (GREEN, "^")}


def _style(ax, grid: str):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c8c8c8")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis=grid, color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def fig_recipes(L: pd.DataFrame, a: dict[str, Any], k: int, n_src: int, out: Path) -> Path:
    """Macro-F1 médio fora da fonte de cada receita (R1)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ctl = f"only_{a['control']['primary']}"
    rows = [("erm", "limiar 0,5", "ERM, limiar 0,5"), *[(m, "limiar 0,5", f"{LABELS[m]}, limiar 0,5") for m in a["methods"]],
            (ctl, f"treinado só nos {k} rótulos", f"só os {k} rótulos, sem detector"),
            ("erm", f"{k} rótulos no limiar", f"ERM + {k} rótulos"),
            *[(m, f"{k} rótulos no limiar", f"{LABELS[m]} + {k} rótulos") for m in a["methods"]]]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    yy = np.arange(len(rows))[::-1]
    for y, (m, rec, _) in zip(yy, rows, strict=True):
        r = L[(L["modelo"] == m) & (L["receita"] == rec)].iloc[0]
        col, mk = SERIES.get(m, (GREEN, "^"))
        ax.plot([r["ic_low"], r["ic_high"]], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(r["estimativa"], y, mk, color=col, ms=8, mec="white", mew=1)
        ax.text(r["ic_high"] + 0.004, y, f"{r['estimativa']:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(yy)
    ax.set_yticklabels([x[2] for x in rows], fontsize=8, color=INK)
    ax.set_xlabel(f"macro-F1 fora da fonte (média de {n_src} fontes; IC 95% com ruído de semente)", fontsize=8, color=INK2)
    ax.margins(x=0.12)
    _style(ax, "x")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_budget(C: pd.DataFrame, a: dict[str, Any], k_grid, n_src: int, out: Path) -> Path:
    """Macro-F1 médio fora da fonte por orçamento de rótulos (R3)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ctl = f"only_{a['control']['primary']}"
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for m in ["erm", *a["methods"], ctl]:
        r = C[(C["modelo"] == m) & (C["regra"] == ("K2" if m == ctl else a["rule"]))].sort_values("k")
        col, mk = SERIES.get(m, (GREEN, "^"))
        ax.plot(r["k"], r["estimativa"], color=col, lw=2, marker=mk, ms=7, mec="white", mew=1,
                label="só os rótulos, sem detector" if m == ctl else LABELS[m] + " + rótulos no limiar")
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


# ------------------------------------------------------------------------------- execução
def run_combine(paths, params: dict[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    a = params["a6"]
    cfg = Cfg.from_params(params)
    k, k_grid, master = cfg.a4.k_main, cfg.a4.k_grid, int(params["seed"])
    out, proc = results_root(paths), processed_root(paths)
    if params.get("_a6_out"):                          # modo exploratório: nunca sobrescreve o confirmatório
        out, proc = Path(params["_a6_out"]), proc / "exploratory"
    src = load_sources(paths, params)
    names = sorted(src)
    log.info("A6: fontes elegíveis %s", names)
    D, B = run_all(src, cfg, int(a["n_jobs"]), int(a["chunk"]))
    V = Values(D, B)
    v2 = check_a5_engine(paths, a, V, k_grid, names)
    v3 = check_seed_table(paths, a, V, names)
    log.info("A6: V2 %s; V3 %s", v2, v3)
    v4 = fallback_table(D, a)

    E = Estimator(V, names, list(a["erm_seeds"]), master)
    H = hypothesis_rows(a, E, k, a["rule"], a["control"]["primary"])
    J = conjunction(H, list(a["methods"]))
    L, F = ladder(E, a, k, a["rule"])
    C, DL, EQ = budget_curve(E, a, k_grid, k)
    tabs = {"hypotheses_a6": H, "full_recipe": J, "sensitivity": sensitivities(V, names, a, k, master),
            "r1_levels": L, "r1_r2_effects": F, "r3_budget_levels": C, "r3_budget_contrasts": DL,
            "r3_label_equivalence": EQ, "r4_per_source": per_source(E, a, k), "r5_draw_risk": draw_risk(D, a),
            "r6_recovered_drop": recovered_drop(E, a, k), "r7_other_methods": descriptive_methods(E, a, k),
            "control_only_labels": control_table(V, D, a, names, k_grid, k), "check_v4_single_class": v4}
    written = [write_parquet(D, proc / "draws.parquet"), write_parquet(B, proc / "base.parquet")]
    for n, t in tabs.items():
        written += write_table(t, out / n)
    written += [fig_recipes(L, a, k, len(names), out / "fig_a6_recipes.png"),
                fig_budget(C, a, k_grid, len(names), out / "fig_a6_budget.png")]
    notes = {"decisions": dict(zip(H["hipotese"], H["decisao"], strict=True)),
             "directions": dict(zip(H["hipotese"], H["direcao"], strict=True)),
             "full_recipe": dict(zip(J["metodo"], J["receita_completa"], strict=True)), "eligible": names,
             "checks": {"V2_a5_engine": v2, "V3_seed_table": v3, "V4_flags": int(v4["sinalizado"].sum())}}
    written.append(write_json(notes, out / "report_a6.json"))
    titles = {"hypotheses_a6": "Decisões", "full_recipe": "Receita completa (H8a e H8b)", "sensitivity": "Sensibilidades (S1–S5)",
              "r1_levels": "R1 — nível de cada receita", "r1_r2_effects": "R1/R2 — efeito de cada ingrediente e interação",
              "r3_budget_levels": "R3 — orçamento de rótulos: níveis", "r3_budget_contrasts": "R3 — orçamento de rótulos: contrastes",
              "r3_label_equivalence": f"R3 — k rótulos com mitigação − {k} rótulos sem mitigação",
              "r4_per_source": "R4 — por fonte", "r5_draw_risk": "R5 — risco de um único sorteio",
              "r6_recovered_drop": "R6 — fração da queda recuperada", "r7_other_methods": "R7 — adversário e Group DRO",
              "control_only_labels": "Controle treinado só nos rótulos", "check_v4_single_class": "V4 — sorteios com uma classe só"}
    md = ["# A6 — mitigação no treino + poucos rótulos no limiar\n",
          f"Média de {len(names)} fontes nunca vistas no treino. ERM = média de {len(a['erm_seeds'])} sementes. Decisões com IC de "
          f"{100 * (1 - float(a['alpha']) / int(a['family_size'])):.2f}%; leituras com IC de 95%. Os IC somam a amostragem dos "
          "itens, o sorteio dos rótulos e a variabilidade entre sementes de treino.\n"]
    for n, t in tabs.items():
        md += [f"\n## {titles[n]}\n", to_markdown(t)]
    md += ["\n## Verificações\n", f"- V2 (reproduz as réplicas do A5): {v2}", f"- V3 (reproduz a tabela de sementes do A5): {v3}",
           f"- V4 (combinações com > 5% de sorteios de uma classe, k ≥ 20): {int(v4['sinalizado'].sum())}\n"]
    p = out / "report_a6.md"
    p.write_text("\n".join(md), encoding="utf-8", newline="\n")
    written.append(p)
    return written, notes
