"""Montagem das duas partes do A8 a partir dos arquivos congelados (L) e das saídas da GPU (G)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student

from provbias.a4 import methods as M
from provbias.a6.common import Source, load_sources
from provbias.a6.control import FewShot, standardize
from provbias.a7.joint import standardized_logit
from provbias.a8.common import Job, jobs, processed_root, results_root
from provbias.a8.engine import Cfg, Det, PartSource, run_all, zscore
from provbias.a8.gpu import adapt_plan
from provbias.a8.linear import predictions
from provbias.a8.report import NAMES, build, check_a7
from provbias.eval.metrics import auroc
from provbias.utils.hashing import sha256_file
from provbias.utils.io import write_parquet
from provbias.utils.logging import get_logger

log = get_logger(__name__)


def _dirs(paths, params: dict[str, Any], part: str) -> tuple[Path, Path]:
    if params.get("_a8_out"):                       # exploratório: nunca sobrescreve o confirmatório
        return Path(params["_a8_out"]) / part, processed_root(paths) / "exploratory"
    return results_root(paths, part), processed_root(paths)


def quality(parts: list[PartSource]) -> pd.DataFrame:
    """Qualidade de cada detector fora da fonte (média das fontes e por fonte)."""
    T = pd.DataFrame([{"modelo": NAMES.get(d.member, d.member), "metodo": d.method, "semente": d.replicate, "fonte": s.name,
                       "auroc": auroc(s.y, d.p), "macro_f1_limiar_05": M.macro_f1_at(s.y, d.p, 0.5)}
                      for s in parts for d in s.dets if d.role != "check"])
    m = T.groupby(["modelo", "metodo", "semente"], as_index=False)[["auroc", "macro_f1_limiar_05"]].mean().assign(fonte="média")
    return pd.concat([m[T.columns], T], ignore_index=True)


# ----------------------------------------------------------------------------------- parte L
def linear_sources(src: dict[str, Source], P: pd.DataFrame, names: list[str]) -> list[PartSource]:
    out = []
    for n, s in sorted(src.items()):
        p = P[P["source"] == n].set_index("rid").loc[s.rids]
        if not np.array_equal(p["y"].to_numpy(int), s.y):
            raise RuntimeError(f"{n}: rótulos desalinhados")
        ps = PartSource(n, s.y, s.clusters, {"bert": standardize(s.emb)})
        ps.dets = [Det(r, m, 0, "bert", p[f"{m}_{r}"].to_numpy(float)) for r in names for m in ("poe", "erm")]
        ps.dets.append(Det("bertimbau_ft", "erm", 1, "bert", s.ood["erm_r1"], role="check"))
        out.append(ps)
    return out


V2_L = {"only|bert": "only_bert", "det|bertimbau_ft_erm_r1": "erm_r1", "sum|bertimbau_ft_erm_r1": "avg_erm_r1"}
V2_G = {"only|bertimbau_base": "only_bert", **{f"{a}|bertimbau_base_erm_r{r}": f"{b}erm_r{r}" for a, b in (("det", ""), ("sum", "avg_")) for r in (1, 2)}}


def run_linear(paths, params: dict[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    a, (out, proc) = params["a8"], _dirs(paths, params, "l")
    P, info = predictions(paths, params)
    written = [write_parquet(P, proc / "l" / "predictions.parquet")]
    parts = linear_sources(load_sources(paths, params), P, list(a["linear"]["detectors"]))
    D = run_all(parts, Cfg.from_params(params), int(a["n_jobs"]), int(a["chunk"]))
    checks = {"V2_a7": check_a7(D, pd.read_parquet(paths.root / a["a7_draws"]), V2_L)}
    log.info("A8-L: %s", checks)
    w, notes = build(D, parts, params, "l", out, proc, checks,
                     {"detectors": (quality(parts), "Detectores fora da fonte"), "linear_fits": (info, "Ajustes lineares (PoE)")})
    return written + w, notes


# ----------------------------------------------------------------------------------- parte G
class GpuOutputs:
    """Saídas da GPU, com os SHA-256 de cada ``job.json`` conferidos."""

    def __init__(self, src: Path):
        self.src = src

    def done(self, j: Job) -> bool:
        return (self.src / "jobs" / j.id / "job.json").exists()

    def record(self, j: Job) -> dict[str, Any]:
        d = self.src / "jobs" / j.id
        r = json.loads((d / "job.json").read_text(encoding="utf-8"))
        for n, h in r["sha256"].items():
            if sha256_file(d / n) != h:
                raise RuntimeError(f"{j.id}: {n} corrompido (SHA-256 diferente do registrado)")
        return r

    def emb(self, j: Job) -> tuple[np.ndarray, pd.Series]:
        d = self.src / "jobs" / j.id
        rids = pd.read_parquet(d / "rids.parquet")["rid"].to_numpy()
        return np.load(d / "last.npy", mmap_mode="r"), pd.Series(np.arange(rids.size), index=rids)

    def fit(self, j: Job, rids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.src / "jobs" / j.id
        p = pd.read_parquet(d / "preds.parquet")
        if set(p["rid"]) != set(rids) or len(p) != rids.size:
            raise RuntimeError(f"{j.id}: itens de teste diferem dos da fonte")
        row = pd.Series(np.arange(len(p)), index=p["rid"].to_numpy()).loc[rids].to_numpy()
        return p["score"].to_numpy(float)[row], np.load(d / "rep.npy")[row].astype(np.float32)


def gpu_sources(src: dict[str, Source], G: GpuOutputs, a: dict[str, Any], tol: float = 1e-2) -> tuple[list[PartSource], dict[str, Any]]:
    core, opt = jobs(a, "nucleo"), jobs(a, "opcional")
    missing = [j.id for j in core if not G.done(j)]
    if missing:
        raise RuntimeError(f"faltam {len(missing)} tarefas do núcleo: {missing}")
    encs = [e for e in a["matrix"]["optional_encoders"] if all(G.done(j) for j in opt if j.encoder == e)]
    use = core + [j for j in opt if j.encoder in encs]
    recs = {j.id: G.record(j) for j in use}
    fits, base_encs = [j for j in use if j.kind == "fit"], a["matrix"]["erm_from_a5"]
    out, worst = [], 0.0
    for n, s in sorted(src.items()):
        ps = PartSource(n, s.y, s.clusters, {})
        for e in [*a["matrix"]["encoders"], *encs]:
            X, row = G.emb(Job("emb", e))
            x = np.asarray(X[row.loc[s.rids].to_numpy()], dtype=np.float32)
            if e in base_encs:                                  # V3: a GPU reproduz o embedding do A1 (CPU)
                worst = max(worst, float(np.abs(x - s.emb).max()))
                x = s.emb
            ps.locals[e] = standardize(x)
        for j in (j for j in fits if j.fold == n):
            p, rep = G.fit(j, s.rids)
            ps.dets.append(Det(j.encoder, j.method, j.replicate, j.encoder, p, standardize(rep),
                               "decision" if j.encoder in a["matrix"]["encoders"] else "optional"))
        for e in base_encs:
            ps.dets += [Det(e, "erm", int(r), e, s.ood[f"erm_r{r}"]) for r in a["matrix"]["replicates"]]
        ps.dets.sort(key=lambda d: (d.role != "decision", [*a["matrix"]["encoders"], *encs].index(d.member), d.method != "poe", d.replicate))
        out.append(ps)
    if not worst <= tol:
        raise RuntimeError(f"V3 falhou: o embedding da GPU difere do A1 (|Δ| máx = {worst:.2e})")
    return out, {"V3_embedding_max_abs_diff": worst, "V4_degenerados": [i for i, r in recs.items() if r.get("degenerate")],
                 "opcionais": encs, "horas_gpu": round(sum(r["seconds"] for r in recs.values()) / 3600, 2)}


def adaptation(parts: list[PartSource], src: dict[str, Source], G: GpuOutputs, params: dict[str, Any]) -> pd.DataFrame:
    """R7: ajuste fino continuado contra as outras receitas, nos mesmos sorteios e no mesmo subconjunto. O IC
    é o t sobre os sorteios (média de fontes e modelos por sorteio)."""
    a, cfg = params["a8"], Cfg.from_params(params)
    rows = []
    for ps in parts:
        s = src[ps.name]
        ev, draws = adapt_plan(s.rids, ps.name, a, cfg.master)
        for d in ps.dets:
            j = Job("fit", d.member, d.method, ps.name, d.replicate, True)
            f = G.src / "jobs" / j.id / "adapt.parquet"
            if d.role != "decision" or not f.exists():
                continue
            A = pd.read_parquet(f).set_index(["k", "draw", "rid"])["score"].sort_index()
            lab = pd.read_parquet(f.with_name("adapt_labels.parquet"))
            few, rep, z = FewShot(ps.locals[d.local], cfg.alphas), FewShot(d.rep, cfg.alphas), standardized_logit(d.p)
            for (k, r), cal in draws.items():
                if set(lab.loc[(lab["k"] == k) & (lab["draw"] == r), "rid"]) != set(s.rids[cal]):
                    raise RuntimeError(f"{j.id}: sorteio k={k}, r={r} diferente do da análise")
                yc = s.y[cal]
                if yc.min() == yc.max():
                    continue
                o = few.scores(cal, yc)[0]
                V = {"ajuste fino continuado": A.loc[(k, r)].loc[s.rids[ev]].to_numpy(float), "soma com PoE": (z + zscore(o))[ev],
                     "só os rótulos": o[ev], "PoE, limiar ajustado": z[ev], "treino sobre a representação do PoE": rep.scores(cal, yc)[0][ev]}
                m, q = ~np.isin(ev, cal), (yc.sum() + 1) / (yc.size + 2)
                rows += [{"k": k, "draw": r, "fonte": ps.name, "membro": d.member, "receita": n,
                          "f1": M.macro_f1_at(s.y[ev][m], v[m], M.quantile_threshold(v, q))} for n, v in V.items()]
    T = pd.DataFrame(rows)
    if T.empty:
        return T
    # média balanceada: primeiro por fonte e modelo dentro do sorteio
    W = T.pivot_table(index=["k", "draw", "fonte", "membro"], columns="receita", values="f1").groupby(level=["k", "draw"]).mean()
    out = []
    for k, g in W.groupby(level="k"):
        for n in g.columns:
            x = (g["ajuste fino continuado"] - g[n]).to_numpy()
            h = float(student.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else np.nan
            out.append({"k": k, "receita": n, "macro_f1": float(g[n].mean()), "ajuste_continuado_menos_receita": float(x.mean()),
                        "ic_low": float(x.mean() - h), "ic_high": float(x.mean() + h), "sorteios": int(x.size)})
    return pd.DataFrame(out)


def run_analysis(paths, params: dict[str, Any], src_dir: Path) -> tuple[list[Path], dict[str, Any]]:
    a, (out, proc) = params["a8"], _dirs(paths, params, "g")
    src, G = load_sources(paths, params), GpuOutputs(src_dir)
    parts, checks = gpu_sources(src, G, a)
    R7 = adaptation(parts, src, G, params)
    D = run_all(parts, Cfg.from_params(params), int(a["n_jobs"]), int(a["chunk"]))
    checks["V2_a7"] = check_a7(D, pd.read_parquet(paths.root / a["a7_draws"]), V2_G)
    log.info("A8-G: %s", checks)
    return build(D, parts, params, "g", out, proc, checks,
                 {"detectors": (quality(parts), "Detectores fora da fonte"),
                  "r7_adaptation": (R7, "R7 — ajuste fino continuado nos k rótulos (10 sorteios, até 3.000 itens por fonte)")})
