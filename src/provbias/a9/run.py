"""Montagem das duas partes do A9: L (lineares, CPU) e G (saídas da GPU). O motor de sorteios é o do A8."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from provbias.a6.control import standardize
from provbias.a8.common import Job
from provbias.a8.engine import Cfg, Det, PartSource, run_all
from provbias.a8.run import GpuOutputs, quality
from provbias.a9.common import a9_paths, jobs, processed_root, results_root
from provbias.a9.linear import JointStore, check_fits, predictions
from provbias.a9.report import build
from provbias.paths import Paths
from provbias.utils.io import write_parquet
from provbias.utils.logging import get_logger

log = get_logger(__name__)


def config(params: dict[str, Any]) -> Cfg:
    a = params["a9"]
    return replace(Cfg.from_params(params), k_grid=tuple(int(k) for k in a["k_grid"]), k_main=int(a["k_main"]), n_point=int(a["n_point_draws"]),
                   n_boot=int(a["n_boot"]), m=int(a["draws_per_boot"]))


def _dirs(paths: Paths, params: dict[str, Any], part: str) -> tuple[Path, Path]:
    if params.get("_a9_out"):                       # exploratório: nunca sobrescreve o confirmatório
        return Path(params["_a9_out"]) / part, processed_root(paths) / "exploratory"
    return results_root(paths, part), processed_root(paths)


def items(paths: Paths, a: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Itens de cada fonte nova, em ordem de ``rid``."""
    c = pd.read_parquet(a9_paths(paths).corpus, columns=["rid", "source", "label", "cluster_id", "role", "keep", "weak_label"])
    c = c[(c["role"] == "new") & c["keep"]].assign(rid=lambda d: d["rid"].astype(object), y=lambda d: (d["label"] == "fake").astype(int))
    names = [s for g in a["groups"].values() for s in g]
    if set(names) != set(c["source"]):
        raise RuntimeError(f"fontes do corpus ({sorted(set(c['source']))}) diferem das dos parâmetros")
    return {s: c[c["source"] == s].sort_values("rid", kind="mergesort").reset_index(drop=True) for s in names}


def make_sources(it: dict[str, pd.DataFrame], P: pd.DataFrame, dets: list[tuple[str, str, int, str]], locals_: dict[str, Any]) -> list[PartSource]:
    """``dets``: (membro, método, semente, encoder local); ``P``: coluna ``<membro>_<método>_r<semente>`` por rid."""
    out = []
    for s, d in it.items():
        p, r = P.loc[d["rid"]], d["rid"].to_numpy()
        if not (np.isfinite(p.to_numpy(float)).all() and p.to_numpy().min() >= 0 and p.to_numpy().max() <= 1):
            raise RuntimeError(f"{s}: probabilidades inválidas")
        ps = PartSource(s, d["y"].to_numpy(), pd.factorize(d["cluster_id"])[0], {n: standardize(f(r)) for n, f in locals_.items()})
        ps.dets = [Det(m, me, rep, loc, p[f"{m}_{me}_r{rep}"].to_numpy(float)) for m, me, rep, loc in dets]
        out.append(ps)
    return out


def untied(it: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame] | None:
    """S6: WhaVax sem as mensagens em que os quatro anotadores empataram."""
    d = it.get("whavax")
    return None if d is None or not d["weak_label"].any() else {"whavax": d[~d["weak_label"]].reset_index(drop=True)}


def analyse(it, P, dets, locals_, params: dict[str, Any], part: str, dirs, checks, more) -> tuple[list[Path], dict[str, Any]]:
    a, cfg = params["a9"], config(params)
    parts = make_sources(it, P, dets, locals_)
    D = run_all(parts, cfg, int(a["n_jobs"]), int(a["chunk"]))
    u = untied(it)
    DU = run_all(make_sources(u, P, dets, locals_), cfg, int(a["n_jobs"]), int(a["chunk"])) if u else None
    q = quality(parts)
    return build(D, DU, parts, a, cfg, part, *dirs, checks, {"r7_detectors": (q, "R7 — detectores nas fontes novas, sem nenhum rótulo"), **more})


def run_linear(paths: Paths, params: dict[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    out, proc = _dirs(paths, params, "l")
    checks = {"V2_ajuste_linear": check_fits(paths, params)}
    log.info("A9-L: %s", checks)
    store = JointStore(paths)
    P, info = predictions(paths, params, store)
    names = list(params["a9"]["linear"]["detectors"])
    Q = P.set_index("rid").rename(columns={f"{m}_{n}": f"{n}_{m}_r0" for n in names for m in ("poe", "erm")})
    w = write_parquet(P, proc / "l" / "predictions.parquet")
    written, notes = analyse(items(paths, params["a9"]), Q, [(n, m, 0, "bert") for n in names for m in ("poe", "erm")],
                             {"bert": lambda r: store.rows("L0", r)}, params, "l", (out, proc), checks, {"linear_fits": (info, "Ajustes lineares")})
    return [w, *written], notes


def run_analysis(paths: Paths, params: dict[str, Any], src: Path, tol: float = 1e-2) -> tuple[list[Path], dict[str, Any]]:
    a, G = params["a9"], GpuOutputs(src)
    todo = jobs(a)
    missing = [j.id for j in todo if not G.done(j)]
    if missing:
        raise RuntimeError(f"faltam {len(missing)} tarefas: {missing}")
    recs = {j.id: G.record(j) for j in todo}                  # confere os SHA-256
    it = items(paths, a)
    fits = [j for j in todo if j.kind == "fit"]
    rids = np.concatenate([d["rid"].to_numpy() for d in it.values()])
    P = {}
    for j in fits:
        p = pd.read_parquet(src / "jobs" / j.id / "preds.parquet").set_index("rid")["score"]
        if len(p) != rids.size or set(p.index) != set(rids):
            raise RuntimeError(f"{j.id}: itens de teste diferem dos das fontes novas")
        P[f"{j.encoder}_{j.method}_r{j.replicate}"] = p.loc[rids].to_numpy(float)

    def rows(e):
        X, row = G.emb(Job("emb", e))
        return lambda r: np.asarray(X[row.loc[r].to_numpy()], dtype=np.float32)

    locals_ = {e: rows(e) for e in a["matrix"]["encoders"]}
    base = "bertimbau_base"                                   # V3: a GPU reproduz o embedding calculado nesta CPU
    diff = float(np.abs(locals_[base](rids) - JointStore(paths).rows("L0", rids)).max())
    if not diff <= tol:
        raise RuntimeError(f"V3 falhou: o embedding da GPU difere do da CPU (|Δ| máx = {diff:.2e})")
    checks = {"V3_embedding_max_abs_diff": diff, "V4_degenerados": [i for i, r in recs.items() if r.get("degenerate")],
              "horas_gpu": round(sum(r["seconds"] for r in recs.values()) / 3600, 2)}
    log.info("A9-G: %s", checks)
    return analyse(it, pd.DataFrame(P, index=rids), [(j.encoder, j.method, j.replicate, j.encoder) for j in fits], locals_, params, "g",
                   _dirs(paths, params, "g"), checks, {})
