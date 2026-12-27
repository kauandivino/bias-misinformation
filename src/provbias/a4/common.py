"""Caminhos, artefatos congelados, portão e carga de dados do adendo A4.

Saídas:
    data/processed/a4/replicates.parquet   (todas as réplicas, longo; fora do git, DVC)
    results/a4/                             (tabelas, decisões, figuras, relatório; no git)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from provbias.eval.metrics import to_binary
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)

ADDENDUM = "A4"
STUDIES = ("a4-calibration",)


def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


def results_root(paths: Paths) -> Path:
    return paths.root / "results" / "a4"


def processed_root(paths: Paths) -> Path:
    return paths.root / "data" / "processed" / "a4"


def artifacts(paths: Paths, params: dict[str, Any]) -> dict[str, Path]:
    """Predições e tabelas do H3a lidas pelo A4 (hashes congelados no preregistro_A4.yaml)."""
    out = {}
    for m in params["a4"]["models"].values():
        for key in ("predictions", "h3a"):
            out[m[key]] = paths.root / m[key]
    return out


def require_frozen_a4(paths: Paths, params: dict[str, Any], study: str, allow_exploratory: bool = False) -> str:
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    pr = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo A4 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo A4: {pr.get('studies')}")
    checks = {"corpus.parquet": (pr.get("corpus_sha256"), paths.corpus)}
    frozen = dict(pr.get("artifacts_sha256") or {})
    cur = artifacts(paths, params)
    if set(frozen) != set(cur):
        raise PreregistrationError(f"Artefatos diferem dos congelados: {sorted(set(frozen) ^ set(cur))}")
    checks.update({k: (frozen[k], v) for k, v in cur.items()})
    for name, (want, path) in checks.items():
        if not path.exists():
            raise PreregistrationError(f"{name}: arquivo ausente ({path})")
        got = sha256_file(path)
        if got != want:
            raise PreregistrationError(f"{name}: hash atual ({got[:12]}…) difere do congelado ({str(want)[:12]}…).")
    return "confirmatory"


def load_sources(paths: Paths, params: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Por fonte: rids (ordenados), rótulos e, por modelo, (escore ID no RG, escore OOD no LODO).
    Também a lista de fontes ELEGÍVEIS (mesma regra do H3a: >= min_per_class por classe)."""
    a = params["a4"]
    corpus = pd.read_parquet(paths.corpus, columns=["rid", "source", "label", "keep"])
    corpus = corpus[corpus["keep"]].sort_values("rid", kind="mergesort")
    scores: dict[str, tuple[pd.Series, pd.Series]] = {}
    for name, m in a["models"].items():
        P = pd.read_parquet(paths.root / m["predictions"], columns=["scenario", "protocol", "rid", "score_F1"])
        P = P[P["scenario"] == a["scenario"]]
        out = []
        for proto in (a["id_protocol"], a["ood_protocol"]):
            d = P[P["protocol"] == proto]
            if not d["rid"].is_unique:
                raise ValueError(f"{name}/{proto}: item com mais de uma predição")
            out.append(d.set_index("rid")["score_F1"])
        scores[name] = (out[0], out[1])
    data: dict[str, dict[str, Any]] = {}
    for s, g in corpus.groupby("source", sort=True):
        rids = g["rid"].to_numpy()
        entry = {"rids": rids, "y": to_binary(g["label"].to_numpy()), "scores": {}}
        for name, (sid, sood) in scores.items():
            if not (set(rids) <= set(sid.index) and set(rids) <= set(sood.index)):
                raise ValueError(f"{name}: fonte {s} sem predição ID/OOD para todos os itens")
            entry["scores"][name] = (sid.loc[rids].to_numpy(dtype=float), sood.loc[rids].to_numpy(dtype=float))
        data[s] = entry
    mpc = int(a["min_per_class"])
    eligible = [s for s, e in data.items() if min(int(e["y"].sum()), int((1 - e["y"]).sum())) >= mpc]
    return data, eligible


def check_reproduces_h3a(paths: Paths, params: dict[str, Any], point: pd.DataFrame, tol: float = 1e-6) -> pd.DataFrame:
    """V2: FIX no ID e no OOD reproduz id_rg/ood_lodo (macro-F1) das tabelas congeladas do H3a."""
    rows = []
    for name, m in params["a4"]["models"].items():
        h = pd.read_csv(paths.root / m["h3a"])
        h = h[h["metric"] == "macro_f1"].set_index("source")
        for s in h.index:
            for side, col in (("ID_FIX", "id_rg"), ("OOD_FIX", "ood_lodo")):
                got = point.loc[(point["model"] == name) & (point["source"] == s) & (point["metric"] == side), "value"]
                g = float(got.iloc[0]) if len(got) else np.nan
                rows.append({"model": name, "source": s, "quantity": side, "a4": g, "h3a": float(h.loc[s, col]),
                             "abs_diff": abs(g - float(h.loc[s, col])), "ok": bool(abs(g - float(h.loc[s, col])) <= tol)})
    t = pd.DataFrame(rows)
    if not t["ok"].all():
        raise RuntimeError(f"V2 falhou: FIX não reproduz o H3a\n{t[~t['ok']]}")
    return t
