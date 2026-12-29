"""Caminhos, artefatos congelados e portão do adendo A7 (as fontes são carregadas por ``a6.common``).

Saídas:
    data/processed/a7/draws.parquet   (por sorteio/réplica; fora do git, DVC)
    results/a7/                        (tabelas, decisões, figuras, relatório; no git)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from provbias.a6.common import artifacts as a6_artifacts
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)

ADDENDUM = "A7"
STUDIES = ("a7-joint",)


def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


def results_root(paths: Paths) -> Path:
    return paths.root / "results" / "a7"


def processed_root(paths: Paths) -> Path:
    return paths.root / "data" / "processed" / "a7"


def artifacts(paths: Paths, params: dict[str, Any]) -> dict[str, Path]:
    """Arquivos lidos pelo A7 (hashes congelados no preregistro_A7.yaml)."""
    a6, a7 = params["a6"], params["a7"]
    names = [a6["predictions"], a6["control"]["embeddings"], a6["control"]["embeddings_index"], a7["a6_draws"], a7["a6_base"]]
    known = a6_artifacts(paths, params)
    return {n: known.get(n, paths.root / n) for n in names}


def require_frozen_a7(paths: Paths, params: dict[str, Any], study: str, allow_exploratory: bool = False) -> str:
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    pr = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo A7 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo A7: {pr.get('studies')}")
    frozen = dict(pr.get("artifacts_sha256") or {})
    cur = artifacts(paths, params)
    if set(frozen) != set(cur):
        raise PreregistrationError(f"Artefatos diferem dos congelados: {sorted(set(frozen) ^ set(cur))}")
    checks = {"corpus.parquet": (pr.get("corpus_sha256"), paths.corpus), **{k: (frozen[k], v) for k, v in cur.items()}}
    for name, (want, path) in checks.items():
        if not path.exists():
            raise PreregistrationError(f"{name}: arquivo ausente ({path})")
        got = sha256_file(path)
        if got != want:
            raise PreregistrationError(f"{name}: hash atual ({got[:12]}…) difere do congelado ({str(want)[:12]}…).")
    return "confirmatory"
