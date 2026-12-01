"""Caminhos, visões de caminhos e portão do adendo A2 (Estudo 4 com o encoder congelado).

Saídas:
    results/encoders/<rep>/a2/<parte>/            tabelas pequenas, versionadas (com ``_run.json``)
    data/processed/encoders/<rep>/a2/<parte>/      predições item a item (fora do git, DVC)

``ViewPaths`` é uma visão de ``Paths`` com entradas canônicas (corpus e splits auditados) e saídas
redirecionadas. Com ela, o avaliador CONGELADO de hipóteses (``provbias.experiments.hypotheses``) é
reaplicado sem alteração a predições derivadas (grade estendida, subconjunto sem truncamento).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)

ADDENDUM = "A2"
STUDIES = ("a2-probe", "a2-tension", "a2-erasure", "a2-cgrid", "a2-report")


@dataclass(frozen=True)
class ViewPaths(Paths):
    """Entradas canônicas; ``processed`` e ``results_for`` apontam para ``proc_dir``/``res_dir``."""

    proc_dir: Path | None = None
    res_dir: Path | None = None

    @property
    def processed(self) -> Path:
        return self.proc_dir

    @property
    def corpus(self) -> Path:
        return self.root / "data" / "processed" / "corpus.parquet"

    @property
    def splits(self) -> Path:
        return self.root / "data" / "processed" / "splits.parquet"

    def results_for(self, study: str, stage: str | None = None) -> Path:
        base = self.res_dir / study
        return base / stage if stage else base


def a2_results(paths: Paths, rep: str, part: str, exploratory: bool = False) -> Path:
    base = paths.root / "results" / "encoders" / rep / "a2"
    return (base / "exploratory" / part) if exploratory else (base / part)


def a2_processed(paths: Paths, rep: str, part: str, exploratory: bool = False) -> Path:
    base = paths.root / "data" / "processed" / "encoders" / rep / "a2"
    return (base / "exploratory" / part) if exploratory else (base / part)


def view(paths: Paths, rep: str, part: str, exploratory: bool = False) -> ViewPaths:
    return ViewPaths(paths.root, proc_dir=a2_processed(paths, rep, part, exploratory),
                     res_dir=a2_results(paths, rep, part, exploratory))


def artifacts(paths: Paths, rep: str) -> dict[str, Path]:
    """Artefatos (já existentes) lidos pelo A2, por caminho relativo. Os hashes ficam congelados."""
    emb = Path("data/processed/embeddings") / rep
    rel = [
        emb / "L0.npy", emb / "L0_index.parquet", emb / "L0_layers.npy",
        emb / "L4.npy", emb / "L4_index.parquet", emb / "L4_layers.npy",
        emb / "L5.npy", emb / "L5_index.parquet",
        Path("data/processed/predictions/e2.parquet"),                       # TF-IDF (E2 original)
        Path("data/processed/encoders") / rep / "predictions" / "e2.parquet",  # A1
        Path("results/e1/e1_details.json"),
        Path("results/encoders") / rep / "e1" / "e1_details.json",
        Path("results/encoders") / rep / "e1" / "e1_by_fold.csv",
        Path("results/encoders") / rep / "e1" / "e1_summary.csv",
        Path("results/encoders") / rep / "e1" / "hypotheses_e1.csv",
        Path("results/encoders") / rep / "e2" / "main" / "e2_model_selection.csv",
        Path("results/encoders") / rep / "e2" / "main" / "hypotheses_e2.csv",
        Path("results/encoders") / rep / "compare" / "compare_e2_detector.csv",
    ]
    return {p.as_posix(): paths.root / p for p in rel}


def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


def require_frozen_a2(paths: Paths, rep: str, study: str, allow_exploratory: bool = False) -> str:
    """Portão do A2: status congelado, estudo listado e hashes IGUAIS aos congelados para corpus,
    splits e cada artefato lido (embeddings por camada, predições do E2 e do A1, saídas do E1)."""
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    with open(p, encoding="utf-8") as fh:
        pr = yaml.safe_load(fh) or {}
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo A2 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo A2: {pr.get('studies')}")
    frozen: dict[str, Any] = dict(pr.get("artifacts_sha256") or {})
    current = artifacts(paths, rep)
    if set(frozen) != set(current):
        raise PreregistrationError(f"Artefatos diferem dos congelados: {sorted(set(frozen) ^ set(current))}")
    checks = {"corpus.parquet": (pr.get("corpus_sha256"), paths.root / "data" / "processed" / "corpus.parquet"),
              "splits.parquet": (pr.get("splits_sha256"), paths.root / "data" / "processed" / "splits.parquet")}
    checks.update({k: (frozen[k], v) for k, v in current.items()})
    for name, (want, path) in checks.items():
        if not path.exists():
            raise PreregistrationError(f"{name}: arquivo ausente ({path})")
        cur = sha256_file(path)
        if want != cur:
            raise PreregistrationError(f"{name}: hash atual ({cur[:12]}…) difere do congelado ({str(want)[:12]}…). "
                                       "Registre um desvio no adendo antes de prosseguir.")
    return "confirmatory"
