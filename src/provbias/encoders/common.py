"""Caminhos da família e portão do adendo de pré-registro A1.

``FamilyPaths`` é uma VISÃO dos caminhos do projeto: as entradas (corpus e splits auditados) são as
mesmas, e as saídas vão para um espaço próprio da representação:

    results/encoders/<rep>/{e1, e2/main, e2/sensitivity/S*, compare}
    data/processed/encoders/<rep>/predictions/e2*.parquet

Com isso, o avaliador de hipóteses CONGELADO (``provbias.experiments.hypotheses``) é reutilizado sem
nenhuma alteração: ele lê e grava pelos mesmos nomes relativos, só que no espaço da família.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class FamilyPaths(Paths):
    rep: str = "bertimbau_base"

    @property
    def processed(self) -> Path:  # só as SAÍDAS da família (predições) passam por aqui
        return self.root / "data" / "processed" / "encoders" / self.rep

    @property
    def corpus(self) -> Path:
        return self.root / "data" / "processed" / "corpus.parquet"

    @property
    def splits(self) -> Path:
        return self.root / "data" / "processed" / "splits.parquet"

    def results_for(self, study: str, stage: str | None = None) -> Path:
        base = self.root / "results" / "encoders" / self.rep / study
        return base / stage if stage else base


def addendum_path(paths: Paths, addendum: str) -> Path:
    return paths.root / "projeto" / f"preregistro_{addendum}.yaml"


def embedding_files(paths: Paths, rep: str) -> list[Path]:
    """Matrizes e índices usados pela análise (não inclui as médias por camada, que o A1 não usa)."""
    d = paths.root / "data" / "processed" / "embeddings" / rep
    mats = [p for p in d.glob("L*.npy") if not p.stem.endswith("_layers")]
    return sorted([*mats, *d.glob("L*_index.parquet")], key=lambda p: p.name)


def require_frozen_addendum(paths: Paths, addendum: str, study: str, rep: str,
                            allow_exploratory: bool = False) -> str:
    """Como ``require_frozen_preregistration``, para um adendo: status congelado, estudo listado, e
    hashes IGUAIS aos congelados para corpus, splits e cada arquivo de embeddings usado."""
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    p = addendum_path(paths, addendum)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    with open(p, encoding="utf-8") as fh:
        pr = yaml.safe_load(fh) or {}
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo {addendum} com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo {addendum}: {pr.get('studies')}")
    checks = {"corpus.parquet": (pr.get("corpus_sha256"), paths.root / "data" / "processed" / "corpus.parquet"),
              "splits.parquet": (pr.get("splits_sha256"), paths.root / "data" / "processed" / "splits.parquet")}
    frozen_emb = pr.get("embeddings_sha256") or {}
    current = {f.name: f for f in embedding_files(paths, rep)}
    if set(frozen_emb) != set(current):
        raise PreregistrationError(f"Arquivos de embeddings diferem dos congelados: {sorted(set(frozen_emb) ^ set(current))}")
    checks.update({name: (frozen_emb[name], f) for name, f in current.items()})
    for name, (frozen, path) in checks.items():
        cur = sha256_file(path)
        if frozen != cur:
            raise PreregistrationError(f"{name}: hash atual ({cur[:12]}…) difere do congelado ({str(frozen)[:12]}…). "
                                       "Registre um desvio no adendo antes de prosseguir.")
    return "confirmatory"
