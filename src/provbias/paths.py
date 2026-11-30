"""Caminhos canônicos do projeto. Nenhum módulo deve montar caminhos de dados "à mão"."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Sobe a partir de ``start`` (ou do diretório atual) até achar ``params.yaml`` + ``configs/``.

    ``PROVBIAS_ROOT`` sobrepõe a busca (útil em servidores/containers).
    """
    env = os.environ.get("PROVBIAS_ROOT")
    if env:
        return Path(env).resolve()
    here = (start or Path.cwd()).resolve()
    for cand in (here, *here.parents):
        if (cand / "params.yaml").is_file() and (cand / "configs").is_dir():
            return cand
    raise RuntimeError(
        "Raiz do projeto não encontrada (procurei params.yaml + configs/). "
        "Rode a partir do repositório ou defina PROVBIAS_ROOT."
    )


@dataclass(frozen=True)
class Paths:
    root: Path

    @classmethod
    def discover(cls) -> Paths:
        return cls(find_project_root())

    # --- configuração ---
    @property
    def params(self) -> Path:
        return self.root / "params.yaml"

    @property
    def sources_yaml(self) -> Path:
        return self.root / "configs" / "sources.yaml"

    @property
    def sources_lock(self) -> Path:
        return self.root / "configs" / "sources.lock.json"

    # --- dados (fora do git) ---
    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def interim(self) -> Path:
        return self.data / "interim"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def corpus_raw(self) -> Path:
        """Corpus integrado ANTES da auditoria (todas as linhas, com duplicatas)."""
        return self.interim / "corpus_raw.parquet"

    @property
    def corpus(self) -> Path:
        """Corpus auditado (com flags, cluster_id e coluna ``keep``)."""
        return self.processed / "corpus.parquet"

    @property
    def splits(self) -> Path:
        return self.processed / "splits.parquet"

    # --- resultados (versionados no git; pequenos) ---
    @property
    def results(self) -> Path:
        return self.root / "results"

    def results_for(self, study: str, stage: str | None = None) -> Path:
        """``results/<estudo>[/<estágio>]`` — um diretório por estágio (exigência do DVC)."""
        return self.results / study / stage if stage else self.results / study
