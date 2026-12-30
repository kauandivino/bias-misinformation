"""Caminhos, tarefas de GPU, artefatos congelados e portão do adendo A9.

Saídas:
    data/processed/a9/{corpus,splits}.parquet     (corpus antigo + fontes novas; protocolo NEW, fold new)
    data/processed/a9/embeddings/                 (BERTimbau congelado nas fontes novas; CPU)
    <out>/jobs/<id>/...                           (GPU; baixadas para data/external/a9_gpu)
    data/processed/a9/{l,g}/, results/a9/{data,l,g}/
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from provbias.a3.common import CONTENT_KEYS, content_sha256
from provbias.a8.common import Job
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)

ADDENDUM = "A9"
GPU_STUDIES = ("a9-gpu",)
CPU_STUDIES = ("a9-embed", "a9-linear", "a9-analysis")
PROTOCOL, FOLD = "NEW", "new"


@dataclass(frozen=True)
class A9Paths(Paths):
    """Os mesmos caminhos, com o corpus, a divisão e o registro de fontes do A9. O código de treino dos adendos
    anteriores (``load_inputs``, ``prepare``, ``fold_data``) funciona sem alteração sobre estes caminhos."""

    @property
    def raw(self) -> Path:                          # fora de data/raw, que é saída do estágio ``acquire`` congelado
        return self.root / "data" / "external" / "a9_raw"

    @property
    def corpus(self) -> Path:
        return self.root / "data" / "processed" / "a9" / "corpus.parquet"

    @property
    def splits(self) -> Path:
        return self.root / "data" / "processed" / "a9" / "splits.parquet"

    @property
    def sources_yaml(self) -> Path:
        return self.root / "configs" / "sources_a9.yaml"

    @property
    def sources_lock(self) -> Path:
        return self.root / "configs" / "sources_a9.lock.json"


def a9_paths(paths: Paths) -> A9Paths:
    return A9Paths(paths.root)


def jobs(a: dict[str, Any]) -> list[Job]:
    """Ordem = prioridade (pré-registro A9 §2.4): embeddings; depois, por semente, PoE e ERM de cada encoder."""
    m = a["matrix"]
    out = [Job("emb", e) for e in m["encoders"]]
    out += [Job("fit", e, method, FOLD, int(r), False, PROTOCOL) for r in m["replicates"] for method in ("poe", "erm") for e in m["encoders"]]
    if len({j.id for j in out}) != len(out):
        raise ValueError("tarefas repetidas na matriz do A9")
    return out


def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


def results_root(paths: Paths, part: str) -> Path:
    return paths.root / "results" / "a9" / part


def processed_root(paths: Paths) -> Path:
    return paths.root / "data" / "processed" / "a9"


def artifacts(paths: Paths, params: dict[str, Any]) -> dict[str, Path]:
    """Arquivos JÁ existentes lidos pelas partes de CPU (hashes congelados no preregistro_A9.yaml)."""
    c = params["a6"]["control"]
    names = [c["embeddings"], c["embeddings_index"], params["a9"]["linear"]["check_predictions"], "data/processed/corpus.parquet",
             "data/processed/splits.parquet"]
    return {n: paths.root / n for n in names}


def _load(paths: Paths) -> dict[str, Any]:
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def require_frozen_a9(paths: Paths, params: dict[str, Any], study: str, allow_exploratory: bool = False) -> str:
    """Status congelado, estudo listado, corpus e divisão do A9 iguais aos congelados (na GPU vale o hash do
    CONTEÚDO, como no A3/A5/A8) e, na CPU, os artefatos locais."""
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    pr = _load(paths)
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo A9 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo A9: {pr.get('studies')}")
    n = a9_paths(paths)
    checks = {"corpus.parquet": (pr.get("corpus_sha256"), n.corpus), "splits.parquet": (pr.get("splits_sha256"), n.splits)}
    if study in CPU_STUDIES:
        frozen, cur = dict(pr.get("artifacts_sha256") or {}), artifacts(paths, params)
        if set(frozen) != set(cur):
            raise PreregistrationError(f"Artefatos diferem dos congelados: {sorted(set(frozen) ^ set(cur))}")
        checks.update({k: (frozen[k], v) for k, v in cur.items()})
    content = pr.get("content_sha256") or {}
    for name, (want, path) in checks.items():
        if not path.exists():
            raise PreregistrationError(f"{name}: arquivo ausente ({path})")
        got = sha256_file(path)
        if got == want:
            continue
        if study in GPU_STUDIES and content.get(name) and content_sha256(path, CONTENT_KEYS[name]) == content[name]:
            log.warning("%s: bytes diferem (metadados de gravação), CONTEÚDO idêntico ao congelado", name)
            continue
        raise PreregistrationError(f"{name}: hash atual ({got[:12]}…) difere do congelado ({str(want)[:12]}…).")
    return "confirmatory"


BUNDLE_PATHS = ("src", "params.yaml", "configs", "projeto/preregistro_A9.md")


def check_bundle(paths: Paths, src: Path) -> str:
    """O código que rodou na GPU (``bundle.json``) não difere do congelado (V1)."""
    commit = json.loads((src / "bundle.json").read_text(encoding="utf-8"))["commit"]
    frozen = _load(paths)["frozen_commit"]
    if subprocess.run(["git", "diff", "--quiet", frozen, commit, "--", *BUNDLE_PATHS], cwd=paths.root).returncode != 0:
        raise RuntimeError(f"o código da GPU ({commit[:12]}) difere do congelado ({frozen[:12]}) ou o commit não existe aqui")
    return commit
