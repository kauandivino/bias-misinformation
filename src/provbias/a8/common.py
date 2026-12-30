"""Tarefas de GPU, caminhos, artefatos congelados e portão do adendo A8.

Saídas:
    <out>/jobs/<id>/...                          (GPU; baixadas para data/external/a8_gpu)
    data/processed/a8/l/predictions.parquet      (parte L: detectores lineares no LODO)
    data/processed/a8/{l,g}/replicates.parquet
    results/a8/{l,g}/
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from provbias.a3.common import CONTENT_KEYS, content_sha256
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)

ADDENDUM = "A8"
GPU_STUDIES = ("a8-gpu",)
CPU_STUDIES = ("a8-linear", "a8-analysis")
TIERS = ("nucleo", "opcional", "tudo")


@dataclass(frozen=True)
class Job:
    kind: str                # emb (embedding congelado) | fit (ajuste fino)
    encoder: str
    method: str = "none"     # erm | poe
    fold: str = "all"        # fonte deixada de fora (LODO)
    replicate: int = 0
    adapt: bool = False      # continua o ajuste fino em k rótulos (leitura R7)
    protocol: str = "LODO"

    @property
    def id(self) -> str:
        return f"emb_{self.encoder}" if self.kind == "emb" else f"{self.encoder}_{self.method}_{self.fold}_r{self.replicate}"


def jobs(a: dict[str, Any], tier: str = "nucleo") -> list[Job]:
    """Ordem = prioridade (pré-registro A8 §2.3): embeddings; PoE r1; ERM r1; PoE r2; ERM r2; opcionais."""
    if tier not in TIERS:
        raise ValueError(f"nível desconhecido: {tier}")
    out: list[Job] = []
    m = a["matrix"]
    if tier in ("nucleo", "tudo"):
        out += [Job("emb", e) for e in m["encoders"]]
        for r in m["replicates"]:
            for method in ("poe", "erm"):
                encs = [e for e in m["encoders"] if method == "poe" or e not in m["erm_from_a5"]]
                out += [Job("fit", e, method, f, int(r), method == "poe" and int(r) == int(m["adapt_replicate"]))
                        for e in encs for f in a["folds"]]
    if tier in ("opcional", "tudo"):
        for e in m["optional_encoders"]:
            out += [Job("emb", e), *(Job("fit", e, "poe", f, int(m["adapt_replicate"])) for f in a["folds"])]
    if len({j.id for j in out}) != len(out):
        raise ValueError("tarefas repetidas na matriz do A8")
    return out


# ----------------------------------------------------------------------------------- caminhos
def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


def results_root(paths: Paths, part: str) -> Path:
    return paths.root / "results" / "a8" / part


def processed_root(paths: Paths) -> Path:
    return paths.root / "data" / "processed" / "a8"


def artifacts(paths: Paths, params: dict[str, Any]) -> dict[str, Path]:
    """Arquivos JÁ existentes lidos pelas duas partes de CPU (hashes congelados no preregistro_A8.yaml)."""
    a6, a8 = params["a6"], params["a8"]
    names = [a6["predictions"], a6["control"]["embeddings"], a6["control"]["embeddings_index"], a8["a7_draws"],
             *(d["erm"] for d in a8["linear"]["detectors"].values())]
    return {n: paths.root / n for n in names}


# ----------------------------------------------------------------------------------- portão
def _load(paths: Paths) -> dict[str, Any]:
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def require_frozen_a8(paths: Paths, params: dict[str, Any], study: str, allow_exploratory: bool = False) -> str:
    """Status congelado, estudo listado, corpus e splits iguais aos congelados (na GPU vale o hash do
    CONTEÚDO, como no A3/A5) e, na CPU, os artefatos locais."""
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    pr = _load(paths)
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo A8 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo A8: {pr.get('studies')}")
    checks = {"corpus.parquet": (pr.get("corpus_sha256"), paths.corpus), "splits.parquet": (pr.get("splits_sha256"), paths.splits)}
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


BUNDLE_PATHS = ("src", "params.yaml", "projeto/preregistro_A8.md")


def check_bundle(paths: Paths, src: Path) -> str:
    """O código que rodou na GPU (``bundle.json``) não difere do congelado (V1)."""
    commit = json.loads((src / "bundle.json").read_text(encoding="utf-8"))["commit"]
    frozen = _load(paths)["frozen_commit"]
    if subprocess.run(["git", "diff", "--quiet", frozen, commit, "--", *BUNDLE_PATHS], cwd=paths.root).returncode != 0:
        raise RuntimeError(f"o código da GPU ({commit[:12]}) difere do congelado ({frozen[:12]}) ou o commit não existe aqui")
    return commit
