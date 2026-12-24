"""Caminhos, lista de tarefas e portão do adendo A3 (ajuste fino).

Saídas:
    <out>/jobs/<job_id>/...                          (GPU; baixadas do Kaggle/Colab)
    data/processed/encoders/<rep_ft>/jobs/<job_id>/   (importadas e verificadas; fora do git, DVC)
    data/processed/encoders/<rep_ft>/predictions/e2.parquet   (mesmo formato do E2/A1)
    results/encoders/<rep_ft>/{finetune,e2/main,a2/probe,a2/erasure,compare,report}/
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)

ADDENDUM = "A3"
GPU_STUDIES = ("a3-finetune",)
CPU_STUDIES = ("a3-integrate", "a3-analysis")


@dataclass(frozen=True)
class Job:
    protocol: str
    fold: str
    model: str          # F1 (detector) | B4 (rótulos permutados dentro da fonte)
    replicate: int = 0  # 0 = principal; 1, 2 = réplicas de semente (só RG fold 0)
    store: str = "none"  # layers (13 camadas, f16, + última f32) | last (última f32) | none

    @property
    def id(self) -> str:
        return f"{self.protocol}_{self.fold}_{self.model}_r{self.replicate}"


def jobs(params: dict[str, Any], folds_by_protocol: dict[str, list[str]]) -> list[Job]:
    """Lista ordenada por prioridade (pré-registro A3 §2.4): primeiro o que decide H2, depois H3a."""
    cfg = params["a3"]["matrix"]
    out: list[Job] = []
    for item in cfg["jobs"]:
        for fold in folds_by_protocol[item["protocol"]]:
            out.append(Job(item["protocol"], fold, item["model"], 0, item.get("store", "none")))
    for r in range(1, int(cfg["seed_replicates"]["n"]) + 1):
        out.append(Job(cfg["seed_replicates"]["protocol"], str(cfg["seed_replicates"]["fold"]),
                       cfg["seed_replicates"]["model"], r, "none"))
    return out


def rep_ft(params: dict[str, Any]) -> str:
    return params["a3"]["representation"]


def processed_root(paths: Paths, params: dict[str, Any]) -> Path:
    return paths.root / "data" / "processed" / "encoders" / rep_ft(params)


def results_root(paths: Paths, params: dict[str, Any]) -> Path:
    return paths.root / "results" / "encoders" / rep_ft(params)


def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


def local_artifacts(paths: Paths) -> dict[str, Path]:
    """Artefatos JÁ existentes lidos pela parte de CPU (comparações e baselines). Hashes congelados."""
    rel = [
        Path("data/processed/predictions/e2.parquet"),                               # TF-IDF
        Path("data/processed/encoders/bertimbau_base/predictions/e2.parquet"),       # A1 (B0, B1; congelado)
        Path("data/processed/encoders/bertimbau_base/a2/probe/probe_predictions.parquet"),   # A2
        Path("data/processed/encoders/bertimbau_base/a2/erasure/erasure_predictions.parquet"),  # A2
    ]
    return {p.as_posix(): paths.root / p for p in rel}


def _canon(v) -> str:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return "\x00"
    if isinstance(v, bool | np.bool_):
        return str(bool(v))
    if isinstance(v, int | np.integer):
        return str(int(v))
    if isinstance(v, float | np.floating):
        return repr(float(v))
    return str(v)


def content_sha256(path: Path, sort_cols: list[str]) -> str:
    """SHA-256 do CONTEÚDO de uma tabela (linhas ordenadas por ``sort_cols``, colunas por nome, valores
    em forma canônica), insensível à versão do pyarrow/pandas que gravou o arquivo. Usado no Kaggle
    quando o hash do arquivo difere só por metadados de gravação (V1 do pré-registro A3)."""
    import hashlib

    df = pd.read_parquet(path)
    df = df[sorted(df.columns)].sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    h = hashlib.sha256("\x1e".join(df.columns).encode("utf-8"))
    for row in df.itertuples(index=False, name=None):
        h.update(("\x1e" + "\x1f".join(_canon(v) for v in row)).encode("utf-8"))
    return h.hexdigest()


CONTENT_KEYS = {"corpus.parquet": ["rid"], "splits.parquet": ["protocol", "fold", "part", "rid"]}


def _load(paths: Paths) -> dict[str, Any]:
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def require_frozen_a3(paths: Paths, study: str, allow_exploratory: bool = False) -> str:
    """Portão do A3. Em todos os estudos: status congelado, estudo listado, corpus e splits com os
    hashes congelados (no Kaggle, isso confere que a RECONSTRUÇÃO das fontes deu o mesmo corpus).
    Na parte de CPU, também os artefatos locais lidos (predições do E2/A1/A2)."""
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    pr = _load(paths)
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo A3 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo A3: {pr.get('studies')}")
    checks = {"corpus.parquet": (pr.get("corpus_sha256"), paths.root / "data" / "processed" / "corpus.parquet"),
              "splits.parquet": (pr.get("splits_sha256"), paths.root / "data" / "processed" / "splits.parquet")}
    if study in CPU_STUDIES:
        frozen = dict(pr.get("artifacts_sha256") or {})
        cur = local_artifacts(paths)
        if set(frozen) != set(cur):
            raise PreregistrationError(f"Artefatos diferem dos congelados: {sorted(set(frozen) ^ set(cur))}")
        checks.update({k: (frozen[k], v) for k, v in cur.items()})
    content = pr.get("content_sha256") or {}
    for name, (want, path) in checks.items():
        if not path.exists():
            raise PreregistrationError(f"{name}: arquivo ausente ({path})")
        got = sha256_file(path)
        if want == got:
            continue
        if study in GPU_STUDIES and name in CONTENT_KEYS and content.get(name):
            c = content_sha256(path, CONTENT_KEYS[name])
            if c == content[name]:
                log.warning("%s: bytes diferem (metadados de gravação), CONTEÚDO idêntico ao congelado", name)
                continue
            raise PreregistrationError(f"{name}: conteúdo reconstruído ({c[:12]}…) difere do congelado.")
        raise PreregistrationError(f"{name}: hash atual ({got[:12]}…) difere do congelado ({str(want)[:12]}…).")
    return "confirmatory"


def frozen_weights_sha256(paths: Paths) -> str | None:
    try:
        return _load(paths).get("weights_sha256")
    except PreregistrationError:
        return None
