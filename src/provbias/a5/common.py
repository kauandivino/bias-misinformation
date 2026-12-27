"""Caminhos, lista de tarefas, reservas entre GPUs e portão do adendo A5.

Saídas:
    <out>/jobs/<job_id>/...                    (GPU; baixadas do Kaggle para data/external/a5_kaggle)
    data/processed/a5/{predictions,probe}.parquet
    results/a5/...
"""

from __future__ import annotations

import json
import os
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

ADDENDUM = "A5"
GPU_STUDIES = ("a5-finetune",)
CPU_STUDIES = ("a5-analysis",)
METHODS = ("rw", "poe", "adv", "dro")


@dataclass(frozen=True)
class Job:
    method: str          # erm | rw | poe | adv | dro
    protocol: str
    fold: str
    replicate: int = 0   # 0 = semente do A3 (números aleatórios comuns); 1, 2 = réplicas do ERM
    store: str = "none"  # last (última camada, f32, todos os itens) | none

    @property
    def id(self) -> str:
        return f"{self.method}_{self.protocol}_{self.fold}_r{self.replicate}"


def folds_for(params: dict[str, Any], splits) -> dict[str, list[str]]:
    out = {}
    for proto, c in params["a5"]["matrix"]["protocols"].items():
        avail = sorted(splits.loc[splits["protocol"] == proto, "fold"].astype(str).unique())
        f = c["folds"]
        if f == "all":
            out[proto] = avail
        else:
            missing = sorted(set(map(str, f)) - set(avail))
            if missing:
                raise ValueError(f"{proto}: folds inexistentes {missing}")
            out[proto] = [str(x) for x in f]
    return out


def jobs(params: dict[str, Any], folds: dict[str, list[str]]) -> list[Job]:
    """Ordem = prioridade (pré-registro A5 §2.5): sanidade do ERM, métodos, réplicas do ERM."""
    m = params["a5"]["matrix"]
    out = [Job("erm", s["protocol"], str(s["fold"]), 0, "none") for s in m["erm_sanity"]]
    for method in m["methods"]:
        for proto, c in m["protocols"].items():
            out += [Job(method, proto, f, 0, c.get("store", "none")) for f in folds[proto]]
    rep = m["erm_replicates"]
    for r in range(1, int(rep["n"]) + 1):
        out += [Job("erm", rep["protocol"], f, r, "none") for f in folds[rep["protocol"]]]
    ids = [j.id for j in out]
    if len(set(ids)) != len(ids):
        raise ValueError("tarefas repetidas na matriz do A5")
    return out


def a3_reference_ids(params: dict[str, Any], folds: dict[str, list[str]]) -> list[str]:
    """Tarefas do A3 usadas como ERM: semente r0 em todos os folds da matriz e as réplicas do RG fold 0."""
    ids = [f"{p}_{f}_F1_r0" for p, fs in folds.items() for f in fs]
    sr = params["a3"]["matrix"]["seed_replicates"]
    ids += [f"{sr['protocol']}_{sr['fold']}_F1_r{r}" for r in range(1, int(sr["n"]) + 1)]
    return ids


def a3_src(paths: Paths, params: dict[str, Any]) -> Path:
    return paths.root / params["a5"]["a3_src"]


def results_root(paths: Paths) -> Path:
    return paths.root / "results" / "a5"


def processed_root(paths: Paths) -> Path:
    return paths.root / "data" / "processed" / "a5"


def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


def artifacts(paths: Paths, params: dict[str, Any], folds: dict[str, list[str]]) -> dict[str, Path]:
    """``job.json`` das tarefas do A3 lidas como referência (cada um registra o SHA-256 dos seus
    arquivos; congelar o ``job.json`` congela, por transitividade, as predições e a última camada)."""
    src = a3_src(paths, params)
    out = {}
    for jid in a3_reference_ids(params, folds):
        p = src / "jobs" / jid / "job.json"
        out[p.relative_to(paths.root).as_posix()] = p
    return out


# ----------------------------------------------------------------------------------- reservas
def claim(out_dir: Path, job_id: str, worker: str) -> bool:
    """Reserva atômica de uma tarefa entre processos (uma GPU por processo): ``mkdir`` falha se outro
    processo já reservou. A reserva fica depois de concluída (inofensiva: ``job.json`` já existe)."""
    d = out_dir / "claims" / job_id
    d.parent.mkdir(parents=True, exist_ok=True)
    try:
        d.mkdir()
    except FileExistsError:
        return False
    (d / "worker.json").write_text(json.dumps({"worker": worker, "pid": os.getpid()}), encoding="utf-8")
    return True


# ----------------------------------------------------------------------------------- portão
def _load(paths: Paths) -> dict[str, Any]:
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def require_frozen_a5(paths: Paths, params: dict[str, Any], study: str, allow_exploratory: bool = False) -> str:
    """Portão do A5. Sempre: status congelado, estudo listado, corpus e splits com os hashes congelados
    (na GPU, aceita o hash do CONTEÚDO, como no A3). Na CPU, também os ``job.json`` do A3 usados como
    referência."""
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    pr = _load(paths)
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo A5 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo A5: {pr.get('studies')}")
    checks = {"corpus.parquet": (pr.get("corpus_sha256"), paths.corpus),
              "splits.parquet": (pr.get("splits_sha256"), paths.splits)}
    if study in CPU_STUDIES:
        import pandas as pd

        frozen = dict(pr.get("artifacts_sha256") or {})
        cur = artifacts(paths, params, folds_for(params, pd.read_parquet(paths.splits)))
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


BUNDLE_PATHS = ("src", "params.yaml", "projeto/preregistro_A5.md", "kaggle/a5_kaggle.py")


def check_bundle(paths: Paths, src: Path) -> str:
    """O código que rodou na GPU (commit em ``bundle.json``) não pode diferir do congelado em código,
    parâmetros, texto do adendo ou notebook (V1 do pré-registro A5)."""
    b = src / "bundle.json"
    if not b.exists():
        raise RuntimeError(f"{b} ausente: não há como conferir o código que rodou na GPU")
    commit = json.loads(b.read_text(encoding="utf-8"))["commit"]
    frozen = _load(paths)["frozen_commit"]
    r = subprocess.run(["git", "diff", "--quiet", frozen, commit, "--", *BUNDLE_PATHS], cwd=paths.root)
    if r.returncode != 0:
        raise RuntimeError(f"o código da GPU ({commit[:12]}) difere do congelado ({frozen[:12]}) ou o commit não existe aqui")
    log.info("A5: código da GPU (%s) equivalente ao congelado (%s)", commit[:12], frozen[:12])
    return commit
