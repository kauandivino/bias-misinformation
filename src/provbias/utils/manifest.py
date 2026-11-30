"""Manifestos de execução: a proveniência dos NOSSOS resultados.

Cada estágio grava ``_run.json`` no seu diretório de resultados com: versão do código (commit +
indicador de árvore suja), ambiente (Python, plataforma, versões de pacotes), parâmetros usados,
hashes das entradas e das saídas, e duração. Um resultado sem manifesto não deve ir para artigo.
"""

from __future__ import annotations

import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from provbias.utils.hashing import sha256_file
from provbias.utils.io import write_json

_PACKAGES = ("provbias", "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "pyyaml", "matplotlib")


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=20, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_state(root: Path) -> dict[str, Any]:
    """Commit atual e se há arquivos VERSIONADOS modificados (arquivos novos não contam: as próprias
    saídas de uma execução são arquivos novos e não alteram o código que a produziu)."""
    commit = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "dirty": None if status is None else bool(status),
        "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
    }


def environment() -> dict[str, Any]:
    versions = {}
    for pkg in _PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": versions,
    }


def _hash_paths(root: Path, paths: list[Path]) -> dict[str, str]:
    out = {}
    for p in paths:
        p = Path(p)
        if p.is_file():
            try:
                key = p.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                key = p.as_posix()
            out[key] = sha256_file(p)
    return dict(sorted(out.items()))


class RunManifest:
    """Uso::

        with RunManifest(root, "audit", params=..., inputs=[...]) as run:
            ... trabalho ...
            run.add_outputs([...]); run.note("chave", valor)
        # grava results/<...>/_run.json ao sair
    """

    def __init__(self, root: Path, stage: str, out_path: Path, params: dict | None = None,
                 inputs: list[Path] | None = None) -> None:
        self.root = root
        self.stage = stage
        self.out_path = out_path
        self.params = params or {}
        self.inputs = list(inputs or [])
        self.outputs: list[Path] = []
        self.notes: dict[str, Any] = {}
        self._t0 = 0.0
        self._started = ""

    def __enter__(self) -> RunManifest:
        self._t0 = time.perf_counter()
        self._started = datetime.now(UTC).isoformat(timespec="seconds")
        self._git_start = git_state(self.root)  # estado do código NO INÍCIO da execução
        return self

    def add_outputs(self, paths: list[Path]) -> None:
        self.outputs.extend(Path(p) for p in paths)

    def note(self, key: str, value: Any) -> None:
        self.notes[key] = value

    def __exit__(self, exc_type, exc, tb) -> None:
        record = {
            "stage": self.stage,
            "status": "ok" if exc_type is None else f"error: {exc_type.__name__}: {exc}",
            "started_utc": self._started,
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "duration_s": round(time.perf_counter() - self._t0, 2),
            "git": self._git_start,
            "git_dirty_at_end": git_state(self.root)["dirty"],
            "environment": environment(),
            "params": self.params,
            "inputs": _hash_paths(self.root, self.inputs),
            "outputs": _hash_paths(self.root, [p for p in self.outputs if p != self.out_path]),
            "notes": self.notes,
        }
        write_json(record, self.out_path)
