"""Hashes SHA-256 para verificação de integridade e rastreabilidade."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_hash(members: Iterable[tuple[str, str]]) -> str:
    """Hash de conteúdo de um conjunto de arquivos: SHA-256 da lista ordenada ``caminho\\tsha256``.

    Independe da ordem de extração e de metadados do contêiner (zip), dependendo só do conteúdo.
    """
    lines = sorted(f"{p}\t{h}" for p, h in members)
    return sha256_text("\n".join(lines))


def sha256_dir(root: Path) -> str:
    """Hash de conteúdo de um diretório (todos os arquivos, caminhos relativos com '/')."""
    members = [
        (p.relative_to(root).as_posix(), sha256_file(p)) for p in sorted(root.rglob("*")) if p.is_file()
    ]
    return content_hash(members)
