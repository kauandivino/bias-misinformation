"""Leitura de params.yaml e configs/sources.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from provbias.paths import Paths


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} deveria conter um mapeamento YAML no nível superior.")
    return data


def load_params(paths: Paths | None = None) -> dict[str, Any]:
    paths = paths or Paths.discover()
    return load_yaml(paths.params)


def load_sources(paths: Paths | None = None) -> dict[str, Any]:
    paths = paths or Paths.discover()
    return load_yaml(paths.sources_yaml)["sources"]


def get(params: dict[str, Any], dotted: str, default: Any = ...) -> Any:
    """Acesso por caminho pontuado: ``get(p, "audit.near_dup.num_perm")``.

    Sem ``default``, uma chave ausente levanta KeyError (falhar cedo é preferível a usar um
    valor implícito em um experimento).
    """
    node: Any = params
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif default is not ...:
            return default
        else:
            raise KeyError(f"Parâmetro ausente: {dotted!r}")
    return node


def subset(params: dict[str, Any], *keys: str) -> dict[str, Any]:
    """Recorte dos parâmetros usados por um estágio (registrado no manifesto de execução)."""
    return {k: get(params, k) for k in keys}
