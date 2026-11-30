"""Sementes derivadas por nome.

Cada procedimento aleatório recebe uma semente própria derivada da semente-mestra e de um nome
estável (ex.: ``derive_seed(master, "splits", "RG")``). Assim, adicionar um novo procedimento não
altera a aleatoriedade dos existentes, e cada resultado é reprodutível isoladamente.
"""

from __future__ import annotations

import hashlib

import numpy as np


def derive_seed(master: int, *names: object) -> int:
    key = f"{int(master)}::" + "/".join(str(n) for n in names)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")  # [0, 2**32)


def rng(master: int, *names: object) -> np.random.Generator:
    return np.random.default_rng(derive_seed(master, *names))
