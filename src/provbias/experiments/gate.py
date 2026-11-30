"""Portão do pré-registro.

Um estudo confirmatório só roda se ``projeto/preregistro.yaml`` estiver com ``status: frozen`` e os
hashes do corpus e dos splits atuais forem IGUAIS aos congelados. Isso impede (i) olhar resultados
antes de fixar hipóteses/limiares e (ii) rodar a análise confirmatória sobre dados que mudaram
depois do congelamento.

Modo exploratório (``--exploratory``): roda sem o portão, mas grava em ``results/<estudo>/exploratory``
e marca todos os artefatos como exploratórios — nunca usar como evidência confirmatória.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)


class PreregistrationError(RuntimeError):
    pass


def prereg_path(paths: Paths) -> Path:
    return paths.root / "projeto" / "preregistro.yaml"


def load_prereg(paths: Paths) -> dict:
    p = prereg_path(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def require_frozen_preregistration(paths: Paths, study: str, allow_exploratory: bool = False) -> str:
    """Devolve o modo efetivo: 'confirmatory' ou 'exploratory'."""
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    pr = load_prereg(paths)
    if pr.get("status") != "frozen":
        raise PreregistrationError(
            f"Pré-registro com status '{pr.get('status')}'. Congele projeto/preregistro.yaml antes de rodar "
            f"{study} em modo confirmatório (ou use --exploratory, sabendo que o resultado não é confirmatório)."
        )
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos pré-registrados: {pr.get('studies')}")
    for key, path in (("corpus_sha256", paths.corpus), ("splits_sha256", paths.splits)):
        frozen = pr.get(key)
        current = sha256_file(path)
        if frozen != current:
            raise PreregistrationError(
                f"{key} atual ({current[:12]}…) difere do congelado ({str(frozen)[:12]}…). Os dados mudaram "
                "após o congelamento: registre um desvio no pré-registro antes de prosseguir."
            )
    return "confirmatory"
