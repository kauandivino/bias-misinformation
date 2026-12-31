"""Caminhos, condições, artefatos congelados e portão do adendo A10 (Estudo 3).

Saídas:
    data/processed/e3/{texts,coverage}.parquet    (textos por condição; nunca versionados)
    data/processed/e3/{tfidf,bert}/               (predições; embeddings do BERTimbau por condição)
    results/e3/{texts,l}/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from provbias.e3.texts import ALL, ARTIFACTS, DELETE, subsets
from provbias.experiments.gate import PreregistrationError
from provbias.paths import Paths
from provbias.utils.hashing import sha256_file
from provbias.utils.logging import get_logger

log = get_logger(__name__)

ADDENDUM = "A10"
SINGLES = [*ARTIFACTS, ALL]


def placebos(art: str, draws: int) -> list[str]:
    """Placebos de um artefato. O corte (``comp*``) é determinístico: um só."""
    return [f"p_{art}_{d}" for d in range(draws if art in DELETE else 1)]


def train_conditions(e: dict[str, Any]) -> list[str]:
    """Condições de treino do TF-IDF: original, 15 combinações, placebos, doses do corte e controle positivo."""
    t = e["texts"]
    doses = [f"comp{w}" for w in t["window_doses"]]
    return ["orig", *subsets(), *[p for a in ARTIFACTS for p in placebos(a, int(t["placebo_draws"]))], *doses, *[f"p_{d}_0" for d in doses], "plant"]


def test_conditions(train: str, e: dict[str, Any], protocol: str, draws: int | None = None) -> list[str]:
    """Condições de teste de cada treino. O atalho artificial nunca aparece na fonte deixada de fora."""
    if train == "orig":
        n = int(e["texts"]["placebo_draws"]) if draws is None else draws
        return ["orig", *SINGLES, *[p for a in ARTIFACTS for p in placebos(a, n)]]
    if train == "plant":
        return ["orig"] if protocol != "RG" else ["plant", "orig"]
    return [train, "orig"]


def col(train: str, test: str) -> str:
    return f"{train}>{test}"


# ------------------------------------------------------------------------------------ caminhos
def processed_root(paths: Paths) -> Path:
    return paths.processed / "e3"


def results_root(paths: Paths, part: str) -> Path:
    return paths.results / "e3" / part


def texts_path(paths: Paths) -> Path:
    return processed_root(paths) / "texts.parquet"


def coverage_path(paths: Paths) -> Path:
    return processed_root(paths) / "coverage.parquet"


def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


# ------------------------------------------------------------------------------------ portão
def artifacts(paths: Paths, params: dict[str, Any]) -> dict[str, Path]:
    """Arquivos lidos pela parte L (hashes congelados em preregistro_A10.yaml)."""
    c = params["a6"]["control"]
    names = ["data/processed/corpus.parquet", "data/processed/splits.parquet", "data/processed/a9/corpus.parquet",
             "data/processed/a9/splits.parquet", "data/processed/e3/texts.parquet", "data/processed/e3/coverage.parquet",
             c["embeddings"], c["embeddings_index"], *[d["reference"] for d in params["e3"]["detectors"].values()]]
    return {n: paths.root / n for n in names}


def require_frozen_e3(paths: Paths, params: dict[str, Any], study: str, allow_exploratory: bool = False) -> str:
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    pr = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo A10 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo A10: {pr.get('studies')}")
    frozen, cur = dict(pr.get("artifacts_sha256") or {}), artifacts(paths, params)
    if set(frozen) != set(cur):
        raise PreregistrationError(f"Artefatos diferem dos congelados: {sorted(set(frozen) ^ set(cur))}")
    for name, path in cur.items():
        if not path.exists():
            raise PreregistrationError(f"{name}: arquivo ausente")
        got = sha256_file(path)
        if got != frozen[name]:
            raise PreregistrationError(f"{name}: hash atual ({got[:12]}…) difere do congelado ({frozen[name][:12]}…).")
    return "confirmatory"
