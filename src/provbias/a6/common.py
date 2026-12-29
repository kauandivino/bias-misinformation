"""Caminhos, artefatos congelados, portão e carga de dados do adendo A6.

Saídas:
    data/processed/a6/{draws,base}.parquet   (por sorteio/réplica; fora do git, DVC)
    results/a6/                               (tabelas, decisões, figuras, relatório; no git)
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

ADDENDUM = "A6"
STUDIES = ("a6-combine",)


def addendum_file(paths: Paths) -> Path:
    return paths.root / "projeto" / f"preregistro_{ADDENDUM}.yaml"


def results_root(paths: Paths) -> Path:
    return paths.root / "results" / "a6"


def processed_root(paths: Paths) -> Path:
    return paths.root / "data" / "processed" / "a6"


def artifacts(paths: Paths, params: dict[str, Any]) -> dict[str, Path]:
    """Arquivos lidos pelo A6 (hashes congelados no preregistro_A6.yaml)."""
    a = params["a6"]
    names = [a["predictions"], a["a5_replicates"], a["a5_seed_table"], a["control"]["embeddings"],
             a["control"]["embeddings_index"]]
    return {n: paths.root / n for n in names}


def require_frozen_a6(paths: Paths, params: dict[str, Any], study: str, allow_exploratory: bool = False) -> str:
    if allow_exploratory:
        log.warning("MODO EXPLORATÓRIO: resultados de %s NÃO são confirmatórios.", study)
        return "exploratory"
    p = addendum_file(paths)
    if not p.exists():
        raise PreregistrationError(f"{p} não existe")
    pr = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if pr.get("status") != "frozen":
        raise PreregistrationError(f"Adendo A6 com status '{pr.get('status')}': congele antes de rodar {study}.")
    if study not in (pr.get("studies") or []):
        raise PreregistrationError(f"{study} não está entre os estudos do adendo A6: {pr.get('studies')}")
    frozen = dict(pr.get("artifacts_sha256") or {})
    cur = artifacts(paths, params)
    if set(frozen) != set(cur):
        raise PreregistrationError(f"Artefatos diferem dos congelados: {sorted(set(frozen) ^ set(cur))}")
    checks = {"corpus.parquet": (pr.get("corpus_sha256"), paths.corpus), **{k: (frozen[k], v) for k, v in cur.items()}}
    for name, (want, path) in checks.items():
        if not path.exists():
            raise PreregistrationError(f"{name}: arquivo ausente ({path})")
        got = sha256_file(path)
        if got != want:
            raise PreregistrationError(f"{name}: hash atual ({got[:12]}…) difere do congelado ({str(want)[:12]}…).")
    return "confirmatory"


@dataclass
class Source:
    name: str
    rids: np.ndarray
    y: np.ndarray                     # 1 = fake
    clusters: np.ndarray              # componente de quase-duplicatas (inteiros)
    ood: dict[str, np.ndarray]        # P(fake) no LODO, por modelo (inclui as sementes do ERM)
    id_erm: np.ndarray                # P(fake) no RG (modelo treinado COM a fonte), ERM r0
    texts: pd.Series
    emb: np.ndarray                   # embedding congelado (média da última camada), float32


def load_sources(paths: Paths, params: dict[str, Any]) -> dict[str, Source]:
    """Fontes elegíveis (≥ min_per_class por classe), itens em ordem de ``rid`` (a mesma do A4/A5, para
    que as sementes produzam as MESMAS reamostras e os mesmos sorteios)."""
    a = params["a6"]
    models = [*a["erm_seeds"], *a["methods"], *a["descriptive_methods"]]
    P = pd.read_parquet(paths.root / a["predictions"])
    lodo, rg = P[P["protocol"] == "LODO"], P[P["protocol"] == "RG"].set_index("rid")
    if not rg.index.is_unique or not lodo["rid"].is_unique:
        raise RuntimeError("predições do A5: item repetido no mesmo protocolo")
    corpus = pd.read_parquet(paths.corpus, columns=["rid", "source", "label", "text", "cluster_id", "keep"])
    corpus = corpus[corpus["keep"]].set_index("rid")
    index = pd.read_parquet(paths.root / a["control"]["embeddings_index"], columns=["rid"])["rid"]
    if not index.is_unique:
        raise RuntimeError("índice dos embeddings com rid repetido")
    pos = pd.Series(np.arange(len(index)), index=index.to_numpy())
    E = np.load(paths.root / a["control"]["embeddings"], mmap_mode="r")
    if E.shape[0] != len(index):
        raise RuntimeError("embeddings e índice com tamanhos diferentes")
    out = {}
    for s, d in lodo.groupby("source", sort=True):
        d = d.sort_values("rid", kind="mergesort")
        rids = d["rid"].to_numpy()
        c = corpus.loc[rids]
        y = d["y"].to_numpy().astype(int)
        if set(rids) != set(corpus.index[corpus["source"] == s]):
            raise RuntimeError(f"{s}: itens das predições diferem do corpus")
        if not np.array_equal(y, (c["label"] == "fake").to_numpy().astype(int)):
            raise RuntimeError(f"{s}: rótulos das predições diferem do corpus")
        if min(y.sum(), (1 - y).sum()) < int(a["min_per_class"]):
            log.info("A6: %s inelegível (< %d por classe)", s, int(a["min_per_class"]))
            continue
        ood = {m: d[f"score_{m}"].to_numpy(float) for m in models}
        if not all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in ood.values()):
            raise RuntimeError(f"{s}: probabilidades inválidas")
        emb = np.asarray(E[pos.loc[rids].to_numpy()], dtype=np.float32)
        if not np.isfinite(emb).all():
            raise RuntimeError(f"{s}: embeddings não finitos")
        out[s] = Source(s, rids, y, pd.factorize(c["cluster_id"])[0], ood,
                        rg.loc[rids, f"score_{a['erm_seeds'][0]}"].to_numpy(float), c["text"].fillna(""), emb)
    return out
