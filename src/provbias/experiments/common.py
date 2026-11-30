"""Utilidades comuns aos estudos: carregar corpus/splits e iterar folds."""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd

from provbias.paths import Paths


def load_inputs(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    corpus = pd.read_parquet(paths.corpus)
    corpus = corpus[corpus["keep"]].set_index("rid", drop=False)
    splits = pd.read_parquet(paths.splits)
    return corpus, splits


def iter_folds(corpus: pd.DataFrame, splits: pd.DataFrame, protocol: str
               ) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Itera (fold, train, val, test). Rids ausentes de ``corpus`` (ex.: itens curtos removidos por
    uma manipulação do E1) são ignorados — quem chama deve registrar a cobertura."""
    sp = splits[splits["protocol"] == protocol]
    for fold in sorted(sp["fold"].unique()):
        f = sp[sp["fold"] == fold]
        parts = {}
        for p in ("train", "val", "test"):
            rids = f.loc[f["part"] == p, "rid"]
            parts[p] = corpus.loc[rids[rids.isin(corpus.index)]]
        yield fold, parts["train"], parts["val"], parts["test"]


def results_dir(paths: Paths, study: str, exploratory: bool):
    base = paths.results_for(study)
    return base / "exploratory" if exploratory else base


def e2_out_dir(paths: Paths, exploratory: bool, scenario: str):
    """results/e2/[exploratory/]main  |  results/e2/[exploratory/]sensitivity/<S>  (sem sobreposição p/ o DVC)."""
    base = results_dir(paths, "e2", exploratory)
    return base / "main" if scenario == "main" else base / "sensitivity" / scenario
