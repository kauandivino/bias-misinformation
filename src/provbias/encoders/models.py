"""Detector linear e baselines de proveniência sobre embeddings congelados (adendo A1).

Contrapartes, para a nova representação, de ``TfidfLogReg``, ``InferredSourcePrior`` (B2) e
``PermutedWithinSource`` (B4). Só a representação muda:
- mesmo estimador (``provbias.models.linear.make_estimator``/``fit_grid``: regressão logística com
  ``class_weight=balanced``, C escolhido por macro-F1 na validação);
- mesma lógica de prior por fonte (B2) e a MESMA sequência de permutação intrafonte (B4: mesma
  semente, mesma ordem de chamadas -> rótulos permutados idênticos aos do B4 com TF-IDF);
- padronização (média 0, variância 1) ajustada SÓ no treino, porque embeddings densos não são
  normalizados como o TF-IDF.
B0, B1 e B3 não dependem da representação e são reutilizados sem alteração.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from provbias.eval.permutation import permute_within
from provbias.models.linear import fit_grid


@dataclass
class EmbLinear:
    """Classificador linear sobre embeddings de ``store`` no nível ``level`` (linhas por ``rid``)."""

    store: object = None
    level: str = "L0"
    target: str = "label"
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0)
    seed: int = 0
    estimator: str = "logreg"
    max_iter: int = 2000
    selected_c: float | None = None
    val_scores: dict[float, float] = field(default_factory=dict)

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self.store.rows(self.level, df["rid"].to_numpy()))

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, y_train=None, y_val=None):
        y_tr = np.asarray(train[self.target] if y_train is None else y_train)
        y_va = np.asarray(val[self.target] if y_val is None else y_val)
        self.scaler_ = StandardScaler().fit(self.store.rows(self.level, train["rid"].to_numpy()))
        self.clf_, self.selected_c, self.val_scores = fit_grid(self._x(train), y_tr, self._x(val), y_va,
                                                               self.estimator, self.c_grid, self.seed,
                                                               self.max_iter)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba_all(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf_.predict_proba(self._x(df))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """P(fake) — alvo binário de veracidade."""
        return self.predict_proba_all(df)[:, list(self.classes_).index("fake")]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf_.predict(self._x(df))


@dataclass
class EmbInferredSourcePrior:
    """B2: sum_s P(s | x) P_treino(fake | s), com P(s | x) de um classificador de fonte nos embeddings."""

    store: object = None
    level: str = "L0"
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0)
    seed: int = 0
    name: str = "B2_inferred_source_prior"

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        self.prior_ = train.groupby("source")["label"].apply(lambda s: float((s == "fake").mean())).to_dict()
        self.single_source_ = len(self.prior_) < 2
        if not self.single_source_:
            v = val[val["source"].isin(self.prior_)]
            self.src_clf_ = EmbLinear(store=self.store, level=self.level, target="source",
                                      c_grid=self.c_grid, seed=self.seed).fit(train, v)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.single_source_:
            return np.full(len(df), next(iter(self.prior_.values())))
        p_src = self.src_clf_.predict_proba_all(df)
        priors = np.array([self.prior_[c] for c in self.src_clf_.classes_])
        return p_src @ priors


@dataclass
class EmbPermutedWithinSource:
    """B4: o detector da família treinado com rótulos permutados dentro de cada fonte (treino e validação)."""

    store: object = None
    level: str = "L0"
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0)
    seed: int = 0
    strata_cols: tuple[str, ...] = ("source",)
    name: str = "B4_permuted_within_source"

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        rng = np.random.default_rng(self.seed)
        st_tr = train[list(self.strata_cols)].astype(str).agg("|".join, axis=1).to_numpy()
        st_va = val[list(self.strata_cols)].astype(str).agg("|".join, axis=1).to_numpy()
        self.y_train_ = permute_within(train["label"].to_numpy(), st_tr, rng)
        self.y_val_ = permute_within(val["label"].to_numpy(), st_va, rng)
        self.model_ = EmbLinear(store=self.store, level=self.level, c_grid=self.c_grid,
                                seed=self.seed).fit(train, val, y_train=self.y_train_, y_val=self.y_val_)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(df)
