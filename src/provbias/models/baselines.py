"""Baselines de proveniência (pré-projeto §9.5.1).

B0  trivial: P(fake) do treino, constante.
B1  prior por fonte (ORÁCULO de fonte declarada): P_treino(fake | fonte); fonte nova -> prior global.
B2  prior por fonte INFERIDA do texto: sum_s P(s | x) P_treino(fake | s), com P(s|x) de um
    classificador de fonte (mesmo motor TF-IDF+LR) — proveniência inferida, sem metadado.
B3  superficial: LR sobre atributos não semânticos (comprimento, pontuação, emojis, léxicos...).
B4  permutação intrafonte: o detector principal treinado com rótulos permutados dentro de cada
    fonte (treino E validação), avaliado com os rótulos verdadeiros.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from provbias.eval.permutation import permute_within
from provbias.models.linear import TfidfLogReg
from provbias.text.features import surface_frame


@dataclass
class Majority:
    name: str = "B0_trivial"

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        self.p_ = float((train["label"] == "fake").mean())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.p_)


@dataclass
class SourcePrior:
    name: str = "B1_source_prior_oracle"

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        self.global_ = float((train["label"] == "fake").mean())
        self.prior_ = train.groupby("source")["label"].apply(lambda s: float((s == "fake").mean())).to_dict()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return df["source"].map(self.prior_).fillna(self.global_).to_numpy(dtype=float)


@dataclass
class InferredSourcePrior:
    features: str = "word12"
    seed: int = 0
    name: str = "B2_inferred_source_prior"

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        self.prior_ = train.groupby("source")["label"].apply(lambda s: float((s == "fake").mean())).to_dict()
        # Uma só fonte no treino (WP, IF, T): a "fonte inferida" é necessariamente ela -> prior constante.
        self.single_source_ = len(self.prior_) < 2
        if not self.single_source_:
            v = val[val["source"].isin(self.prior_)]
            self.src_clf_ = TfidfLogReg(features=self.features, target="source", seed=self.seed).fit(train, v)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.single_source_:
            return np.full(len(df), next(iter(self.prior_.values())))
        p_src = self.src_clf_.predict_proba_all(df)
        priors = np.array([self.prior_[c] for c in self.src_clf_.classes_])
        return p_src @ priors


@dataclass
class SurfaceOnly:
    seed: int = 0
    c_grid: tuple[float, ...] = (0.1, 1.0, 10.0)
    name: str = "B3_surface"
    cache: pd.DataFrame | None = None  # atributos pré-calculados, indexados por rid (opcional)

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        f = self.cache.loc[df["rid"]] if self.cache is not None else surface_frame(df["text"])
        return np.log1p(f.clip(lower=0).to_numpy(dtype=float))

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        x_tr, x_va = self._x(train), self._x(val)
        y_tr, y_va = train["label"].to_numpy(), val["label"].to_numpy()
        best = (-np.inf, None)
        for c in self.c_grid:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000,
                                                                   random_state=self.seed))
            m.fit(x_tr, y_tr)
            s = f1_score(y_va, m.predict(x_va), average="macro")
            if s > best[0]:
                best = (s, m)
        self.model_ = best[1]
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.model_.predict_proba(self._x(df))
        return proba[:, list(self.model_.classes_).index("fake")]


@dataclass
class PermutedWithinSource:
    """B4: mesmo detector, rótulos permutados dentro de cada estrato (fonte por padrão)."""

    features: str = "word12"
    seed: int = 0
    strata_cols: tuple[str, ...] = ("source",)
    name: str = "B4_permuted_within_source"

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        rng = np.random.default_rng(self.seed)
        st_tr = train[list(self.strata_cols)].astype(str).agg("|".join, axis=1).to_numpy()
        st_va = val[list(self.strata_cols)].astype(str).agg("|".join, axis=1).to_numpy()
        y_tr = permute_within(train["label"].to_numpy(), st_tr, rng)
        y_va = permute_within(val["label"].to_numpy(), st_va, rng)  # seleção também sem sinal intrafonte
        self.model_ = TfidfLogReg(features=self.features, seed=self.seed).fit(train, val, y_train=y_tr, y_val=y_va)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(df)
