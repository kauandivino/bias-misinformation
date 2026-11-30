"""TF-IDF + classificador linear, com seleção de C na validação ID (macro-F1).

- ``estimator="logreg"``: regressão logística (probabilidades; usada no E2: detector F1, B2, B4).
  Binário -> solver liblinear; multiclasse -> lbfgs multinomial.
- ``estimator="svm"``: LinearSVC (só predições; usado no E1, identificação de fonte).
É o mesmo "motor" para o detector e para os baselines de proveniência, para que as comparações
usem a mesma capacidade de modelo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

FEATURE_SETS = {
    "word12": dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True,
                   lowercase=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b", dtype=np.float32),
    "char25": dict(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000, sublinear_tf=True,
                   lowercase=True, dtype=np.float32),
}


def make_estimator(estimator: str, c: float, n_classes: int, seed: int, max_iter: int = 2000):
    if estimator == "svm":
        return LinearSVC(C=c, class_weight="balanced", random_state=seed, max_iter=max_iter)
    solver = "liblinear" if n_classes == 2 else "lbfgs"
    return LogisticRegression(C=c, class_weight="balanced", solver=solver, max_iter=max_iter, random_state=seed)


def fit_grid(x_tr, y_tr, x_va, y_va, estimator: str, c_grid, seed: int, max_iter: int = 2000):
    """Ajusta um classificador por valor de C e escolhe o de maior macro-F1 na validação."""
    n_classes = len(np.unique(y_tr))
    best = (-np.inf, None, None)
    scores = {}
    for c in c_grid:
        clf = make_estimator(estimator, c, n_classes, seed, max_iter).fit(x_tr, y_tr)
        s = f1_score(y_va, clf.predict(x_va), average="macro")
        scores[float(c)] = float(s)
        if s > best[0]:
            best = (s, c, clf)
    return best[2], best[1], scores


def vectorize(features: str, train_texts: pd.Series, *others: pd.Series):
    """Ajusta TF-IDF no treino (apenas) e transforma os demais conjuntos."""
    vecs = [TfidfVectorizer(**FEATURE_SETS[n]) for n in features.split("+")]
    fitted = [v.fit_transform(train_texts.fillna("")) for v in vecs]
    out = [fitted[0] if len(fitted) == 1 else sparse.hstack(fitted).tocsr()]
    for texts in others:
        mats = [v.transform(texts.fillna("")) for v in vecs]
        out.append(mats[0] if len(mats) == 1 else sparse.hstack(mats).tocsr())
    return out


@dataclass
class TfidfLogReg:
    """Classificador linear sobre TF-IDF. ``target`` é a coluna a prever (``label`` ou ``source``)."""

    features: str = "word12"
    target: str = "label"
    c_grid: tuple[float, ...] = (0.25, 1.0, 4.0)
    seed: int = 0
    max_iter: int = 2000
    text_col: str = "text"
    estimator: str = "logreg"
    selected_c: float | None = None
    val_scores: dict[float, float] = field(default_factory=dict)

    def _vectorizers(self):
        return [TfidfVectorizer(**FEATURE_SETS[n]) for n in self.features.split("+")]

    def _transform(self, texts: pd.Series, fit: bool = False):
        mats = [v.fit_transform(texts) if fit else v.transform(texts) for v in self.vecs_]
        return mats[0] if len(mats) == 1 else sparse.hstack(mats).tocsr()

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, y_train=None, y_val=None):
        y_tr = np.asarray(train[self.target] if y_train is None else y_train)
        y_va = np.asarray(val[self.target] if y_val is None else y_val)
        self.vecs_ = self._vectorizers()
        x_tr = self._transform(train[self.text_col].fillna(""), fit=True)
        x_va = self._transform(val[self.text_col].fillna(""))
        self.clf_, self.selected_c, self.val_scores = fit_grid(x_tr, y_tr, x_va, y_va, self.estimator,
                                                               self.c_grid, self.seed, self.max_iter)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba_all(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf_.predict_proba(self._transform(df[self.text_col].fillna("")))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """P(fake) — só para alvo binário de veracidade com ``estimator='logreg'``."""
        proba = self.predict_proba_all(df)
        return proba[:, list(self.classes_).index("fake")]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf_.predict(self._transform(df[self.text_col].fillna("")))
