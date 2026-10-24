"""AODE: Averaged One-Dependence Estimators (Webb, Boughton e Wang, 2005).

O naive Bayes supõe atributos independentes dada a classe. O AODE relaxa isso: para
cada atributo ``i`` (o "pai"), monta um modelo em que todos os outros dependem da
classe *e* de ``i``, e faz a média desses modelos. Captura todas as interações de
pares sem busca de estrutura e sem otimização, só com contagens. Só usa pais com
pelo menos ``min_parent_count`` ocorrências do valor observado; se nenhum servir,
cai no naive Bayes.

Todos os atributos são tratados como categóricos; a idade entra pelas 12 faixas
etárias de ``src/age_features.py``. Valores ausentes ou inéditos viram uma categoria
própria.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from src.age_features import AGE_BAND_COLUMN, AGE_COLUMN, AgeFeatureAdder
from src.config import RANDOM_STATE
from src.data import FeatureSpec

if TYPE_CHECKING:
    import optuna


class AODEClassifier(BaseEstimator, ClassifierMixin):
    """AODE para atributos categóricos, com suavização de Laplace ``alpha``."""

    def __init__(self, columns: list[str] | None = None, alpha: float = 1.0, min_parent_count: int = 30):
        self.columns = columns
        self.alpha = alpha
        self.min_parent_count = min_parent_count

    def _codes(self, features: pd.DataFrame) -> np.ndarray:
        """Índice global (coluna one-hot) do valor de cada atributo; inédito/ausente = último."""
        frame = pd.DataFrame(features)
        columns = self.columns if self.columns is not None else list(frame.columns)
        out = np.empty((len(frame), len(columns)), dtype=np.int64)
        for j, column in enumerate(columns):
            values = frame[column].to_numpy()
            lookup = self.categories_[j]
            local = np.array([lookup.get(v, len(lookup)) if v == v else len(lookup) for v in values])
            out[:, j] = self.offsets_[j] + local
        return out

    def fit(self, features: pd.DataFrame, y: Any) -> "AODEClassifier":
        frame = pd.DataFrame(features)
        columns = self.columns if self.columns is not None else list(frame.columns)
        target = np.asarray(y)
        self.classes_ = np.unique(target)
        self.categories_ = []
        sizes = []
        for column in columns:
            values = pd.unique(frame[column].dropna())
            self.categories_.append({value: k for k, value in enumerate(sorted(values))})
            sizes.append(len(values) + 1)  # +1: inédito/ausente
        self.sizes_ = np.array(sizes)
        self.offsets_ = np.r_[0, np.cumsum(self.sizes_)[:-1]]
        codes = self._codes(frame)
        total = int(self.sizes_.sum())
        onehot = np.zeros((len(frame), total))
        onehot[np.arange(len(frame))[:, None], codes] = 1.0
        self.pair_counts_ = np.stack([onehot[target == c].T @ onehot[target == c] for c in self.classes_])
        self.value_counts_ = onehot.sum(axis=0)
        self.class_counts_ = np.array([(target == c).sum() for c in self.classes_], dtype=float)
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        codes = self._codes(features)
        n, m = codes.shape
        n_classes = len(self.classes_)
        a = self.alpha
        sizes = self.sizes_[None, :]
        single = np.stack([np.diagonal(self.pair_counts_[c]) for c in range(n_classes)])  # (K, T)
        log_joint = np.full((n_classes, n, m), -np.inf)
        valid = self.value_counts_[codes] >= self.min_parent_count  # (n, m)
        for c in range(n_classes):
            for i in range(m):
                parent = codes[:, i]
                total = self.class_counts_.sum() + a * n_classes * self.sizes_[i]
                prior = np.log((single[c, parent] + a) / total)
                cond = np.log(
                    (self.pair_counts_[c][parent[:, None], codes] + a) / (single[c, parent][:, None] + a * sizes)
                )
                cond[:, i] = 0.0
                log_joint[c, :, i] = prior + cond.sum(axis=1)
        any_valid = valid.any(axis=1)
        masked = np.where(valid[None, :, :], log_joint, -np.inf)
        scores = logsumexp(masked, axis=2)  # (K, n)
        if not any_valid.all():
            # Naive Bayes para linhas sem pai elegível.
            nb = np.stack([
                np.log((self.class_counts_[c] + a) / (self.class_counts_.sum() + a * n_classes))
                + np.log((single[c, codes] + a) / (self.class_counts_[c] + a * sizes)).sum(axis=1)
                for c in range(n_classes)
            ])
            scores[:, ~any_valid] = nb[:, ~any_valid]
        scores -= logsumexp(scores, axis=0, keepdims=True)
        return np.exp(scores).T

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(features).argmax(axis=1)]


def build_aode(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    alpha: float = 1.0,
    min_parent_count: int = 30,
) -> Pipeline:
    """``random_state`` é aceito por compatibilidade; o AODE é determinístico."""
    columns = [column for column in spec.feature_columns if column != AGE_COLUMN] + [AGE_BAND_COLUMN]
    estimator = AODEClassifier(columns=columns, alpha=alpha, min_parent_count=min_parent_count)
    return Pipeline([("age_features", AgeFeatureAdder("faixas")), ("model", estimator)])


def suggest_aode_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "alpha": trial.suggest_float("alpha", 0.05, 20.0, log=True),
        "min_parent_count": trial.suggest_int("min_parent_count", 1, 200, log=True),
    }
