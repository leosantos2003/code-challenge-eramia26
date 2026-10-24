"""Pesos de atributos aprendidos no treino, para modelos baseados em distância.

KNN, KDE e mistura gaussiana tratam todas as colunas padronizadas como igualmente
importantes: um sinal clínico fraco pesa tanto quanto a idade. Com
``feature_weighting="coef"``, uma regressão logística regularizada é ajustada nos
dados de treino (já pré-processados) e cada coluna é multiplicada pelo valor
absoluto do seu coeficiente, normalizado para média 1. Colunas que a logística
ignora quase não contam na distância.

Em validação cruzada repetida (5 × 2), a KDE passou de 0,630 para 0,725 de AUC e o
KNN ganhou cerca de 0,02; no SVM RBF, que já ajusta a largura do kernel, não houve
ganho, e por isso ele não recebe a opção. NCA (``NeighborhoodComponentsAnalysis``)
foi testado e ficou abaixo, com custo cem vezes maior.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression

if TYPE_CHECKING:
    import optuna

FEATURE_WEIGHTINGS = ("none", "coef")


class CoefficientWeighter(BaseEstimator, TransformerMixin):
    """Multiplica cada coluna por |coeficiente| de uma logística ajustada no treino."""

    def __init__(self, C: float = 1.0, max_iter: int = 2_000):
        self.C = C
        self.max_iter = max_iter

    def fit(self, features: Any, y: Any) -> "CoefficientWeighter":
        if y is None:
            raise ValueError("CoefficientWeighter precisa do alvo para aprender os pesos.")
        matrix = np.asarray(features, dtype=float)
        model = LogisticRegression(C=self.C, max_iter=self.max_iter).fit(matrix, y)
        weights = np.abs(model.coef_[0])
        mean = weights.mean()
        self.weights_ = weights / mean if mean > 0 else np.ones_like(weights)
        return self

    def transform(self, features: Any) -> np.ndarray:
        return np.asarray(features, dtype=float) * self.weights_


def suggest_weighting_params(trial: optuna.Trial) -> dict[str, Any]:
    """``weighting_C`` só é sorteado quando os pesos estão ativos."""
    params: dict[str, Any] = {
        "feature_weighting": trial.suggest_categorical("feature_weighting", list(FEATURE_WEIGHTINGS))
    }
    if params["feature_weighting"] == "coef":
        params["weighting_C"] = trial.suggest_float("weighting_C", 1e-2, 10.0, log=True)
    return params
