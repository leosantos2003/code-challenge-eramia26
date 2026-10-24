"""Atributos opcionais derivados da idade (``sociodemografico3``).

A mortalidade tem forma de U na idade: cerca de 37% até 1 ano, 24% entre 5 e
11 anos e então sobe até quase 90% acima dos 90. Um único coeficiente linear
não representa essa curva; árvores a representam sozinhas. Por isso a opção
``age_feature`` só existe nos modelos lineares, de distância, de densidade e
na MLP, em que faixas e principalmente a curva melhoraram a AUC (KNN +0,02);
nos modelos de árvores as duas pioraram.

- ``faixas``: 12 faixas etárias como nova nominal (codificada como as demais);
- ``spline``: base de B-splines cúbicas com nós fixos (0, 5, 18, 40, 60, 80 e
  102 anos), sem depender dos dados; a idade original continua no modelo.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import SplineTransformer

from src.data import FeatureSpec

AGE_COLUMN = "sociodemografico3"
AGE_BAND_COLUMN = "faixa_etaria"
AGE_FEATURES = ("none", "faixas", "spline")
# Bernoulli NB lê toda entrada como 0/1: só as faixas (one-hot) lhe dão a idade.
AGE_BANDS_ONLY = ("none", "faixas")
# Limites superiores (inclusive) das faixas: ≤1, 2–4, 5–11, 12–17, 18–29, …, 80–89, 90+.
AGE_BAND_EDGES = (-np.inf, 1, 4, 11, 17, 29, 39, 49, 59, 69, 79, 89, np.inf)
SPLINE_KNOTS = (0, 5, 18, 40, 60, 80, 102)
SPLINE_DEGREE = 3
SPLINE_COLUMNS = tuple(
    f"idade_spline{index}" for index in range(len(SPLINE_KNOTS) + SPLINE_DEGREE - 1)
)


def _check(age_feature: str) -> None:
    if age_feature not in AGE_FEATURES:
        raise ValueError(f"age_feature deve ser um de {AGE_FEATURES}, não {age_feature!r}.")


def spec_with_age_feature(spec: FeatureSpec, age_feature: str) -> FeatureSpec:
    """Inclui as colunas derivadas na especificação usada pelo pré-processamento."""
    _check(age_feature)
    if age_feature == "faixas":
        return replace(spec, categorical_columns=[*spec.categorical_columns, AGE_BAND_COLUMN])
    if age_feature == "spline":
        return replace(spec, numeric_columns=[*spec.numeric_columns, *SPLINE_COLUMNS])
    return spec


class AgeFeatureAdder(BaseEstimator, TransformerMixin):
    """Acrescenta ao DataFrame as faixas etárias ou a base de splines da idade.

    Idade ausente é preenchida pela mediana do treino antes das splines; nas
    faixas, fica ausente e é imputada pelo pré-processamento seguinte.
    """

    def __init__(self, age_feature: str = "none", age_column: str = AGE_COLUMN):
        self.age_feature = age_feature
        self.age_column = age_column

    def fit(self, features: pd.DataFrame, y: object = None) -> "AgeFeatureAdder":
        _check(self.age_feature)
        age = pd.to_numeric(pd.DataFrame(features)[self.age_column], errors="coerce")
        self.age_median_ = float(age.median()) if age.notna().any() else 0.0
        if self.age_feature == "spline":
            knots = np.asarray(SPLINE_KNOTS, dtype=float).reshape(-1, 1)
            self.spline_ = SplineTransformer(
                degree=SPLINE_DEGREE, knots=knots, extrapolation="linear"
            ).fit(knots)
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame(features).copy()
        age = pd.to_numeric(frame[self.age_column], errors="coerce")
        if self.age_feature == "faixas":
            bands = pd.cut(age, AGE_BAND_EDGES, labels=False)
            frame[AGE_BAND_COLUMN] = bands.astype("float64")
        elif self.age_feature == "spline":
            basis = self.spline_.transform(age.fillna(self.age_median_).to_frame().to_numpy())
            frame[list(SPLINE_COLUMNS)] = basis
        return frame
