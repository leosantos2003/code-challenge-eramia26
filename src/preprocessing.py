"""Transformações de atributos aplicadas dentro dos pipelines."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import FeatureSpec


class CatBoostPreprocessor(BaseEstimator, TransformerMixin):
    """Preserva DataFrame e categorias para o tratamento nativo do CatBoost."""

    def __init__(self, spec: FeatureSpec):
        self.spec = spec

    def fit(self, features: pd.DataFrame, y: object = None) -> "CatBoostPreprocessor":
        frame = pd.DataFrame(features)
        self.numeric_fill_values_ = {
            column: pd.to_numeric(frame[column], errors="coerce").median()
            for column in self.spec.numeric_columns
        }
        self.categorical_fill_values_ = {}
        for column in self.spec.categorical_columns:
            mode = frame[column].dropna().mode()
            self.categorical_fill_values_[column] = str(mode.iloc[0]) if not mode.empty else "__MISSING__"
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame(features).loc[:, self.spec.feature_columns].copy()
        for column in self.spec.numeric_columns:
            fill_value = self.numeric_fill_values_[column]
            if pd.isna(fill_value):
                fill_value = 0.0
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(fill_value)
        for column in self.spec.categorical_columns:
            frame[column] = frame[column].fillna(self.categorical_fill_values_[column]).astype(str)
        return frame


def make_preprocessor(spec: FeatureSpec, *, scale_numeric: bool) -> ColumnTransformer:
    """Cria imputação, codificação e, quando necessário, padronização."""
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = [
        ("numeric", Pipeline(numeric_steps), spec.numeric_columns)
    ]
    if spec.categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                spec.categorical_columns,
            )
        )
    # GradientBoostingClassifier não aceita matrizes esparsas.
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
