"""Transformações de atributos aplicadas dentro dos pipelines."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import FeatureSpec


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
