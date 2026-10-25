"""Transformações de atributos aplicadas dentro dos pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import check_encoding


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


def _categorical_encoder(
    categorical_encoding: str, target_smooth: float | str, *, scale_numeric: bool
) -> Pipeline:
    """Imputação pela moda seguida da codificação escolhida (ver ``src/encodings.py``)."""
    check_encoding(categorical_encoding)
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="most_frequent"))]
    if categorical_encoding == "one_hot":
        steps.append(("one_hot", OneHotEncoder(handle_unknown="ignore")))
    elif categorical_encoding == "ordinal":
        steps.append(
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        )
    elif categorical_encoding == "native":
        # Categoria inédita vira ausente, que os estimadores nativos aceitam.
        steps.append(
            ("native", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan))
        )
    else:
        # fit_transform usa validação cruzada interna: a linha não vê o próprio rótulo.
        steps.append(
            (
                "target",
                TargetEncoder(
                    target_type="binary",
                    smooth=target_smooth,
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                ),
            )
        )
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def make_preprocessor(
    spec: FeatureSpec,
    *,
    scale_numeric: bool,
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> ColumnTransformer:
    """Cria imputação, codificação e, quando necessário, padronização.

    A saída tem as numéricas primeiro e as nominais depois; com ``native`` e
    ``ordinal``, cada nominal ocupa uma única coluna.
    """
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = [
        ("numeric", Pipeline(numeric_steps), spec.numeric_columns)
    ]
    if spec.categorical_columns:
        encoder = _categorical_encoder(
            categorical_encoding, target_smooth, scale_numeric=scale_numeric
        )
        transformers.append(("categorical", encoder, spec.categorical_columns))
    # GradientBoostingClassifier não aceita matrizes esparsas.
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


class CategoryDtypePreprocessor(CatBoostPreprocessor):
    """Como ``CatBoostPreprocessor``, mas com as nominais em ``category`` do pandas.

    Usado por RealMLP e TabM (``pytabkit``), que detectam nominais pelo dtype. As
    categorias são as do treino; uma categoria inédita vira a moda do treino.
    """

    def fit(self, features: pd.DataFrame, y: object = None) -> "CategoryDtypePreprocessor":
        super().fit(features, y)
        frame = super().transform(features)
        self.categories_ = {
            column: sorted(frame[column].unique()) for column in self.spec.categorical_columns
        }
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        frame = super().transform(features)
        for column, categories in self.categories_.items():
            values = frame[column].where(
                frame[column].isin(categories), self.categorical_fill_values_[column]
            )
            frame[column] = pd.Categorical(values, categories=categories)
        for column in self.spec.numeric_columns:
            frame[column] = frame[column].astype("float32")
        return frame


class NumericMatrixPreprocessor(BaseEstimator, TransformerMixin):
    """Matriz ``float`` com numéricas e depois nominais (códigos), ausentes preservados.

    Para modelos que recebem as posições das nominais e tratam ausentes por conta
    própria, como o TabPFN.
    """

    def __init__(self, spec: FeatureSpec):
        self.spec = spec

    def fit(self, features: pd.DataFrame, y: object = None) -> "NumericMatrixPreprocessor":
        self.n_features_in_ = len(self.spec.feature_columns)
        return self

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        frame = pd.DataFrame(features).loc[:, self.spec.feature_columns]
        return frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


class ScaleColumns(BaseEstimator, TransformerMixin):
    """Multiplica a matriz por um fator fixo (usado para escalar um bloco de dummies)."""

    def __init__(self, factor: float = 1.0):
        self.factor = factor

    def fit(self, features: Any, y: object = None) -> "ScaleColumns":
        self.n_features_in_ = np.asarray(features).shape[1]
        return self

    def transform(self, features: Any) -> Any:
        return features * self.factor
