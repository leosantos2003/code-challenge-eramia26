"""Leitura, validação de esquema e especificação das variáveis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from src.config import NOMINAL_FEATURES


@dataclass(frozen=True)
class FeatureSpec:
    """Colunas usadas por um pipeline de predição."""

    id_column: str
    target_column: str | None
    numeric_columns: list[str]
    categorical_columns: list[str]

    @property
    def feature_columns(self) -> list[str]:
        return self.numeric_columns + self.categorical_columns


def _normalized_lookup(columns: Iterable[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for column in columns:
        normalized = str(column).strip().casefold()
        if normalized in lookup:
            raise ValueError(f"Há colunas ambíguas após normalização: {column!r}.")
        lookup[normalized] = column
    return lookup


def _required_column(columns: Iterable[str], name: str) -> str:
    lookup = _normalized_lookup(columns)
    try:
        return lookup[name.casefold()]
    except KeyError as exc:
        available = ", ".join(map(str, columns))
        raise ValueError(
            f"A coluna obrigatória {name!r} não foi encontrada. "
            f"Colunas disponíveis: {available}"
        ) from exc


def make_feature_spec(
    frame: pd.DataFrame, *, id_column: str, target_column: str | None
) -> FeatureSpec:
    """Classifica as preditoras em numéricas e nominais conforme o regulamento."""
    excluded = {id_column}
    if target_column is not None:
        excluded.add(target_column)
    features = [column for column in frame.columns if column not in excluded]
    if not features:
        raise ValueError("Nenhuma variável preditora foi encontrada.")

    categorical = [
        column for column in features if str(column).strip().casefold() in NOMINAL_FEATURES
    ]
    numeric = [column for column in features if column not in categorical]
    return FeatureSpec(
        id_column=id_column,
        target_column=target_column,
        numeric_columns=numeric,
        categorical_columns=categorical,
    )


def read_training_data(path: str) -> tuple[pd.DataFrame, pd.Series, FeatureSpec]:
    """Lê dados rotulados e devolve atributos, alvo e especificação."""
    frame = pd.read_csv(path)
    id_column = _required_column(frame.columns, "id")
    target_column = _required_column(frame.columns, "desfecho")
    spec = make_feature_spec(frame, id_column=id_column, target_column=target_column)

    target = pd.to_numeric(frame[target_column], errors="raise")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("A coluna desfecho deve conter somente as classes 0 e 1.")
    if target.nunique() != 2:
        raise ValueError("O conjunto de treino precisa conter as duas classes.")
    return frame.loc[:, spec.feature_columns].copy(), target.astype(int), spec


def read_test_data(path: str) -> tuple[pd.DataFrame, pd.Series, str]:
    """Lê teste sem rótulo, preservando a coluna identificadora original."""
    frame = pd.read_csv(path)
    id_column = _required_column(frame.columns, "id")
    target_columns = [column for column in frame.columns if str(column).strip().casefold() == "desfecho"]
    if target_columns:
        target_column = target_columns[0]
        if frame[target_column].notna().any():
            raise ValueError("O CSV de teste não pode trazer valores de desfecho.")
        frame = frame.drop(columns=target_column)
    return frame.drop(columns=[id_column]).copy(), frame[id_column].copy(), id_column


def validate_test_features(test_features: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Garante o mesmo conjunto de atributos e a mesma ordem do treinamento."""
    expected = spec.feature_columns
    missing = sorted(set(expected) - set(test_features.columns))
    extra = sorted(set(test_features.columns) - set(expected))
    if missing or extra:
        details = []
        if missing:
            details.append(f"ausentes: {', '.join(missing)}")
        if extra:
            details.append(f"inesperadas: {', '.join(extra)}")
        raise ValueError("As colunas do teste não correspondem ao treino (" + "; ".join(details) + ").")
    return test_features.loc[:, expected].copy()
