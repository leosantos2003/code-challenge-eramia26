"""K vizinhos mais próximos."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.age_features import AGE_FEATURES
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.feature_weighting import suggest_weighting_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_knn(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_neighbors: int = 51,
    weights: str = "distance",
    p: int = 2,
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
    feature_weighting: str = "none",
    weighting_C: float = 1.0,
) -> Pipeline:
    """Distâncias sobre numéricas padronizadas; ``p=1`` Manhattan, ``p=2`` Euclidiana."""
    estimator = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, p=p, n_jobs=-1)
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=True,
        uf_feature=uf_feature,
        age_feature=age_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
        feature_weighting=feature_weighting,
        weighting_C=weighting_C,
    )


def suggest_knn_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_neighbors": trial.suggest_int("n_neighbors", 5, 301, log=True),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "p": trial.suggest_categorical("p", [1, 2]),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
        **suggest_weighting_params(trial),
    }
