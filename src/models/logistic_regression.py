"""Regressão logística com penalização L2."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.age_features import AGE_FEATURES
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_logistic_regression(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    C: float = 0.7,
    class_weight: str | None = None,
    max_iter: int = 2_000,
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """Numéricas padronizadas, pois a penalização trata os coeficientes por igual."""
    estimator = LogisticRegression(
        C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state
    )
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=True,
        uf_feature=uf_feature,
        age_feature=age_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_logistic_regression_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "C": trial.suggest_float("C", 1e-4, 1e2, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
    }
