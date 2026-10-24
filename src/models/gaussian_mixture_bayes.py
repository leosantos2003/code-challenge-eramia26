"""Classificador Bayesiano com uma mistura gaussiana por classe."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.pipeline import Pipeline

from src.age_features import AGE_FEATURES
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.feature_weighting import suggest_weighting_params
from src.models._common import tabular_pipeline
from src.models._estimators import ClassConditionalDensityClassifier

if TYPE_CHECKING:
    import optuna


def build_gaussian_mixture_bayes(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_components: int = 3,
    covariance_type: str = "diag",
    reg_covar: float = 1e-4,
    n_init: int = 2,
    max_iter: int = 200,
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
    feature_weighting: str = "none",
    weighting_C: float = 1.0,
) -> Pipeline:
    estimator = ClassConditionalDensityClassifier(
        density="gaussian_mixture",
        n_components=n_components,
        covariance_type=covariance_type,
        reg_covar=reg_covar,
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
    )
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


def suggest_gaussian_mixture_bayes_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_components": trial.suggest_int("n_components", 1, 12),
        "covariance_type": trial.suggest_categorical(
            "covariance_type", ["diag", "full", "tied", "spherical"]
        ),
        "reg_covar": trial.suggest_float("reg_covar", 1e-6, 1e-1, log=True),
        "n_init": trial.suggest_int("n_init", 1, 5),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
        **suggest_weighting_params(trial),
    }
