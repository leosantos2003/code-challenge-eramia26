"""Classificador Bayesiano com uma densidade KDE por classe."""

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


def build_kde_bayes(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    bandwidth: float = 0.8,
    kernel: str = "gaussian",
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
    feature_weighting: str = "none",
    weighting_C: float = 1.0,
) -> Pipeline:
    """Largura de banda sobre numéricas padronizadas."""
    estimator = ClassConditionalDensityClassifier(
        density="kde", bandwidth=bandwidth, kernel=kernel, random_state=random_state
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


def suggest_kde_bayes_params(trial: optuna.Trial) -> dict[str, Any]:
    """Só kernels de suporte infinito: os de suporte finito (tophat, epanechnikov...)
    dão densidade zero às duas classes longe dos dados e a probabilidade fica indefinida."""
    return {
        "bandwidth": trial.suggest_float("bandwidth", 0.05, 5.0, log=True),
        "kernel": trial.suggest_categorical("kernel", ["gaussian", "exponential"]),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
        **suggest_weighting_params(trial),
    }
