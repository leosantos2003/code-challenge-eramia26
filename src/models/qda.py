"""Análise discriminante quadrática regularizada."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.age_features import AGE_FEATURES
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_qda(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    reg_param: float = 0.1,
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``reg_param`` encolhe cada covariância rumo à identidade; QDA é determinístico."""
    estimator = QuadraticDiscriminantAnalysis(reg_param=reg_param)
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        age_feature=age_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_qda_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "reg_param": trial.suggest_float("reg_param", 0.0, 1.0),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
    }
