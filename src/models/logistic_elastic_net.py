"""Regressão logística com penalização Elastic Net (mistura de L1 e L2)."""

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


def build_logistic_elastic_net(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    C: float = 0.7,
    l1_ratio: float = 0.5,
    class_weight: str | None = None,
    max_iter: int = 5_000,
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``l1_ratio`` vai de 0 (só L2) a 1 (só L1); ``saga`` aceita qualquer mistura."""
    estimator = LogisticRegression(
        solver="saga",
        C=C,
        l1_ratio=l1_ratio,
        class_weight=class_weight,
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
    )


def suggest_logistic_elastic_net_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "C": trial.suggest_float("C", 1e-4, 1e2, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
    }
