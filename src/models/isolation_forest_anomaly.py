"""Isolation Forest ajustado nos sobreviventes e calibrado em probabilidade."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import TREE_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline
from src.models._estimators import AnomalyScoreClassifier

if TYPE_CHECKING:
    import optuna


def build_isolation_forest_anomaly(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_estimators: int = 300,
    max_samples: int | float | str = "auto",
    max_features: float = 1.0,
    bootstrap: bool = False,
    calibration_C: float = 1.0,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``contamination`` não é ajustado: só afeta ``predict``, e aqui usamos o escore."""
    detector = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        max_features=max_features,
        bootstrap=bootstrap,
        contamination="auto",
        n_jobs=-1,
        random_state=random_state,
    )
    estimator = AnomalyScoreClassifier(
        detector=detector, calibration_C=calibration_C, random_state=random_state
    )
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=True,
        uf_feature=uf_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_isolation_forest_anomaly_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 1_000, log=True),
        "max_samples": trial.suggest_float("max_samples", 0.05, 1.0),
        "max_features": trial.suggest_float("max_features", 0.1, 1.0),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        "calibration_C": trial.suggest_float("calibration_C", 1e-2, 1e2, log=True),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
