"""One-Class SVM linear (SGD) ajustado nos sobreviventes e calibrado em probabilidade."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import Pipeline

from src.age_features import AGE_FEATURES
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline
from src.models._estimators import AnomalyScoreClassifier

if TYPE_CHECKING:
    import optuna


def build_sgd_one_class_svm_anomaly(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    nu: float = 0.15,
    max_iter: int = 2_000,
    tol: float = 1e-3,
    calibration_C: float = 1.0,
    learning_rate: str = "optimal",
    eta0: float = 0.01,
    average: bool = False,
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``nu`` limita a fração de treino tratada como fora da fronteira."""
    detector = SGDOneClassSVM(
        nu=nu,
        max_iter=max_iter,
        tol=tol,
        learning_rate=learning_rate,
        eta0=eta0,
        average=average,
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
        age_feature=age_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_sgd_one_class_svm_anomaly_params(trial: optuna.Trial) -> dict[str, Any]:
    schedule = trial.suggest_categorical("learning_rate", ["optimal", "invscaling", "adaptive", "constant"])
    return {
        "nu": trial.suggest_float("nu", 0.01, 0.5, log=True),
        "learning_rate": schedule,
        # ``eta0`` só é usado fora do modo "optimal".
        "eta0": 0.01 if schedule == "optimal" else trial.suggest_float("eta0", 1e-4, 1.0, log=True),
        "average": trial.suggest_categorical("average", [True, False]),
        "calibration_C": trial.suggest_float("calibration_C", 1e-2, 1e2, log=True),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
    }
