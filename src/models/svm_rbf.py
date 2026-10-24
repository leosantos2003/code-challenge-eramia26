"""SVM com kernel RBF, calibrado para produzir probabilidades."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.age_features import AGE_FEATURES
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_svm_rbf(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    C: float = 1.0,
    gamma: str | float = "scale",
    class_weight: str | None = None,
    calibration_method: str = "sigmoid",
    calibration_cv: int = 3,
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """A calibração interna (sigmoid ou isotonic) gera ``predict_proba`` para AUC e submissão."""
    estimator = CalibratedClassifierCV(
        estimator=SVC(C=C, gamma=gamma, class_weight=class_weight, random_state=random_state),
        method=calibration_method,
        cv=calibration_cv,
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


def suggest_svm_rbf_params(trial: optuna.Trial) -> dict[str, Any]:
    use_scale = trial.suggest_categorical("gamma_scale", [True, False])
    return {
        "C": trial.suggest_float("C", 1e-2, 1e3, log=True),
        "gamma": "scale" if use_scale else trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "calibration_method": trial.suggest_categorical("calibration_method", ["sigmoid", "isotonic"]),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
    }
