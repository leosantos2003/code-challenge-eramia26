"""SVM linear, calibrado para produzir probabilidades."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.age_features import AGE_FEATURES
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna

# L1 exige squared_hinge (forma primal); hinge exige L2 (forma dual).
FORMULATIONS = {"l2_squared_hinge": ("l2", "squared_hinge"), "l2_hinge": ("l2", "hinge"),
                "l1_squared_hinge": ("l1", "squared_hinge")}


def build_linear_svm_calibrated(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    C: float = 0.7,
    class_weight: str | None = None,
    calibration_method: str = "sigmoid",
    calibration_cv: int = 3,
    penalty: str = "l2",
    loss: str = "squared_hinge",
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    estimator = CalibratedClassifierCV(
        estimator=LinearSVC(
            C=C, penalty=penalty, loss=loss, dual="auto", class_weight=class_weight, random_state=random_state
        ),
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


def suggest_linear_svm_calibrated_params(trial: optuna.Trial) -> dict[str, Any]:
    formulation = trial.suggest_categorical("formulation", list(FORMULATIONS))
    return {
        "C": trial.suggest_float("C", 1e-4, 1e2, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "calibration_method": trial.suggest_categorical("calibration_method", ["sigmoid", "isotonic"]),
        **dict(zip(("penalty", "loss"), FORMULATIONS[formulation])),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
    }
