"""Análise discriminante linear."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.age_features import AGE_FEATURES
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_lda(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    solver: str = "lsqr",
    shrinkage: str | float | None = "auto",
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``shrinkage="auto"`` usa Ledoit-Wolf; só vale para os solvers ``lsqr`` e ``eigen``.

    LDA é determinístico, por isso ``random_state`` não é usado.
    """
    estimator = LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage)
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        age_feature=age_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_lda_params(trial: optuna.Trial) -> dict[str, Any]:
    use_auto = trial.suggest_categorical("auto_shrinkage", [True, False])
    return {
        "solver": trial.suggest_categorical("solver", ["lsqr", "eigen"]),
        "shrinkage": "auto" if use_auto else trial.suggest_float("shrinkage", 0.0, 1.0),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
    }
