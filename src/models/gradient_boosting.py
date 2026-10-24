"""Gradient Boosting clássico do scikit-learn."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import TREE_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_gradient_boosting(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_estimators: int = 250,
    learning_rate: float = 0.03,
    max_depth: int = 2,
    min_samples_leaf: int = 20,
    subsample: float = 0.85,
    max_features: float | str | None = None,
    loss: str = "log_loss",
    criterion: str = "friedman_mse",
    min_samples_split: int = 2,
    min_impurity_decrease: float = 0.0,
    n_iter_no_change: int | None = None,
    validation_fraction: float = 0.1,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    estimator = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        subsample=subsample,
        max_features=max_features,
        loss=loss,
        criterion=criterion,
        min_samples_split=min_samples_split,
        min_impurity_decrease=min_impurity_decrease,
        n_iter_no_change=n_iter_no_change,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_gradient_boosting_params(trial: optuna.Trial) -> dict[str, Any]:
    """``loss="exponential"`` equivale ao AdaBoost; parada antecipada é opcional."""
    early_stop = trial.suggest_categorical("early_stopping", [True, False])
    return {
        "loss": trial.suggest_categorical("loss", ["log_loss", "exponential"]),
        "criterion": trial.suggest_categorical("criterion", ["friedman_mse", "squared_error"]),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 100, log=True),
        "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 1e-8, 1e-3, log=True),
        "n_iter_no_change": trial.suggest_int("n_iter_no_change", 10, 50) if early_stop else None,
        "validation_fraction": trial.suggest_float("validation_fraction", 0.1, 0.25) if early_stop else 0.1,
        "n_estimators": trial.suggest_int("n_estimators", 50, 2_000, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 6),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "max_features": trial.suggest_float("max_features", 0.2, 1.0),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
