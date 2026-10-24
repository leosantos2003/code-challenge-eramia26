"""Perceptron multicamadas com parada antecipada."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.age_features import AGE_FEATURES
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_mlp(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    hidden_layer_sizes: tuple[int, ...] = (64, 32),
    activation: str = "relu",
    alpha: float = 1e-3,
    learning_rate_init: float = 1e-3,
    batch_size: int = 128,
    validation_fraction: float = 0.15,
    n_iter_no_change: int = 25,
    max_iter: int = 500,
    solver: str = "adam",
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``alpha`` é a penalização L2; a parada antecipada separa ``validation_fraction``."""
    estimator = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        batch_size=batch_size,
        solver=solver,
        early_stopping=True,
        validation_fraction=validation_fraction,
        n_iter_no_change=n_iter_no_change,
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


def suggest_mlp_params(trial: optuna.Trial) -> dict[str, Any]:
    n_layers = trial.suggest_int("n_layers", 1, 3)
    layers = tuple(
        trial.suggest_int(f"units_layer_{index}", 8, 256, log=True) for index in range(n_layers)
    )
    return {
        "hidden_layer_sizes": layers,
        "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
        "alpha": trial.suggest_float("alpha", 1e-6, 1.0, log=True),
        "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "solver": trial.suggest_categorical("solver", ["adam", "lbfgs"]),
        "validation_fraction": trial.suggest_float("validation_fraction", 0.1, 0.25),
        "n_iter_no_change": trial.suggest_int("n_iter_no_change", 10, 50),
        **suggest_feature_params(trial, LINEAR_ENCODINGS, AGE_FEATURES),
    }
