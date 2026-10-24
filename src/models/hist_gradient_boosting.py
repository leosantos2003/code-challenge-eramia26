"""Histogram-based Gradient Boosting do scikit-learn."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import NATIVE_TREE_ENCODINGS, suggest_feature_params
from src.models._common import native_categorical_positions, tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_hist_gradient_boosting(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    learning_rate: float = 0.04,
    max_iter: int = 300,
    max_leaf_nodes: int | None = 15,
    max_depth: int | None = None,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.0,
    max_features: float = 1.0,
    max_bins: int = 255,
    early_stopping: bool | str = "auto",
    validation_fraction: float = 0.1,
    n_iter_no_change: int = 10,
    class_weight: str | None = None,
    interaction_cst: str | None = None,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``max_features`` é a fração de atributos sorteada em cada divisão."""
    estimator = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        max_features=max_features,
        max_bins=max_bins,
        early_stopping=early_stopping,
        validation_fraction=validation_fraction,
        n_iter_no_change=n_iter_no_change,
        class_weight=class_weight,
        interaction_cst=interaction_cst,
        categorical_features=(
            native_categorical_positions(spec, uf_feature)
            if categorical_encoding == "native"
            else "from_dtype"
        ),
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


def suggest_hist_gradient_boosting_params(trial: optuna.Trial) -> dict[str, Any]:
    """``interaction_cst="no_interactions"`` transforma o modelo numa GAM (só efeitos
    aditivos); ``early_stopping="auto"`` fica desligado abaixo de 10.000 linhas."""
    early_stop = trial.suggest_categorical("early_stopping", [True, False])
    bounded = trial.suggest_categorical("bound_depth", [True, False])
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 50, 2_000, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 2, 64, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 12) if bounded else None,
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 200, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        "max_bins": trial.suggest_int("max_bins", 32, 255, log=True),
        "early_stopping": early_stop,
        "n_iter_no_change": trial.suggest_int("n_iter_no_change", 5, 50) if early_stop else 10,
        "validation_fraction": trial.suggest_float("validation_fraction", 0.1, 0.25) if early_stop else 0.1,
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "interaction_cst": trial.suggest_categorical("interaction_cst", [None, "pairwise", "no_interactions"]),
        **suggest_feature_params(trial, NATIVE_TREE_ENCODINGS),
    }
