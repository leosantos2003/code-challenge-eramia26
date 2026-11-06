"""Explainable Boosting Machine (InterpretML)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import TREE_ENCODINGS, suggest_feature_params
from src.models._common import missing_dependency, tabular_pipeline

if TYPE_CHECKING:
    import optuna
    from sklearn.pipeline import Pipeline


def build_ebm(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    interactions: int = 10,
    max_rounds: int = 1_000,
    learning_rate: float = 0.03,
    outer_bags: int = 8,
    validation_size: float = 0.15,
    max_bins: int = 1_024,
    max_interaction_bins: int = 64,
    inner_bags: int = 0,
    smoothing_rounds: int = 75,
    min_samples_leaf: int = 4,
    max_leaves: int = 2,
    reg_lambda: float = 0.0,
    greedy_ratio: float = 10.0,
    early_stopping_rounds: int = 100,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``interactions`` é o número de pares de atributos modelados além dos efeitos únicos."""
    try:
        from interpret.glassbox import ExplainableBoostingClassifier
    except ImportError as error:
        raise missing_dependency("interpret", "ebm") from error
    estimator = ExplainableBoostingClassifier(
        interactions=interactions,
        max_rounds=max_rounds,
        learning_rate=learning_rate,
        outer_bags=outer_bags,
        validation_size=validation_size,
        max_bins=max_bins,
        max_interaction_bins=max_interaction_bins,
        inner_bags=inner_bags,
        smoothing_rounds=smoothing_rounds,
        min_samples_leaf=min_samples_leaf,
        max_leaves=max_leaves,
        reg_lambda=reg_lambda,
        greedy_ratio=greedy_ratio,
        early_stopping_rounds=early_stopping_rounds,
        n_jobs=-1,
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


def suggest_ebm_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "interactions": trial.suggest_int("interactions", 0, 30),
        "max_rounds": trial.suggest_int("max_rounds", 200, 5_000, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.1, log=True),
        "outer_bags": trial.suggest_int("outer_bags", 4, 32),
        "validation_size": trial.suggest_float("validation_size", 0.1, 0.5),
        "max_bins": trial.suggest_int("max_bins", 32, 1_024, log=True),
        "max_interaction_bins": trial.suggest_int("max_interaction_bins", 8, 256, log=True),
        "inner_bags": trial.suggest_categorical("inner_bags", [0, 4]),
        "smoothing_rounds": trial.suggest_int("smoothing_rounds", 0, 500),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 50, log=True),
        "max_leaves": trial.suggest_int("max_leaves", 2, 8),
        "reg_lambda": (
            trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)
            if trial.suggest_categorical("use_reg_lambda", [True, False])
            else 0.0
        ),
        "greedy_ratio": trial.suggest_float("greedy_ratio", 0.0, 150.0),
        "early_stopping_rounds": trial.suggest_int("early_stopping_rounds", 20, 200, log=True),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
