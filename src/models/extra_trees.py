"""Extra Trees (árvores extremamente aleatorizadas)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import TREE_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_extra_trees(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_estimators: int = 500,
    criterion: str = "gini",
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 4,
    max_features: float | str | None = "sqrt",
    bootstrap: bool = False,
    max_samples: float | None = None,
    class_weight: str | None = None,
    max_leaf_nodes: int | None = None,
    min_impurity_decrease: float = 0.0,
    ccp_alpha: float = 0.0,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``max_samples`` (fração por árvore) só vale com ``bootstrap=True``."""
    estimator = ExtraTreesClassifier(
        n_estimators=n_estimators,
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=bootstrap,
        max_samples=max_samples if bootstrap else None,
        class_weight=class_weight,
        max_leaf_nodes=max_leaf_nodes,
        min_impurity_decrease=min_impurity_decrease,
        ccp_alpha=ccp_alpha,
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


def suggest_extra_trees_params(trial: optuna.Trial) -> dict[str, Any]:
    bootstrap = trial.suggest_categorical("bootstrap", [True, False])
    bounded = trial.suggest_categorical("bound_depth", [True, False])
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1_500, log=True),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        "max_depth": trial.suggest_int("max_depth", 3, 30) if bounded else None,
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 50, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 100, log=True),
        "max_features": trial.suggest_float("max_features", 0.05, 1.0),
        "bootstrap": bootstrap,
        "max_samples": trial.suggest_float("max_samples", 0.3, 1.0) if bootstrap else None,
        "class_weight": trial.suggest_categorical(
            "class_weight", [None, "balanced", "balanced_subsample"]
        ),
        "max_leaf_nodes": (
            trial.suggest_int("max_leaf_nodes", 8, 1_024, log=True)
            if trial.suggest_categorical("bound_leaves", [True, False])
            else None
        ),
        "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 1e-8, 1e-3, log=True),
        "ccp_alpha": trial.suggest_float("ccp_alpha", 1e-8, 1e-3, log=True),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
