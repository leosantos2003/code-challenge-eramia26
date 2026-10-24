"""Árvore de decisão única."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import TREE_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_decision_tree(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    criterion: str = "entropy",
    max_depth: int | None = 7,
    min_samples_split: int = 2,
    min_samples_leaf: int = 20,
    max_features: float | str | None = None,
    ccp_alpha: float = 0.0,
    class_weight: str | None = None,
    max_leaf_nodes: int | None = None,
    min_impurity_decrease: float = 0.0,
    splitter: str = "best",
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    estimator = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        ccp_alpha=ccp_alpha,
        class_weight=class_weight,
        max_leaf_nodes=max_leaf_nodes,
        min_impurity_decrease=min_impurity_decrease,
        splitter=splitter,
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


def suggest_decision_tree_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        "max_depth": trial.suggest_int("max_depth", 2, 16),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 100, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 200, log=True),
        "max_features": trial.suggest_float("max_features", 0.2, 1.0),
        "ccp_alpha": trial.suggest_float("ccp_alpha", 1e-6, 1e-2, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "splitter": trial.suggest_categorical("splitter", ["best", "random"]),
        "max_leaf_nodes": (
            trial.suggest_int("max_leaf_nodes", 4, 256, log=True)
            if trial.suggest_categorical("bound_leaves", [True, False])
            else None
        ),
        "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 1e-7, 1e-2, log=True),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
