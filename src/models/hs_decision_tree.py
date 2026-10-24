"""Árvore de decisão com encolhimento hierárquico (Agarwal et al., ICML 2022).

Depois de treinada, a predição de cada nó é puxada para a média dos nós
ancestrais, com força ``reg_param`` maior em nós com poucas amostras. A estrutura
da árvore não muda; folhas pequenas deixam de dar probabilidades extremas, o que
permite árvores mais profundas sem tanto sobreajuste. Implementação do ``imodels``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import TREE_ENCODINGS, suggest_feature_params
from src.models._common import missing_dependency, tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_hs_decision_tree(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    reg_param: float = 50.0,
    criterion: str = "entropy",
    max_depth: int | None = 7,
    min_samples_leaf: int = 20,
    max_features: float | str | None = None,
    shrinkage_scheme: str = "node_based",
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``reg_param`` é a força do encolhimento (0 = árvore original)."""
    try:
        from imodels import HSTreeClassifier
    except ImportError as error:
        raise missing_dependency("imodels", "hs_decision_tree") from error
    tree = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
    )
    estimator = HSTreeClassifier(estimator_=tree, reg_param=reg_param, shrinkage_scheme_=shrinkage_scheme)
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_hs_decision_tree_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "reg_param": trial.suggest_float("reg_param", 0.1, 200.0, log=True),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 100, log=True),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        "shrinkage_scheme": trial.suggest_categorical(
            "shrinkage_scheme", ["node_based", "leaf_based", "constant"]
        ),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
