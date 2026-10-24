"""FIGS: Fast Interpretable Greedy-tree Sums (Tan et al., PNAS 2025; ``imodels``).

Cresce várias árvores pequenas ao mesmo tempo: a cada passo, escolhe a melhor
divisão entre todas as folhas de todas as árvores, ou abre uma árvore nova, até
``max_rules`` divisões no total. O resultado é uma soma de poucas árvores rasas,
legível como um conjunto de regras, que captura efeitos aditivos (como uma GAM) e
algumas interações.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import TREE_ENCODINGS, suggest_feature_params
from src.models._common import missing_dependency, tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_figs(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    max_rules: int = 20,
    max_trees: int | None = None,
    max_depth: int | None = 4,
    min_impurity_decrease: float = 0.0,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``max_rules`` limita o total de divisões somando todas as árvores."""
    try:
        from imodels import FIGSClassifier
    except ImportError as error:
        raise missing_dependency("imodels", "figs") from error
    estimator = FIGSClassifier(
        max_rules=max_rules,
        max_trees=max_trees,
        max_depth=max_depth,
        min_impurity_decrease=min_impurity_decrease,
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


def suggest_figs_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "max_rules": trial.suggest_int("max_rules", 4, 60, log=True),
        "max_trees": trial.suggest_categorical("max_trees", [None, 2, 4, 8]),
        "max_depth": trial.suggest_categorical("max_depth", [None, 2, 3, 4, 6]),
        "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 1e-6, 1e-2, log=True),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
