"""Random Forest com encolhimento hierárquico em cada árvore (``imodels``).

Cada árvore da floresta tem as predições dos nós puxadas para as dos ancestrais
(ver ``hs_decision_tree.py``). Os autores relatam ganho de acurácia em florestas;
uma reprodução independente encontrou ganho consistente em árvores únicas e menor
em florestas.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import TREE_ENCODINGS, suggest_feature_params
from src.models._common import missing_dependency, tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_hs_random_forest(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    reg_param: float = 10.0,
    n_estimators: int = 400,
    max_depth: int | None = None,
    min_samples_leaf: int = 2,
    max_features: float | str | None = "sqrt",
    criterion: str = "gini",
    bootstrap: bool = True,
    max_samples: float | None = None,
    shrinkage_scheme: str = "node_based",
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``reg_param`` é a força do encolhimento (0 = floresta original)."""
    try:
        from imodels import HSTreeClassifier
    except ImportError as error:
        raise missing_dependency("imodels", "hs_random_forest") from error
    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        criterion=criterion,
        bootstrap=bootstrap,
        max_samples=max_samples if bootstrap else None,
        n_jobs=-1,
        random_state=random_state,
    )
    estimator = HSTreeClassifier(estimator_=forest, reg_param=reg_param, shrinkage_scheme_=shrinkage_scheme)
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_hs_random_forest_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "reg_param": trial.suggest_float("reg_param", 0.1, 200.0, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 1_000, log=True),
        "max_depth": trial.suggest_categorical("max_depth", [None, 6, 10, 16]),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
        "max_features": trial.suggest_float("max_features", 0.1, 0.8),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        **(
            {"bootstrap": True, "max_samples": trial.suggest_float("max_samples", 0.3, 1.0)}
            if trial.suggest_categorical("bootstrap", [True, False])
            else {"bootstrap": False}
        ),
        "shrinkage_scheme": trial.suggest_categorical(
            "shrinkage_scheme", ["node_based", "leaf_based", "constant"]
        ),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
