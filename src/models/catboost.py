"""CatBoost com tratamento nativo das variáveis nominais."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.models._common import missing_dependency, native_categorical_pipeline
from src.uf_features import UF_FEATURES, spec_with_uf_feature

if TYPE_CHECKING:
    import optuna
    from sklearn.pipeline import Pipeline


def build_catboost(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    iterations: int = 400,
    depth: int = 6,
    learning_rate: float = 0.04,
    l2_leaf_reg: float = 5.0,
    random_strength: float = 1.0,
    bootstrap_type: str | None = None,
    bagging_temperature: float | None = None,
    subsample: float | None = None,
    border_count: int | None = None,
    grow_policy: str | None = None,
    min_data_in_leaf: int | None = None,
    max_leaves: int | None = None,
    one_hot_max_size: int | None = None,
    rsm: float | None = None,
    leaf_estimation_iterations: int | None = None,
    auto_class_weights: str | None = None,
    uf_feature: str = "none",
) -> Pipeline:
    """Árvores simétricas; ``random_strength`` adiciona ruído à escolha das divisões."""
    try:
        from catboost import CatBoostClassifier
    except ImportError as error:
        raise missing_dependency("catboost", "catboost") from error
    estimator = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        random_strength=random_strength,
        bootstrap_type=bootstrap_type,
        bagging_temperature=bagging_temperature,
        subsample=subsample,
        border_count=border_count,
        grow_policy=grow_policy,
        min_data_in_leaf=min_data_in_leaf,
        max_leaves=max_leaves,
        one_hot_max_size=one_hot_max_size,
        rsm=rsm,
        leaf_estimation_iterations=leaf_estimation_iterations,
        auto_class_weights=auto_class_weights,
        loss_function="Logloss",
        eval_metric="AUC",
        cat_features=spec_with_uf_feature(spec, uf_feature).categorical_columns,
        random_seed=random_state,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )
    return native_categorical_pipeline(spec, estimator, uf_feature=uf_feature)


def suggest_catboost_params(trial: optuna.Trial) -> dict[str, Any]:
    """``one_hot_max_size`` decide se a UF (27 valores) vira one-hot ou estatística
    de alvo ordenada (CTR); ``None`` nos demais mantém o padrão do CatBoost."""
    bootstrap_type = trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS", "No"])
    grow_policy = trial.suggest_categorical("grow_policy", ["SymmetricTree", "Depthwise", "Lossguide"])
    return {
        "bootstrap_type": bootstrap_type,
        "bagging_temperature": (
            trial.suggest_float("bagging_temperature", 0.0, 10.0) if bootstrap_type == "Bayesian" else None
        ),
        "subsample": (
            trial.suggest_float("subsample", 0.5, 1.0) if bootstrap_type in ("Bernoulli", "MVS") else None
        ),
        "grow_policy": grow_policy,
        "min_data_in_leaf": (
            trial.suggest_int("min_data_in_leaf", 1, 100, log=True) if grow_policy != "SymmetricTree" else None
        ),
        "max_leaves": trial.suggest_int("max_leaves", 4, 64, log=True) if grow_policy == "Lossguide" else None,
        "border_count": trial.suggest_categorical("border_count", [32, 64, 128, 254]),
        "one_hot_max_size": trial.suggest_categorical("one_hot_max_size", [2, 6, 32]),
        "rsm": trial.suggest_float("rsm", 0.3, 1.0),
        "leaf_estimation_iterations": trial.suggest_int("leaf_estimation_iterations", 1, 10),
        "auto_class_weights": trial.suggest_categorical("auto_class_weights", [None, "Balanced"]),
        "iterations": trial.suggest_int("iterations", 100, 3_000, log=True),
        "depth": trial.suggest_int("depth", 2, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 100.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
        "uf_feature": trial.suggest_categorical("uf_feature", list(UF_FEATURES)),
    }
