"""LightGBM com crescimento por folha."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import NATIVE_TREE_ENCODINGS, suggest_feature_params
from src.models._common import (
    missing_dependency,
    native_categorical_positions,
    tabular_pipeline,
)

if TYPE_CHECKING:
    import optuna
    from sklearn.pipeline import Pipeline


def build_lightgbm(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_estimators: int = 400,
    num_leaves: int = 15,
    max_depth: int = -1,
    learning_rate: float = 0.03,
    min_child_samples: int = 30,
    min_child_weight: float = 1e-3,
    min_split_gain: float = 0.0,
    subsample: float = 0.8,
    subsample_freq: int = 1,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 0.0,
    reg_lambda: float = 5.0,
    boosting_type: str = "gbdt",
    drop_rate: float = 0.1,
    skip_drop: float = 0.5,
    extra_trees: bool = False,
    path_smooth: float = 0.0,
    max_bin: int = 255,
    feature_fraction_bynode: float = 1.0,
    class_weight: str | None = None,
    cat_smooth: float = 10.0,
    cat_l2: float = 10.0,
    max_cat_threshold: int = 32,
    min_data_per_group: int = 100,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``num_leaves`` é o principal controle de complexidade; ``max_depth=-1`` não limita.

    ``subsample`` só tem efeito com ``subsample_freq > 0``.
    """
    try:
        from lightgbm import LGBMClassifier
    except ImportError as error:
        raise missing_dependency("lightgbm", "lightgbm") from error
    native: dict[str, Any] = {}
    if categorical_encoding == "native":
        native = {
            "categorical_feature": native_categorical_positions(spec, uf_feature),
            "cat_smooth": cat_smooth,
            "cat_l2": cat_l2,
            "max_cat_threshold": max_cat_threshold,
            "min_data_per_group": min_data_per_group,
        }
    dart = {"drop_rate": drop_rate, "skip_drop": skip_drop} if boosting_type == "dart" else {}
    estimator = LGBMClassifier(
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_samples=min_child_samples,
        min_child_weight=min_child_weight,
        min_split_gain=min_split_gain,
        subsample=subsample,
        subsample_freq=subsample_freq,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        boosting_type=boosting_type,
        class_weight=class_weight,
        extra_trees=extra_trees,
        path_smooth=path_smooth,
        max_bin=max_bin,
        feature_fraction_bynode=feature_fraction_bynode,
        **dart,
        n_jobs=-1,
        random_state=random_state,
        verbosity=-1,
        **native,
    )
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def _zero_or_log(trial: optuna.Trial, name: str, low: float, high: float) -> float:
    """0 exato ou valor em escala log entre ``low`` e ``high``: a escala log não inclui
    o 0, então ele entra como opção à parte."""
    if trial.suggest_categorical(f"use_{name}", [True, False]):
        return trial.suggest_float(name, low, high, log=True)
    return 0.0


def suggest_lightgbm_params(trial: optuna.Trial) -> dict[str, Any]:
    subsample_freq = trial.suggest_int("subsample_freq", 0, 30)
    bounded = trial.suggest_categorical("bound_depth", [True, False])
    features = suggest_feature_params(trial, NATIVE_TREE_ENCODINGS)
    boosting_type = trial.suggest_categorical("boosting_type", ["gbdt", "dart"])
    extra: dict[str, Any] = {
        "boosting_type": boosting_type,
        "extra_trees": trial.suggest_categorical("extra_trees", [True, False]),
        "path_smooth": (
            trial.suggest_float("path_smooth", 1e-3, 10.0, log=True)
            if trial.suggest_categorical("use_path_smooth", [True, False])
            else 0.0
        ),
        "max_bin": trial.suggest_int("max_bin", 32, 512, log=True),
        "feature_fraction_bynode": trial.suggest_float("feature_fraction_bynode", 0.3, 1.0),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    if boosting_type == "dart":
        extra["drop_rate"] = trial.suggest_float("drop_rate", 0.01, 0.5, log=True)
        extra["skip_drop"] = trial.suggest_float("skip_drop", 0.0, 0.9)
    if features["categorical_encoding"] == "native":
        extra["cat_smooth"] = trial.suggest_float("cat_smooth", 1.0, 100.0, log=True)
        extra["cat_l2"] = trial.suggest_float("cat_l2", 0.01, 100.0, log=True)
        extra["max_cat_threshold"] = trial.suggest_int("max_cat_threshold", 4, 64, log=True)
        extra["min_data_per_group"] = trial.suggest_int("min_data_per_group", 1, 200, log=True)
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 10_000, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 2, 128, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 12) if bounded else -1,
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 300, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1e-3, 10.0, log=True),
        "min_split_gain": _zero_or_log(trial, "min_split_gain", 1e-10, 1.0),
        "subsample_freq": subsample_freq,
        "subsample": trial.suggest_float("subsample", 0.5, 1.0) if subsample_freq > 0 else 1.0,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": _zero_or_log(trial, "reg_alpha", 1e-8, 100.0),
        "reg_lambda": _zero_or_log(trial, "reg_lambda", 1e-10, 100.0),
        **extra,
        **features,
    }
