"""XGBoost com árvores rasas e regularização."""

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
from src.models._estimators import RankerAsClassifier
from src.uf_features import spec_with_uf_feature

if TYPE_CHECKING:
    import optuna
    from sklearn.pipeline import Pipeline

XGBOOST_OBJECTIVES = ("binary", "pairwise")


def build_xgboost(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_estimators: int = 400,
    max_depth: int = 3,
    learning_rate: float = 0.03,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    min_child_weight: float = 10,
    reg_lambda: float = 5.0,
    reg_alpha: float = 0.0,
    gamma: float = 0.0,
    scale_pos_weight: float = 1.0,
    objective: str = "binary",
    pairwise_min_child_weight: float = 1e-3,
    pairwise_num_pairs: int = 8,
    grow_policy: str = "depthwise",
    max_leaves: int = 0,
    colsample_bylevel: float = 1.0,
    colsample_bynode: float = 1.0,
    max_delta_step: float = 0.0,
    max_bin: int = 256,
    booster: str = "gbtree",
    rate_drop: float = 0.0,
    skip_drop: float = 0.0,
    max_cat_to_onehot: int | None = None,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``gamma`` é o ganho mínimo para dividir; ``scale_pos_weight`` pesa a classe 1.

    ``objective="pairwise"`` treina com a perda logística par a par (``rank:pairwise``)
    sobre todos os pacientes num grupo, otimizando a ordenação óbito × cura, isto é,
    um substituto suave da AUC. Nesse modo os pares são sorteados na lista toda
    (``pairwise_num_pairs`` por paciente) e o gradiente é normalizado pelo grupo, então
    a hessiana de cada paciente é minúscula: ``min_child_weight`` dá lugar a
    ``pairwise_min_child_weight`` (com 10, nenhuma divisão é feita).
    ``scale_pos_weight`` não se aplica a esse modo.
    """
    if objective not in XGBOOST_OBJECTIVES:
        raise ValueError(f"objective deve ser um de {XGBOOST_OBJECTIVES}, não {objective!r}.")
    try:
        from xgboost import XGBClassifier, XGBRanker
    except ImportError as error:
        raise missing_dependency("xgboost", "xgboost") from error
    native: dict[str, Any] = {}
    if categorical_encoding == "native":
        positions = set(native_categorical_positions(spec, uf_feature))
        n_features = len(spec_with_uf_feature(spec, uf_feature).feature_columns)
        native = {
            "max_cat_to_onehot": max_cat_to_onehot,
            "enable_categorical": True,
            "feature_types": ["c" if i in positions else "q" for i in range(n_features)],
        }
    shared: dict[str, Any] = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        gamma=gamma,
        grow_policy=grow_policy,
        max_leaves=max_leaves,
        colsample_bylevel=colsample_bylevel,
        colsample_bynode=colsample_bynode,
        max_delta_step=max_delta_step,
        max_bin=max_bin,
        booster=booster,
        **({"rate_drop": rate_drop, "skip_drop": skip_drop} if booster == "dart" else {}),
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
        **native,
    )
    if objective == "pairwise":
        ranker = XGBRanker(
            objective="rank:pairwise",
            lambdarank_pair_method="mean",
            lambdarank_num_pair_per_sample=pairwise_num_pairs,
            min_child_weight=pairwise_min_child_weight,
            eval_metric="auc",
            **shared,
        )
        estimator: Any = RankerAsClassifier(ranker)
    else:
        estimator = XGBClassifier(
            min_child_weight=min_child_weight,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            **shared,
        )
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_xgboost_params(trial: optuna.Trial) -> dict[str, Any]:
    # O objetivo de ranking ("pairwise") saiu da busca: nos 8 trials do ajuste, o
    # melhor ficou em 0,732, contra 0,738 do binário. Continua disponível em
    # build_xgboost(objective="pairwise").
    features = suggest_feature_params(trial, NATIVE_TREE_ENCODINGS)
    grow_policy = trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"])
    # DART fica fora da busca por ora (ver abaixo); volta trocando para
    # trial.suggest_categorical("booster", ["gbtree", "dart"]).
    booster = "gbtree"
    extra: dict[str, Any] = {
        "grow_policy": grow_policy,
        "max_leaves": trial.suggest_int("max_leaves", 4, 128, log=True) if grow_policy == "lossguide" else 0,
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.3, 1.0),
        "colsample_bynode": trial.suggest_float("colsample_bynode", 0.05, 1.0),
        "max_delta_step": (
            trial.suggest_float("max_delta_step", 0.02, 10.0, log=True)
            if trial.suggest_categorical("use_max_delta_step", [True, False])
            else 0.0
        ),
        "max_bin": trial.suggest_int("max_bin", 32, 512, log=True),
        "booster": booster,
    }
    # DART recalcula as previsões de todas as árvores a cada rodada, então o custo
    # cresce com o quadrado do número de árvores (300 -> 600 árvores: 3,9x mais
    # lento): com 1.000+ árvores, um trial levava 20-40 min, contra segundos no
    # gbtree. Se voltar à busca, o teto de 400 mantém o custo comparável.
    max_estimators = 400 if booster == "dart" else 6_000
    if booster == "dart":
        extra["rate_drop"] = trial.suggest_float("rate_drop", 0.01, 0.5, log=True)
        extra["skip_drop"] = trial.suggest_float("skip_drop", 0.0, 0.75)
    if features["categorical_encoding"] == "native":
        extra["max_cat_to_onehot"] = trial.suggest_int("max_cat_to_onehot", 1, 32, log=True)
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, max_estimators, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 14),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1e-2, 100.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 100.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 100.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-6, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.5, 2.0, log=True),
        **extra,
        **features,
    }
