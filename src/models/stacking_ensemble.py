"""Stacking de logística, Extra Trees e Hist. Gradient Boosting."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import LINEAR_ENCODINGS, suggest_feature_params
from src.models.extra_trees import build_extra_trees
from src.models.hist_gradient_boosting import build_hist_gradient_boosting
from src.models.logistic_regression import build_logistic_regression

if TYPE_CHECKING:
    import optuna


def build_stacking_ensemble(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    final_C: float = 0.7,
    cv: int = 3,
    passthrough: bool = False,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> StackingClassifier:
    """Ensemble de modelos complementares, combinado por CV interna.

    Os modelos de base usam os hiperparâmetros padrão dos próprios arquivos;
    ajuste-os lá. ``uf_feature`` e a codificação valem para os três modelos de base.
    ``passthrough`` entrega também as colunas brutas ao meta-modelo, sem
    padronização nem one-hot.
    """
    base = {
        "spec": spec,
        "random_state": random_state,
        "uf_feature": uf_feature,
        "categorical_encoding": categorical_encoding,
        "target_smooth": target_smooth,
    }
    estimators = [
        ("logistic_regression", build_logistic_regression(**base)),
        ("extra_trees", build_extra_trees(**base)),
        ("hist_gradient_boosting", build_hist_gradient_boosting(**base)),
    ]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=final_C, max_iter=2_000, random_state=random_state),
        stack_method="predict_proba",
        cv=cv,
        n_jobs=1,
        passthrough=passthrough,
    )


def suggest_stacking_ensemble_params(trial: optuna.Trial) -> dict[str, Any]:
    """Só o meta-modelo; ``passthrough`` fica fora porque as colunas brutas chegariam
    sem padronização e com as nominais como códigos inteiros."""
    return {
        "final_C": trial.suggest_float("final_C", 1e-3, 1e2, log=True),
        "cv": trial.suggest_int("cv", 3, 5),
        **suggest_feature_params(trial, LINEAR_ENCODINGS),
    }
