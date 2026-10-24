"""TabICL: modelo fundacional tabular pré-treinado (aprendizado em contexto)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.models._common import missing_dependency, native_categorical_pipeline
from src.uf_features import UF_FEATURES

if TYPE_CHECKING:
    import optuna
    from sklearn.pipeline import Pipeline


def build_tabicl(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_estimators: int = 4,
    batch_size: int = 4,
    kv_cache: bool = False,
    softmax_temperature: float = 0.9,
    average_logits: bool = True,
    outlier_threshold: float = 4.0,
    uf_feature: str = "none",
) -> Pipeline:
    """``n_estimators`` é o número de visões do conjunto combinadas na predição.

    ``batch_size`` e ``kv_cache`` afetam memória e tempo, não o resultado. TabICL
    lida nativamente com as nominais; o pré-processamento só completa ausências.
    """
    try:
        from tabicl import TabICLClassifier
    except ImportError as error:
        raise missing_dependency("tabicl", "tabicl") from error
    estimator = TabICLClassifier(
        n_estimators=n_estimators,
        batch_size=batch_size,
        kv_cache=kv_cache,
        softmax_temperature=softmax_temperature,
        average_logits=average_logits,
        outlier_threshold=outlier_threshold,
        random_state=random_state,
        n_jobs=-1,
        verbose=False,
    )
    return native_categorical_pipeline(spec, estimator, uf_feature=uf_feature)


def suggest_tabicl_params(trial: optuna.Trial) -> dict[str, Any]:
    """Modelo pré-treinado: só ajustes de inferência (visões, temperatura, combinação)."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 1, 32, log=True),
        "softmax_temperature": trial.suggest_float("softmax_temperature", 0.5, 1.2),
        "average_logits": trial.suggest_categorical("average_logits", [True, False]),
        "outlier_threshold": trial.suggest_float("outlier_threshold", 2.0, 10.0, log=True),
        "uf_feature": trial.suggest_categorical("uf_feature", list(UF_FEATURES)),
    }
