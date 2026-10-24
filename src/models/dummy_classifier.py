"""Baseline que ignora os atributos e devolve a prevalência observada."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_dummy_classifier(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    strategy: str = "prior",
) -> Pipeline:
    """Referência mínima; ``prior`` não usa ``random_state``."""
    return tabular_pipeline(spec, DummyClassifier(strategy=strategy), scale_numeric=False)


def suggest_dummy_classifier_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sem hiperparâmetros a ajustar: a baseline deve permanecer fixa."""
    return {}
