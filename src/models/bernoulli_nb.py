"""Naive Bayes de Bernoulli."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline

from src.age_features import AGE_BANDS_ONLY
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import ONE_HOT_ONLY, suggest_feature_params
from src.models._common import tabular_pipeline

if TYPE_CHECKING:
    import optuna


def build_bernoulli_nb(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    alpha: float = 1.0,
    fit_prior: bool = True,
    binarize: float | None = 0.0,
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """Binariza cada atributo em ``> binarize``; nas variáveis 0/1 isso não muda nada,
    mas transforma a idade em "maior que zero". Determinístico."""
    estimator = BernoulliNB(alpha=alpha, fit_prior=fit_prior, binarize=binarize)
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        age_feature=age_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_bernoulli_nb_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "alpha": trial.suggest_float("alpha", 1e-3, 10.0, log=True),
        "fit_prior": trial.suggest_categorical("fit_prior", [True, False]),
        **suggest_feature_params(trial, ONE_HOT_ONLY, AGE_BANDS_ONLY),
    }
