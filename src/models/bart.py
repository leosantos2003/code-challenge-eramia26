"""BART: Bayesian Additive Regression Trees (Chipman, George e McCulloch, 2010).

Como o boosting, é uma soma de muitas árvores pequenas; diferente dele, é um
modelo bayesiano completo: priors mantêm cada árvore rasa (probabilidade de
dividir um nó na profundidade ``d`` igual a ``alpha * (1 + d) ** -beta``) e o
ajuste amostra a posterior por MCMC, com a probabilidade final sendo a média das
amostras (ligação probit). Em tabelas pequenas costuma competir com boosting
ajustado usando os padrões. Implementação do ``stochtree``, que acelera o início
com iterações "grow-from-root" (XBART) antes do MCMC.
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


def build_bart(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    num_trees: int = 200,
    alpha: float = 0.95,
    beta: float = 2.0,
    min_samples_leaf: int = 5,
    max_depth: int = 10,
    num_gfr: int = 10,
    num_burnin: int = 0,
    num_mcmc: int = 100,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``alpha`` e ``beta`` são o prior de profundidade das árvores; ``num_gfr`` e
    ``num_mcmc`` são as iterações de inicialização e as amostras da posterior."""
    try:
        from stochtree import StochTreeBARTBinaryClassifier
    except ImportError as error:
        raise missing_dependency("stochtree", "bart") from error
    estimator = StochTreeBARTBinaryClassifier(
        num_gfr=num_gfr,
        num_burnin=num_burnin,
        num_mcmc=num_mcmc,
        general_params={"random_seed": random_state},
        mean_forest_params={
            "num_trees": num_trees,
            "alpha": alpha,
            "beta": beta,
            "min_samples_leaf": min_samples_leaf,
            "max_depth": max_depth,
        },
    )
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_bart_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "num_trees": trial.suggest_int("num_trees", 50, 400, log=True),
        "alpha": trial.suggest_float("alpha", 0.5, 0.99),
        "beta": trial.suggest_float("beta", 0.5, 3.0),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "num_mcmc": trial.suggest_int("num_mcmc", 50, 300, log=True),
        # Sem iterações GFR (XBART), o MCMC parte do zero e precisa de aquecimento.
        **(
            {"num_gfr": num_gfr, "num_burnin": 0}
            if (num_gfr := trial.suggest_int("num_gfr", 0, 20)) > 0
            else {"num_gfr": 0, "num_burnin": trial.suggest_int("num_burnin", 100, 500, log=True)}
        ),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
