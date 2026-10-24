"""Registro dos modelos avaliados no desafio.

Cada modelo vive em ``src/models/<nome>.py`` com duas funções:

- ``build_<nome>(spec, random_state, **hiperparâmetros)``: cria o pipeline com
  pré-processamento; os padrões dos argumentos são a configuração atual.
- ``suggest_<nome>_params(trial)``: espaço de busca do Optuna, devolvendo um
  ``dict`` que pode ser passado diretamente a ``make_model``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

from src.config import MODEL_NAMES, RANDOM_STATE
from src.data import FeatureSpec
from src.models import (
    aode,
    bart,
    bernoulli_nb,
    catboost,
    decision_tree,
    dummy_classifier,
    ebm,
    extra_trees,
    figs,
    gaussian_mixture_bayes,
    gradient_boosting,
    hist_gradient_boosting,
    hs_decision_tree,
    hs_random_forest,
    isolation_forest_anomaly,
    kde_bayes,
    knn,
    lda,
    lightgbm,
    linear_svm_calibrated,
    logistic_elastic_net,
    logistic_random_intercept,
    logistic_regression,
    mlp,
    qda,
    random_forest,
    realmlp,
    risk_score,
    rulefit_like,
    sgd_one_class_svm_anomaly,
    stacking_ensemble,
    svm_rbf,
    symbolic_regression,
    tabicl,
    tabm,
    tabpfn,
    tabpfn_finetuned,
    xgboost,
)

if TYPE_CHECKING:
    import optuna


@dataclass(frozen=True)
class ModelDefinition:
    """Fábrica, espaço de busca e dependência externa (módulo, pacote pip) de um modelo."""

    build: Callable[..., Any]
    suggest_params: Callable[["optuna.Trial"], dict[str, Any]]
    dependency: tuple[str, str] | None = None


MODELS: dict[str, ModelDefinition] = {
    "dummy_classifier": ModelDefinition(
        dummy_classifier.build_dummy_classifier, dummy_classifier.suggest_dummy_classifier_params
    ),
    "logistic_regression": ModelDefinition(
        logistic_regression.build_logistic_regression,
        logistic_regression.suggest_logistic_regression_params,
    ),
    "logistic_elastic_net": ModelDefinition(
        logistic_elastic_net.build_logistic_elastic_net,
        logistic_elastic_net.suggest_logistic_elastic_net_params,
    ),
    "lda": ModelDefinition(lda.build_lda, lda.suggest_lda_params),
    "qda": ModelDefinition(qda.build_qda, qda.suggest_qda_params),
    "bernoulli_nb": ModelDefinition(bernoulli_nb.build_bernoulli_nb, bernoulli_nb.suggest_bernoulli_nb_params),
    "knn": ModelDefinition(knn.build_knn, knn.suggest_knn_params),
    "decision_tree": ModelDefinition(
        decision_tree.build_decision_tree, decision_tree.suggest_decision_tree_params
    ),
    "random_forest": ModelDefinition(
        random_forest.build_random_forest, random_forest.suggest_random_forest_params
    ),
    "extra_trees": ModelDefinition(extra_trees.build_extra_trees, extra_trees.suggest_extra_trees_params),
    "gradient_boosting": ModelDefinition(
        gradient_boosting.build_gradient_boosting, gradient_boosting.suggest_gradient_boosting_params
    ),
    "rulefit_like": ModelDefinition(rulefit_like.build_rulefit_like, rulefit_like.suggest_rulefit_like_params),
    "hist_gradient_boosting": ModelDefinition(
        hist_gradient_boosting.build_hist_gradient_boosting,
        hist_gradient_boosting.suggest_hist_gradient_boosting_params,
    ),
    "xgboost": ModelDefinition(xgboost.build_xgboost, xgboost.suggest_xgboost_params, ("xgboost", "xgboost")),
    "lightgbm": ModelDefinition(
        lightgbm.build_lightgbm, lightgbm.suggest_lightgbm_params, ("lightgbm", "lightgbm")
    ),
    "catboost": ModelDefinition(
        catboost.build_catboost, catboost.suggest_catboost_params, ("catboost", "catboost")
    ),
    "tabicl": ModelDefinition(tabicl.build_tabicl, tabicl.suggest_tabicl_params, ("tabicl", "tabicl")),
    "svm_rbf": ModelDefinition(svm_rbf.build_svm_rbf, svm_rbf.suggest_svm_rbf_params),
    "linear_svm_calibrated": ModelDefinition(
        linear_svm_calibrated.build_linear_svm_calibrated,
        linear_svm_calibrated.suggest_linear_svm_calibrated_params,
    ),
    "mlp": ModelDefinition(mlp.build_mlp, mlp.suggest_mlp_params),
    "ebm": ModelDefinition(ebm.build_ebm, ebm.suggest_ebm_params, ("interpret", "interpret-core")),
    "stacking_ensemble": ModelDefinition(
        stacking_ensemble.build_stacking_ensemble, stacking_ensemble.suggest_stacking_ensemble_params
    ),
    "kde_bayes": ModelDefinition(kde_bayes.build_kde_bayes, kde_bayes.suggest_kde_bayes_params),
    "gaussian_mixture_bayes": ModelDefinition(
        gaussian_mixture_bayes.build_gaussian_mixture_bayes,
        gaussian_mixture_bayes.suggest_gaussian_mixture_bayes_params,
    ),
    "logistic_random_intercept": ModelDefinition(
        logistic_random_intercept.build_logistic_random_intercept,
        logistic_random_intercept.suggest_logistic_random_intercept_params,
    ),
    "aode": ModelDefinition(aode.build_aode, aode.suggest_aode_params),
    "hs_decision_tree": ModelDefinition(
        hs_decision_tree.build_hs_decision_tree,
        hs_decision_tree.suggest_hs_decision_tree_params,
        ("imodels", "imodels"),
    ),
    "hs_random_forest": ModelDefinition(
        hs_random_forest.build_hs_random_forest,
        hs_random_forest.suggest_hs_random_forest_params,
        ("imodels", "imodels"),
    ),
    "tabpfn": ModelDefinition(tabpfn.build_tabpfn, tabpfn.suggest_tabpfn_params, ("tabpfn", "tabpfn")),
    "tabpfn_finetuned": ModelDefinition(
        tabpfn_finetuned.build_tabpfn_finetuned,
        tabpfn_finetuned.suggest_tabpfn_finetuned_params,
        ("tabpfn", "tabpfn"),
    ),
    "realmlp": ModelDefinition(realmlp.build_realmlp, realmlp.suggest_realmlp_params, ("pytabkit", "pytabkit")),
    "tabm": ModelDefinition(tabm.build_tabm, tabm.suggest_tabm_params, ("pytabkit", "pytabkit")),
    "bart": ModelDefinition(bart.build_bart, bart.suggest_bart_params, ("stochtree", "stochtree")),
    "figs": ModelDefinition(figs.build_figs, figs.suggest_figs_params, ("imodels", "imodels")),
    "risk_score": ModelDefinition(
        risk_score.build_risk_score, risk_score.suggest_risk_score_params, ("fasterrisk", "fasterrisk")
    ),
    "symbolic_regression": ModelDefinition(
        symbolic_regression.build_symbolic_regression,
        symbolic_regression.suggest_symbolic_regression_params,
        ("pysr", "pysr"),
    ),
    "isolation_forest_anomaly": ModelDefinition(
        isolation_forest_anomaly.build_isolation_forest_anomaly,
        isolation_forest_anomaly.suggest_isolation_forest_anomaly_params,
    ),
    "sgd_one_class_svm_anomaly": ModelDefinition(
        sgd_one_class_svm_anomaly.build_sgd_one_class_svm_anomaly,
        sgd_one_class_svm_anomaly.suggest_sgd_one_class_svm_anomaly_params,
    ),
}

if set(MODELS) != set(MODEL_NAMES):
    raise RuntimeError("src.models.MODELS e src.config.MODEL_NAMES listam modelos diferentes.")


def _definition(name: str) -> ModelDefinition:
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(f"Modelo inválido: {name}. Opções: {', '.join(MODEL_NAMES)}") from None


def make_model(name: str, spec: FeatureSpec, random_state: int = RANDOM_STATE, **params: Any) -> Any:
    """Cria um modelo com seu pré-processamento; ``params`` sobrescreve os padrões do arquivo."""
    return _definition(name).build(spec, random_state, **params)


def suggest_params(name: str, trial: "optuna.Trial") -> dict[str, Any]:
    """Sorteia hiperparâmetros de ``name`` para um trial do Optuna."""
    return _definition(name).suggest_params(trial)


def validate_model_dependencies(model_names: tuple[str, ...] | list[str]) -> None:
    """Interrompe antes do treino se faltar pacote de algum modelo solicitado."""
    missing = []
    for model_name in model_names:
        dependency = _definition(model_name).dependency
        if dependency is not None and find_spec(dependency[0]) is None:
            missing.append(f"{model_name} ({dependency[1]})")
    if missing:
        raise ImportError(
            "Dependências ausentes para: "
            + ", ".join(missing)
            + ". Instale com: python -m pip install -r config/requirements.txt"
        )
