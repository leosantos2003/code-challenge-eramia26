"""Regressão simbólica (PySR; Cranmer, 2023): procura uma fórmula explícita.

Uma busca evolutiva sobre expressões (operadores ``+``, ``-``, ``*`` e funções
unárias) encontra ``f(x)`` que minimiza a perda logística; a probabilidade de
óbito é ``1 / (1 + exp(-f(x)))``. O resultado é uma fórmula legível, que equilibra
precisão e tamanho conforme ``model_selection`` (``"accuracy"``: a de menor perda
entre as fórmulas de até ``maxsize`` nós). As numéricas são padronizadas e as
nominais entram por target encoding (uma coluna cada), para não multiplicar as
variáveis da busca. Sem padronização, com a idade de 0 a 102, a busca ignorava a
idade (AUC 0,65 num fold contra 0,73 padronizado).

O PySR roda em Julia (instalada automaticamente pelo ``juliacall`` na primeira
execução, alguns minutos). A predição usa só a fórmula, via sympy/numpy.
"""

from __future__ import annotations

import tempfile
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.models._common import missing_dependency, tabular_pipeline

if TYPE_CHECKING:
    import optuna

# Perda logística estável para rótulo t em {0, 1} e escore p (margem m = (2t - 1)p).
LOGISTIC_LOSS = """function logistic_loss(p, t)
    m = (2 * t - 1) * p
    return max(-m, zero(m)) + log1p(exp(-abs(m)))
end"""


class SymbolicClassifier(ClassifierMixin, BaseEstimator):
    """Classificador binário a partir de uma fórmula encontrada pelo PySR."""

    def __init__(
        self,
        niterations: int = 40,
        maxsize: int = 20,
        populations: int = 15,
        parsimony: float = 1e-3,
        unary_operators: tuple[str, ...] = ("exp", "abs"),
        model_selection: str = "accuracy",
        random_state: int = RANDOM_STATE,
    ):
        self.niterations = niterations
        self.maxsize = maxsize
        self.populations = populations
        self.parsimony = parsimony
        self.unary_operators = unary_operators
        self.model_selection = model_selection
        self.random_state = random_state

    def fit(self, features: Any, y: Any) -> "SymbolicClassifier":
        try:
            from pysr import PySRRegressor
        except ImportError as error:
            raise missing_dependency("pysr", "symbolic_regression") from error
        target = np.asarray(y)
        self.classes_ = np.unique(target)
        if len(self.classes_) != 2:
            raise ValueError("SymbolicClassifier requer exatamente duas classes.")
        matrix = np.asarray(features, dtype=float)
        self.regressor_ = PySRRegressor(
            niterations=self.niterations,
            maxsize=self.maxsize,
            populations=self.populations,
            parsimony=self.parsimony,
            binary_operators=["+", "-", "*"],
            unary_operators=list(self.unary_operators),
            elementwise_loss=LOGISTIC_LOSS,
            model_selection=self.model_selection,
            deterministic=True,
            parallelism="serial",
            random_state=self.random_state,
            progress=False,
            verbosity=0,
            # Sem isto o PySR grava um diretório outputs/<data> na pasta atual a cada ajuste.
            output_directory=tempfile.mkdtemp(prefix="pysr_"),
        ).fit(matrix, (target == self.classes_[1]).astype(float))
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, features: Any) -> np.ndarray:
        check_is_fitted(self, "regressor_")
        score = np.asarray(self.regressor_.predict(np.asarray(features, dtype=float)), dtype=float)
        score = np.nan_to_num(score, nan=0.0, posinf=50.0, neginf=-50.0)
        positive = 1.0 / (1.0 + np.exp(-np.clip(score, -50, 50)))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(features), axis=1)]

    def formula(self) -> str:
        """Fórmula escolhida, em termos de x0, x1, ... (colunas após o pré-processamento)."""
        check_is_fitted(self, "regressor_")
        return str(self.regressor_.sympy())


def build_symbolic_regression(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    niterations: int = 40,
    maxsize: int = 20,
    populations: int = 15,
    parsimony: float = 1e-3,
    model_selection: str = "accuracy",
    unary_operators: str = "exp,abs",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``maxsize`` limita o tamanho da fórmula; ``parsimony`` penaliza fórmulas longas."""
    estimator = SymbolicClassifier(
        niterations=niterations,
        maxsize=maxsize,
        populations=populations,
        parsimony=parsimony,
        model_selection=model_selection,
        unary_operators=tuple(unary_operators.split(",")),
        random_state=random_state,
    )
    return tabular_pipeline(
        spec, estimator, scale_numeric=True, categorical_encoding="target", target_smooth=target_smooth
    )


def suggest_symbolic_regression_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "niterations": trial.suggest_int("niterations", 20, 100, log=True),
        "maxsize": trial.suggest_int("maxsize", 10, 35),
        "parsimony": trial.suggest_float("parsimony", 1e-5, 1e-2, log=True),
        "model_selection": trial.suggest_categorical("model_selection", ["accuracy", "best"]),
        "populations": trial.suggest_int("populations", 8, 40, log=True),
        "unary_operators": trial.suggest_categorical(
            "unary_operators", ["exp,abs", "exp,abs,square", "exp,abs,tanh"]
        ),
    }
