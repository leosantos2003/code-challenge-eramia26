"""Ensemble RuleFit-like: regras de folhas de boosting + regressão logística L1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.encodings import TREE_ENCODINGS, suggest_feature_params
from src.models._common import tabular_pipeline
from src.models._estimators import as_matrix

if TYPE_CHECKING:
    import optuna


class RuleFitLikeClassifier(ClassifierMixin, BaseEstimator):
    """Ensemble esparso de regras de árvores e regressão logística L1.

    A implementação segue a ideia central do RuleFit: árvores de gradient
    boosting geram regras binárias (folhas), que são combinadas com as
    variáveis originais por uma regressão logística com penalização L1.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 120,
        learning_rate: float = 0.03,
        max_depth: int = 3,
        min_samples_leaf: int = 20,
        subsample: float = 0.8,
        C: float = 0.3,
        include_linear: bool = True,
        l1_ratio: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.C = C
        self.include_linear = include_linear
        self.l1_ratio = l1_ratio
        self.random_state = random_state

    def _rule_matrix(self, matrix: np.ndarray) -> sparse.csr_matrix:
        leaves = np.asarray(self.tree_ensemble_.apply(matrix), dtype=np.int64)
        leaves = leaves.reshape(len(matrix), -1)
        return self.rule_encoder_.transform(leaves)

    def _design_matrix(self, matrix: np.ndarray) -> sparse.csr_matrix:
        rules = self._rule_matrix(matrix)
        # getattr: modelos salvos antes desta opção sempre usavam os termos lineares.
        if not getattr(self, "include_linear", True):
            return rules
        linear_features = sparse.csr_matrix(self.scaler_.transform(matrix))
        return sparse.hstack((linear_features, rules), format="csr")

    def fit(self, features: object, target: object) -> "RuleFitLikeClassifier":
        matrix = as_matrix(features)
        y = np.asarray(target)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("RuleFitLikeClassifier requer exatamente duas classes.")

        self.tree_ensemble_ = GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            subsample=self.subsample,
            random_state=self.random_state,
        ).fit(matrix, y)
        leaves = np.asarray(self.tree_ensemble_.apply(matrix), dtype=np.int64).reshape(len(matrix), -1)
        self.rule_encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True).fit(leaves)
        self.scaler_ = StandardScaler().fit(matrix)
        design = self._design_matrix(matrix)
        self.linear_model_ = LogisticRegression(
            solver="saga",
            l1_ratio=self.l1_ratio,
            C=self.C,
            max_iter=4_000,
            random_state=self.random_state,
        ).fit(design, y)
        self.n_rules_ = int(design.shape[1] - (matrix.shape[1] if self.include_linear else 0))
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, features: object) -> np.ndarray:
        check_is_fitted(self, ("tree_ensemble_", "linear_model_"))
        return self.linear_model_.predict_proba(self._design_matrix(as_matrix(features)))

    def predict(self, features: object) -> np.ndarray:
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


def build_rulefit_like(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_estimators: int = 120,
    learning_rate: float = 0.03,
    max_depth: int = 3,
    min_samples_leaf: int = 20,
    subsample: float = 0.8,
    C: float = 0.3,
    include_linear: bool = True,
    l1_ratio: float = 1.0,
    uf_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
) -> Pipeline:
    """``max_depth`` define o tamanho das regras; ``C`` controla quantas sobrevivem ao L1."""
    estimator = RuleFitLikeClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        subsample=subsample,
        C=C,
        include_linear=include_linear,
        l1_ratio=l1_ratio,
        random_state=random_state,
    )
    return tabular_pipeline(
        spec,
        estimator,
        scale_numeric=False,
        uf_feature=uf_feature,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )


def suggest_rulefit_like_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 30, 500, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 5),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
        "include_linear": trial.suggest_categorical("include_linear", [True, False]),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.1, 1.0),
        **suggest_feature_params(trial, TREE_ENCODINGS),
    }
