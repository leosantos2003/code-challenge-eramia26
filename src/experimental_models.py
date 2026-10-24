"""Estimadores adicionais que não existem prontos como classificadores no sklearn.

Os componentes deste módulo seguem a interface fit/predict_proba para
participarem da mesma validação OOF dos classificadores supervisionados.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression, SGDOneClassSVM
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted


def _matrix(features: object) -> np.ndarray:
    """Converte a saída densa do pré-processamento em matriz numérica validada."""
    return check_array(features, accept_sparse=False, dtype=np.float64)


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
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.C = C
        self.random_state = random_state

    def _rule_matrix(self, matrix: np.ndarray) -> sparse.csr_matrix:
        leaves = np.asarray(self.tree_ensemble_.apply(matrix), dtype=np.int64)
        leaves = leaves.reshape(len(matrix), -1)
        return self.rule_encoder_.transform(leaves)

    def _design_matrix(self, matrix: np.ndarray) -> sparse.csr_matrix:
        linear_features = sparse.csr_matrix(self.scaler_.transform(matrix))
        return sparse.hstack((linear_features, self._rule_matrix(matrix)), format="csr")

    def fit(self, features: object, target: object) -> "RuleFitLikeClassifier":
        matrix = _matrix(features)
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
            l1_ratio=1.0,
            C=self.C,
            max_iter=4_000,
            random_state=self.random_state,
        ).fit(design, y)
        self.n_rules_ = int(design.shape[1] - matrix.shape[1])
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, features: object) -> np.ndarray:
        check_is_fitted(self, ("tree_ensemble_", "linear_model_"))
        return self.linear_model_.predict_proba(self._design_matrix(_matrix(features)))

    def predict(self, features: object) -> np.ndarray:
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


class ClassConditionalDensityClassifier(ClassifierMixin, BaseEstimator):
    """Classificador Bayesiano com uma densidade estimada por classe."""

    def __init__(
        self,
        *,
        density: Literal["kde", "gaussian_mixture"],
        bandwidth: float = 0.8,
        n_components: int = 3,
        reg_covar: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.density = density
        self.bandwidth = bandwidth
        self.n_components = n_components
        self.reg_covar = reg_covar
        self.random_state = random_state

    def _new_density(self, sample_count: int) -> KernelDensity | GaussianMixture:
        if self.density == "kde":
            return KernelDensity(bandwidth=self.bandwidth, kernel="gaussian")
        if self.density == "gaussian_mixture":
            return GaussianMixture(
                n_components=min(self.n_components, sample_count),
                covariance_type="diag",
                reg_covar=self.reg_covar,
                max_iter=200,
                n_init=2,
                random_state=self.random_state,
            )
        raise ValueError(f"Densidade desconhecida: {self.density!r}.")

    def fit(self, features: object, target: object) -> "ClassConditionalDensityClassifier":
        matrix = _matrix(features)
        y = np.asarray(target)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("ClassConditionalDensityClassifier requer exatamente duas classes.")

        self.densities_ = []
        self.log_priors_ = []
        for class_label in self.classes_:
            rows = matrix[y == class_label]
            if len(rows) == 0:
                raise ValueError(f"A classe {class_label!r} não possui amostras.")
            self.densities_.append(self._new_density(len(rows)).fit(rows))
            self.log_priors_.append(float(np.log(len(rows) / len(matrix))))
        self.log_priors_ = np.asarray(self.log_priors_)
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, features: object) -> np.ndarray:
        check_is_fitted(self, ("densities_", "log_priors_"))
        matrix = _matrix(features)
        log_joint = np.column_stack(
            [density.score_samples(matrix) + prior for density, prior in zip(self.densities_, self.log_priors_)]
        )
        log_joint -= log_joint.max(axis=1, keepdims=True)
        probability = np.exp(log_joint)
        return probability / probability.sum(axis=1, keepdims=True)

    def predict(self, features: object) -> np.ndarray:
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


class AnomalyScoreClassifier(ClassifierMixin, BaseEstimator):
    """Converte um detector de anomalia em probabilidades da classe de interesse.

    O detector é ajustado somente nos sobreviventes (classe 0). Uma regressão
    logística de uma variável converte o escore de anomalia em probabilidade de
    óbito; essa calibração ocorre somente dentro do fold de treinamento.
    """

    def __init__(
        self,
        *,
        detector: Literal["isolation_forest", "sgd_one_class_svm"],
        normal_label: int = 0,
        random_state: int | None = None,
    ) -> None:
        self.detector = detector
        self.normal_label = normal_label
        self.random_state = random_state

    def _new_detector(self) -> IsolationForest | SGDOneClassSVM:
        if self.detector == "isolation_forest":
            return IsolationForest(
                n_estimators=300,
                max_samples="auto",
                contamination="auto",
                n_jobs=-1,
                random_state=self.random_state,
            )
        if self.detector == "sgd_one_class_svm":
            return SGDOneClassSVM(
                nu=0.15,
                max_iter=2_000,
                tol=1e-3,
                random_state=self.random_state,
            )
        raise ValueError(f"Detector desconhecido: {self.detector!r}.")

    def _anomaly_score(self, matrix: np.ndarray) -> np.ndarray:
        # score_samples alto significa observação normal; inverter torna alto =
        # mais anômalo, que é a direção esperada para a probabilidade de óbito.
        return -np.asarray(self.detector_.score_samples(matrix), dtype=float)

    def fit(self, features: object, target: object) -> "AnomalyScoreClassifier":
        matrix = _matrix(features)
        y = np.asarray(target)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2 or self.normal_label not in self.classes_:
            raise ValueError("AnomalyScoreClassifier requer classes binárias incluindo a classe normal 0.")
        self.anomaly_label_ = next(label for label in self.classes_ if label != self.normal_label)
        normal_rows = matrix[y == self.normal_label]
        if len(normal_rows) < 2:
            raise ValueError("São necessárias ao menos duas observações normais para detectar anomalias.")

        self.detector_ = self._new_detector().fit(normal_rows)
        scores = self._anomaly_score(matrix).reshape(-1, 1)
        is_anomaly = (y == self.anomaly_label_).astype(int)
        self.calibrator_ = LogisticRegression(C=1.0, max_iter=2_000, random_state=self.random_state).fit(
            scores, is_anomaly
        )
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, features: object) -> np.ndarray:
        check_is_fitted(self, ("detector_", "calibrator_", "anomaly_label_"))
        score = self._anomaly_score(_matrix(features)).reshape(-1, 1)
        anomaly_probability = self.calibrator_.predict_proba(score)[:, 1]
        probability = np.empty((len(score), 2), dtype=float)
        anomaly_index = int(np.flatnonzero(self.classes_ == self.anomaly_label_)[0])
        probability[:, anomaly_index] = anomaly_probability
        probability[:, 1 - anomaly_index] = 1.0 - anomaly_probability
        return probability

    def predict(self, features: object) -> np.ndarray:
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]
