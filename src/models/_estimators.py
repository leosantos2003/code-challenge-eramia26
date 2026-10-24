"""Adaptadores que expõem densidades e detectores de anomalia como classificadores.

Os componentes deste módulo seguem a interface fit/predict_proba para
participarem da mesma validação OOF dos classificadores supervisionados.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity
from sklearn.utils.validation import check_array, check_is_fitted


def as_matrix(features: object) -> np.ndarray:
    """Converte a saída densa do pré-processamento em matriz numérica validada."""
    return check_array(features, accept_sparse=False, dtype=np.float64)


class ClassConditionalDensityClassifier(ClassifierMixin, BaseEstimator):
    """Classificador Bayesiano com uma densidade estimada por classe."""

    def __init__(
        self,
        *,
        density: Literal["kde", "gaussian_mixture"],
        bandwidth: float = 0.8,
        kernel: str = "gaussian",
        n_components: int = 3,
        covariance_type: str = "diag",
        reg_covar: float = 1e-4,
        n_init: int = 2,
        max_iter: int = 200,
        random_state: int | None = None,
    ) -> None:
        self.density = density
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def _new_density(self, sample_count: int) -> KernelDensity | GaussianMixture:
        if self.density == "kde":
            return KernelDensity(bandwidth=self.bandwidth, kernel=self.kernel)
        if self.density == "gaussian_mixture":
            return GaussianMixture(
                n_components=min(self.n_components, sample_count),
                covariance_type=self.covariance_type,
                reg_covar=self.reg_covar,
                max_iter=self.max_iter,
                n_init=self.n_init,
                random_state=self.random_state,
            )
        raise ValueError(f"Densidade desconhecida: {self.density!r}.")

    def fit(self, features: object, target: object) -> "ClassConditionalDensityClassifier":
        matrix = as_matrix(features)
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
        matrix = as_matrix(features)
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

    O detector (qualquer estimador com ``score_samples``) é clonado e ajustado
    somente nos sobreviventes (classe 0). Uma regressão logística de uma
    variável converte o escore de anomalia em probabilidade de óbito; essa
    calibração ocorre somente dentro do fold de treinamento.
    """

    def __init__(
        self,
        *,
        detector: BaseEstimator,
        normal_label: int = 0,
        calibration_C: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.detector = detector
        self.normal_label = normal_label
        self.calibration_C = calibration_C
        self.random_state = random_state

    def _anomaly_score(self, matrix: np.ndarray) -> np.ndarray:
        # score_samples alto significa observação normal; inverter torna alto =
        # mais anômalo, que é a direção esperada para a probabilidade de óbito.
        return -np.asarray(self.detector_.score_samples(matrix), dtype=float)

    def fit(self, features: object, target: object) -> "AnomalyScoreClassifier":
        matrix = as_matrix(features)
        y = np.asarray(target)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2 or self.normal_label not in self.classes_:
            raise ValueError("AnomalyScoreClassifier requer classes binárias incluindo a classe normal 0.")
        self.anomaly_label_ = next(label for label in self.classes_ if label != self.normal_label)
        normal_rows = matrix[y == self.normal_label]
        if len(normal_rows) < 2:
            raise ValueError("São necessárias ao menos duas observações normais para detectar anomalias.")

        self.detector_ = clone(self.detector).fit(normal_rows)
        scores = self._anomaly_score(matrix).reshape(-1, 1)
        is_anomaly = (y == self.anomaly_label_).astype(int)
        self.calibrator_ = LogisticRegression(
            C=self.calibration_C, max_iter=2_000, random_state=self.random_state
        ).fit(scores, is_anomaly)
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, features: object) -> np.ndarray:
        check_is_fitted(self, ("detector_", "calibrator_", "anomaly_label_"))
        score = self._anomaly_score(as_matrix(features)).reshape(-1, 1)
        anomaly_probability = self.calibrator_.predict_proba(score)[:, 1]
        probability = np.empty((len(score), 2), dtype=float)
        anomaly_index = int(np.flatnonzero(self.classes_ == self.anomaly_label_)[0])
        probability[:, anomaly_index] = anomaly_probability
        probability[:, 1 - anomaly_index] = 1.0 - anomaly_probability
        return probability

    def predict(self, features: object) -> np.ndarray:
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


class RankerAsClassifier(ClassifierMixin, BaseEstimator):
    """Treina um ranqueador com todos os pacientes num único grupo e expõe probabilidades.

    Com uma perda par a par (``rank:pairwise`` no XGBoost), o modelo otimiza a
    ordenação entre óbitos e curas, que é exatamente o que a AUC mede. Os escores
    não são probabilidades calibradas; ``predict_proba`` aplica a sigmoide, o que
    preserva a ordem (AUC, limiar e formato da submissão não mudam).
    """

    def __init__(self, ranker: BaseEstimator | None = None):
        self.ranker = ranker

    def fit(self, features: object, y: object) -> "RankerAsClassifier":
        target = np.asarray(y)
        self.classes_ = np.unique(target)
        if len(self.classes_) != 2:
            raise ValueError("RankerAsClassifier requer exatamente duas classes.")
        relevance = (target == self.classes_[1]).astype(int)
        self.ranker_ = clone(self.ranker).fit(features, relevance, qid=np.zeros(len(relevance), dtype=int))
        self.n_features_in_ = getattr(self.ranker_, "n_features_in_", None)
        return self

    def predict_proba(self, features: object) -> np.ndarray:
        check_is_fitted(self, "ranker_")
        score = np.asarray(self.ranker_.predict(features), dtype=float)
        positive = 1.0 / (1.0 + np.exp(-np.clip(score, -50, 50)))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: object) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(features), axis=1)]
