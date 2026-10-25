"""Combinações das probabilidades de vários modelos (ensembles de segundo nível).

Cada combinador recebe a matriz ``P`` (linhas × modelos) de probabilidades e,
quando tem parâmetros, aprende-os com ``fit(P, y)``. Na avaliação
(``scripts/ensemble.py``), ``P`` são as probabilidades OOF dos modelos de base e
o combinador é validado por uma segunda validação cruzada sobre essas linhas: os
pesos, a escolha dos modelos e o meta-modelo nunca veem as linhas em que são
avaliados. Para o teste, o combinador é ajustado em todas as linhas OOF e
aplicado às probabilidades dos modelos finais.

``TopK`` escolhe, dentro do treino de cada fold, os ``k`` modelos de maior AUC e
entrega só eles ao combinador.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from scipy.stats import norm, rankdata
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

EPS = 1e-6


def _clip(P: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(P, dtype=float), EPS, 1 - EPS)


def _ranks(P: np.ndarray) -> np.ndarray:
    """Posto de cada coluna em [0, 1]; no teste, usa a distribuição do próprio teste."""
    return (np.apply_along_axis(rankdata, 0, P) - 0.5) / len(P)


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    """AUC pela estatística de Mann–Whitney (igual à do scikit-learn, bem mais rápida)."""
    y = np.asarray(y)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return float(roc_auc_score(y, score))
    ranks = rankdata(score)
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


class Combiner(BaseEstimator):
    """Combinador sem parâmetros: ``fit`` não faz nada."""

    def fit(self, P: np.ndarray, y: np.ndarray) -> "Combiner":
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class Rule(Combiner):
    """Regra fixa aplicada linha a linha."""

    def __init__(self, rule: str = "mean"):
        self.rule = rule

    def predict(self, P: np.ndarray) -> np.ndarray:
        P = _clip(P)
        m = P.shape[1]
        rule = self.rule
        if rule == "mean":
            return P.mean(axis=1)
        if rule == "logit_mean":
            return expit(logit(P).mean(axis=1))
        if rule == "geometric":
            return np.exp(np.log(P).mean(axis=1))
        if rule == "harmonic":
            return m / (1 / P).sum(axis=1)
        if rule == "median":
            return np.median(P, axis=1)
        if rule == "max":
            return P.max(axis=1)
        if rule == "min":
            return P.min(axis=1)
        if rule == "product":
            return np.exp(np.log(P).sum(axis=1))
        if rule == "prob_or":
            return 1 - np.exp(np.log1p(-P).sum(axis=1))
        if rule == "rank_mean":
            return _ranks(P).mean(axis=1)
        if rule == "gaussian_rank_mean":
            return norm.cdf(norm.ppf(_ranks(P)).mean(axis=1))
        if rule == "einstein_product":
            out = P[:, 0]
            for column in P[:, 1:].T:
                out = out * column / (2 - (out + column - out * column))
            return out
        if rule == "einstein_sum":
            out = P[:, 0]
            for column in P[:, 1:].T:
                out = (out + column) / (1 + out * column)
            return out
        if rule == "lukasiewicz_tnorm":
            return np.maximum(0.0, P.sum(axis=1) - (m - 1))
        if rule == "lukasiewicz_tconorm":
            return np.minimum(1.0, P.sum(axis=1))
        if rule in {"confidence_mean", "confidence_logit", "entropy_mean", "entropy_logit"}:
            if rule.startswith("confidence"):
                weight = np.abs(P - 0.5) + EPS
            else:
                entropy = -(P * np.log2(P) + (1 - P) * np.log2(1 - P))
                weight = 1 - entropy + EPS
            weight = weight / weight.sum(axis=1, keepdims=True)
            if rule.endswith("logit"):
                return expit((weight * logit(P)).sum(axis=1))
            return (weight * P).sum(axis=1)
        raise ValueError(f"Regra desconhecida: {rule!r}")


class NaiveBayesFusion(Combiner):
    """Evidências independentes: soma dos log-odds menos (m − 1) vezes o log-odds da prevalência."""

    def fit(self, P: np.ndarray, y: np.ndarray) -> "NaiveBayesFusion":
        self.prior_logit_ = float(logit(np.clip(np.mean(y), EPS, 1 - EPS)))
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        return expit(logit(_clip(P)).sum(axis=1) - (P.shape[1] - 1) * self.prior_logit_)


def _transform(P: np.ndarray, space: str) -> np.ndarray:
    P = _clip(P)
    if space == "prob":
        return P
    if space == "logit":
        return logit(P)
    if space == "log":
        return np.log(P)
    if space == "rank":
        return _ranks(P)
    raise ValueError(f"Espaço desconhecido: {space!r}")


def _inverse(z: np.ndarray, space: str) -> np.ndarray:
    if space == "logit":
        return expit(z)
    if space == "log":
        return np.exp(z)
    return z


class Weighted(Combiner):
    """Média ponderada num espaço (prob, logit, log = geométrica, rank).

    ``weights``:
    - ``"logloss"``: pesos no simplex que minimizam a log-loss de uma calibração
      logística sobre a combinação (otimização suave, estável);
    - ``"auc_ratio"``: pesos proporcionais a AUC − 0,5;
    - ``"inverse_variance"``: Bates–Granger com variâncias dos erros (y − p);
    - ``"min_variance"``: Bates–Granger com a covariância completa dos erros,
      pesos negativos zerados.
    """

    def __init__(self, space: str = "logit", weights: str = "logloss"):
        self.space = space
        self.weights = weights

    def fit(self, P: np.ndarray, y: np.ndarray) -> "Weighted":
        Z = _transform(P, self.space)
        m = Z.shape[1]
        if self.weights == "auc_ratio":
            w = np.array([max(_auc(y, P[:, j]) - 0.5, EPS) for j in range(m)])
        elif self.weights in {"inverse_variance", "min_variance"}:
            errors = y[:, None] - _clip(P)
            if self.weights == "inverse_variance":
                w = 1 / errors.var(axis=0)
            else:
                cov = np.cov(errors, rowvar=False) + 1e-9 * np.eye(m)
                w = np.linalg.solve(cov, np.ones(m))
                w = np.clip(w, 0, None)
                if w.sum() == 0:
                    w = np.ones(m)
        elif self.weights == "logloss":

            def loss(theta: np.ndarray) -> float:
                w_ = softmax(theta[:m])
                z = Z @ w_ * theta[m] + theta[m + 1]
                return float(np.mean(np.logaddexp(0, z) - y * z))

            start = np.r_[np.zeros(m), 1.0, 0.0]
            w = softmax(minimize(loss, start, method="L-BFGS-B").x[:m])
        else:
            raise ValueError(f"Pesos desconhecidos: {self.weights!r}")
        self.weights_ = w / w.sum()
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        return _inverse(_transform(P, self.space) @ self.weights_, self.space)


class OWA(Combiner):
    """Ordered weighted averaging: pesos pela posição da probabilidade na linha.

    ``orness`` perto de 1 aproxima o máximo, perto de 0 o mínimo; 0,5 é a média. O
    valor é escolhido por AUC no treino entre ``grid`` (pesos exponenciais).
    """

    def __init__(self, grid: tuple[float, ...] = tuple(np.linspace(0.05, 0.95, 19))):
        self.grid = grid

    @staticmethod
    def _weights(m: int, orness: float) -> np.ndarray:
        if m == 1:
            return np.ones(1)
        position = np.arange(m) / (m - 1)  # 0 = maior probabilidade
        alpha = logit(np.clip(orness, EPS, 1 - EPS)) * 4
        w = np.exp(-alpha * position)
        return w / w.sum()

    def _combine(self, P: np.ndarray, orness: float) -> np.ndarray:
        ordered = -np.sort(-_clip(P), axis=1)
        return ordered @ self._weights(P.shape[1], orness)

    def fit(self, P: np.ndarray, y: np.ndarray) -> "OWA":
        scores = [_auc(y, self._combine(P, orness)) for orness in self.grid]
        self.orness_ = float(self.grid[int(np.argmax(scores))])
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        return self._combine(P, self.orness_)


class IsotonicMean(Combiner):
    """Recalibra cada modelo por regressão isotônica no treino e tira a média."""

    def fit(self, P: np.ndarray, y: np.ndarray) -> "IsotonicMean":
        self.calibrators_ = [
            IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(P[:, j], y)
            for j in range(P.shape[1])
        ]
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        calibrated = np.column_stack([c.predict(P[:, j]) for j, c in enumerate(self.calibrators_)])
        # Pequeno desempate pela média bruta: a isotônica cria muitos empates.
        return calibrated.mean(axis=1) + 1e-6 * _clip(P).mean(axis=1)


class Caruana(Combiner):
    """Seleção de ensemble de Caruana et al. (2004): adição gulosa com reposição.

    Começa pelos ``init`` melhores modelos e, a cada passo, acrescenta (com
    reposição) o modelo que mais aumenta a AUC da média, até ``iterations``
    passos; os pesos são as contagens. Com ``bags > 1``, repete a seleção em
    sorteios de ``bag_fraction`` dos modelos e soma as contagens (versão "bagged",
    menos sujeita a sobreajuste). ``space="rank"`` usa a média dos postos.
    ``allow_negative`` permite subtrair modelos (hill climbing ao estilo Kaggle).
    """

    def __init__(
        self,
        space: str = "prob",
        iterations: int = 40,
        init: int = 1,
        bags: int = 1,
        bag_fraction: float = 0.5,
        allow_negative: bool = False,
        random_state: int = 0,
    ):
        self.space = space
        self.iterations = iterations
        self.init = init
        self.bags = bags
        self.bag_fraction = bag_fraction
        self.allow_negative = allow_negative
        self.random_state = random_state

    def _select(self, Z: np.ndarray, y: np.ndarray, columns: np.ndarray) -> np.ndarray:
        m = Z.shape[1]
        counts = np.zeros(m)
        single = np.array([_auc(y, Z[:, j]) for j in columns])
        for j in columns[np.argsort(-single)[: self.init]]:
            counts[j] += 1
        total = Z @ counts
        best = _auc(y, total)
        steps = (1.0, -1.0) if self.allow_negative else (1.0,)
        for _ in range(self.iterations):
            candidate: tuple[float, int, float] | None = None
            for j in columns:
                for step in steps:
                    if step < 0 and counts[j] <= 0:
                        continue
                    score = _auc(y, total + step * Z[:, j])
                    if candidate is None or score > candidate[0]:
                        candidate = (score, j, step)
            if candidate is None or candidate[0] <= best:
                break
            best, j, step = candidate
            counts[j] += step
            total = total + step * Z[:, j]
        return counts

    def fit(self, P: np.ndarray, y: np.ndarray) -> "Caruana":
        Z = _transform(P, self.space)
        m = Z.shape[1]
        rng = np.random.default_rng(self.random_state)
        counts = np.zeros(m)
        for bag in range(self.bags):
            if self.bags == 1:
                columns = np.arange(m)
            else:
                size = max(1, int(round(self.bag_fraction * m)))
                columns = np.sort(rng.choice(m, size=size, replace=False))
            counts += self._select(Z, y, columns)
        if counts.sum() <= 0:
            counts = np.ones(m)
        self.weights_ = counts / counts.sum()
        # Com pesos negativos a soma sai de [0, 1]: padroniza com a escala do treino.
        z = Z @ self.weights_
        self.center_, self.scale_ = float(z.mean()), float(z.std() + EPS)
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        z = _transform(P, self.space) @ self.weights_
        if (self.weights_ < 0).any():
            return expit((z - self.center_) / self.scale_)
        return _inverse(z, self.space)


class Stacking(Combiner):
    """Meta-modelo sobre as probabilidades (ou log-odds) dos modelos de base."""

    def __init__(self, estimator: Any = None, space: str = "logit"):
        self.estimator = estimator
        self.space = space

    def fit(self, P: np.ndarray, y: np.ndarray) -> "Stacking":
        self.estimator_ = clone(self.estimator).fit(_transform(P, self.space), y)
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        return self.estimator_.predict_proba(_transform(P, self.space))[:, 1]


class NonNegativeLogistic(BaseEstimator):
    """Logística com coeficientes não negativos (stacking restrito)."""

    def __init__(self, alpha: float = 1e-3):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NonNegativeLogistic":
        m = X.shape[1]

        def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
            z = X @ theta[:m] + theta[m]
            p = expit(z)
            value = np.mean(np.logaddexp(0, z) - y * z) + self.alpha * theta[:m] @ theta[:m]
            gradient = np.r_[X.T @ (p - y) / len(y) + 2 * self.alpha * theta[:m], np.mean(p - y)]
            return float(value), gradient

        bounds = [(0, None)] * m + [(None, None)]
        theta = minimize(loss, np.r_[np.full(m, 1 / m), 0.0], jac=True, bounds=bounds, method="L-BFGS-B").x
        self.coef_, self.intercept_ = theta[:m], theta[m]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = expit(X @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p, p])


class Diverse(Combiner):
    """Escolhe modelos pouco correlacionados e tira a média dos log-odds.

    Percorre os modelos por AUC no treino e pula os que têm correlação de postos
    (Spearman) acima de ``max_corr`` com algum já escolhido: quase-duplicatas
    (TabPFN e TabPFN ajustado, Random Forest e a versão com encolhimento) entram
    uma vez só. ``space`` é ``"logit"`` ou ``"rank"``.
    """

    def __init__(self, max_corr: float = 0.98, space: str = "logit"):
        self.max_corr = max_corr
        self.space = space

    def fit(self, P: np.ndarray, y: np.ndarray) -> "Diverse":
        order = np.argsort([-_auc(y, P[:, j]) for j in range(P.shape[1])])
        ranks = _ranks(P)
        corr = np.corrcoef(ranks, rowvar=False)
        chosen: list[int] = []
        for j in order:
            if all(corr[j, i] <= self.max_corr for i in chosen):
                chosen.append(int(j))
        self.chosen_ = np.array(sorted(chosen))
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        Z = _transform(P[:, self.chosen_], self.space).mean(axis=1)
        return expit(Z) if self.space == "logit" else Z


class TopK(Combiner):
    """Escolhe no treino os ``k`` modelos de maior AUC e aplica ``combiner`` a eles."""

    def __init__(self, combiner: Combiner, k: int | None = None):
        self.combiner = combiner
        self.k = k

    def fit(self, P: np.ndarray, y: np.ndarray) -> "TopK":
        scores = np.array([_auc(y, P[:, j]) for j in range(P.shape[1])])
        order = np.argsort(-scores)
        k = len(order) if self.k is None else min(self.k, len(order))
        self.columns_ = np.sort(order[:k])
        self.combiner_ = clone(self.combiner).fit(P[:, self.columns_], y)
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        return self.combiner_.predict(P[:, self.columns_])


def combiner_catalog(random_state: int = 0) -> dict[str, Callable[[], Combiner]]:
    """Todos os combinadores avaliados, por nome."""
    rules = [
        "mean", "logit_mean", "geometric", "harmonic", "median", "max", "min", "product",
        "prob_or", "rank_mean", "gaussian_rank_mean", "einstein_product", "einstein_sum",
        "lukasiewicz_tnorm", "lukasiewicz_tconorm", "confidence_mean", "confidence_logit",
        "entropy_mean", "entropy_logit",
    ]  # fmt: skip
    catalog: dict[str, Callable[[], Combiner]] = {f"rule:{rule}": (lambda r=rule: Rule(r)) for rule in rules}
    catalog["naive_bayes_fusion"] = NaiveBayesFusion
    for space in ("prob", "logit", "log", "rank"):
        catalog[f"weighted_logloss:{space}"] = lambda s=space: Weighted(s, "logloss")
    for scheme in ("auc_ratio", "inverse_variance", "min_variance"):
        for space in ("prob", "logit"):
            catalog[f"weighted_{scheme}:{space}"] = lambda s=space, w=scheme: Weighted(s, w)
    for max_corr in (0.97, 0.975, 0.98, 0.985, 0.99):
        for space in ("logit", "rank"):
            catalog[f"diverse_{max_corr}:{space}"] = lambda c=max_corr, s=space: Diverse(c, s)
    catalog["owa"] = OWA
    catalog["isotonic_mean"] = IsotonicMean
    for space in ("prob", "rank", "logit"):
        catalog[f"caruana:{space}"] = lambda s=space: Caruana(s, random_state=random_state)
        catalog[f"caruana_bagged:{space}"] = lambda s=space: Caruana(
            s, bags=20, init=1, random_state=random_state
        )
    catalog["hill_climb_negative:rank"] = lambda: Caruana("rank", allow_negative=True, random_state=random_state)
    catalog["stack_logistic:logit"] = lambda: Stacking(LogisticRegression(C=1.0, max_iter=2_000), "logit")
    catalog["stack_logistic:rank"] = lambda: Stacking(LogisticRegression(C=1.0, max_iter=2_000), "rank")
    catalog["stack_logistic_l1:logit"] = lambda: Stacking(
        LogisticRegression(C=0.05, l1_ratio=1.0, solver="saga", max_iter=5_000), "logit"
    )
    catalog["stack_nonneg_logistic:logit"] = lambda: Stacking(NonNegativeLogistic(), "logit")
    catalog["stack_gaussian_nb:logit"] = lambda: Stacking(GaussianNB(), "logit")
    catalog["stack_knn25:rank"] = lambda: Stacking(KNeighborsClassifier(25), "rank")
    catalog["stack_random_forest:prob"] = lambda: Stacking(
        RandomForestClassifier(500, min_samples_leaf=20, n_jobs=-1, random_state=random_state), "prob"
    )
    catalog["stack_hist_gb:prob"] = lambda: Stacking(
        HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=300, max_depth=3, min_samples_leaf=40, random_state=random_state
        ),
        "prob",
    )
    try:
        from lightgbm import LGBMClassifier

        catalog["stack_lightgbm:prob"] = lambda: Stacking(
            LGBMClassifier(
                n_estimators=300, learning_rate=0.02, num_leaves=7, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                random_state=random_state,
            ),
            "prob",
        )  # fmt: skip
    except ImportError:
        pass
    return catalog
