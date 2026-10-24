"""Escore de risco clínico com pontos inteiros (FasterRisk; Liu et al., NeurIPS 2022).

Aprende uma tabela de pontos como as usadas em UTI (SOFA, APACHE): no máximo ``k``
atributos binários, cada um valendo um número inteiro de pontos entre ``-max_points``
e ``max_points``; a soma dos pontos vira probabilidade por uma função logística. O
FasterRisk busca esparsidade e arredondamento juntos (busca em feixe, conjunto
diverso de soluções e busca em raio), em vez de arredondar uma logística comum.

Os atributos são binarizados aqui: as 23 colunas 0/1 como estão, limiares
cumulativos de idade (≤1, ≥40, ≥50, ≥60, ≥70, ≥80, ≥90), regiões (Sudeste como
referência) e raça/cor (branca como referência). ``score_card()`` devolve a tabela
de pontos do modelo ajustado.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from src.age_features import AGE_COLUMN
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.models._common import missing_dependency
from src.uf_features import UF_COLUMN, UF_REGION

if TYPE_CHECKING:
    import optuna

RACE_COLUMN = "sociodemografico5"
AGE_THRESHOLDS = (40, 50, 60, 70, 80, 90)
REGIONS = ("Norte", "Nordeste", "Centro-Oeste", "Sul")  # Sudeste é a referência
RACES = {2: "preta", 3: "amarela", 4: "parda", 5: "indigena"}  # branca é a referência


def _patch_fasterrisk_for_numpy2() -> None:
    """Corrige o único ponto do FasterRisk 0.1.10 incompatível com numpy 2.

    ``starRaySearchModel.star_ray_search_scale_and_round`` usa ``ndarray.tostring()``,
    removido no numpy 2, só para usar a máscara de suporte como chave de um ``set``;
    ``tobytes()`` devolve os mesmos bytes. O corpo abaixo é o do FasterRisk (licença
    BSD-3, Jiachang Liu et al.) com essa única troca. Só é aplicado se necessário.
    """
    if hasattr(np.ndarray, "tostring"):
        return
    from fasterrisk import rounding
    from fasterrisk.utils import get_support_indices

    if getattr(rounding.starRaySearchModel, "_numpy2_patched", False):
        return

    def star_ray_search_scale_and_round(self, beta0_continuous, betas_continuous):
        pool_continuous = np.hstack((beta0_continuous.reshape(-1, 1), betas_continuous))
        pool_integer, multipliers, seen = [], [], set()
        support_mask = np.zeros((self.p,), dtype=bool)
        for i in range(len(pool_continuous)):
            multiplier, integer = self.line_search_scale_and_round(pool_continuous[i])
            support_mask[:] = False
            support_mask[get_support_indices(integer)] = True
            key = support_mask.tobytes()
            if key in seen:
                continue
            seen.add(key)
            multipliers.append(multiplier)
            pool_integer.append(integer)
        pool_integer = np.vstack(pool_integer)
        return np.array(multipliers), pool_integer[:, 0], pool_integer[:, 1:]

    rounding.starRaySearchModel.star_ray_search_scale_and_round = star_ray_search_scale_and_round
    rounding.starRaySearchModel._numpy2_patched = True


class RiskScoreModel(ClassifierMixin, BaseEstimator):
    """Escore de pontos inteiros sobre atributos binarizados (FasterRisk)."""

    def __init__(
        self,
        binary_columns: list[str] | None = None,
        k: int = 10,
        max_points: int = 5,
        parent_size: int = 10,
        model_index: int = 0,
        select_top_m: int = 50,
        num_ray_search: int = 20,
    ):
        self.binary_columns = binary_columns
        self.k = k
        self.max_points = max_points
        self.parent_size = parent_size
        self.model_index = model_index
        self.select_top_m = select_top_m
        self.num_ray_search = num_ray_search

    def _binarize(self, features: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame(features)
        out = pd.DataFrame(index=frame.index)
        for column in self.binary_columns or []:
            out[column] = (pd.to_numeric(frame[column], errors="coerce").fillna(0) > 0).astype(float)
        age = pd.to_numeric(frame[AGE_COLUMN], errors="coerce")
        age = age.fillna(self.age_median_ if hasattr(self, "age_median_") else age.median())
        out["idade<=1"] = (age <= 1).astype(float)
        for limit in AGE_THRESHOLDS:
            out[f"idade>={limit}"] = (age >= limit).astype(float)
        region = pd.to_numeric(frame[UF_COLUMN], errors="coerce").map(UF_REGION)
        for name in REGIONS:
            out[f"regiao_{name}"] = (region == name).astype(float)
        race = pd.to_numeric(frame[RACE_COLUMN], errors="coerce")
        for code, name in RACES.items():
            out[f"raca_{name}"] = (race == code).astype(float)
        return out

    def fit(self, features: pd.DataFrame, y: Any) -> "RiskScoreModel":
        try:
            from fasterrisk.fasterrisk import RiskScoreClassifier, RiskScoreOptimizer
        except ImportError as error:
            raise missing_dependency("fasterrisk", "risk_score") from error
        _patch_fasterrisk_for_numpy2()
        target = np.asarray(y)
        self.classes_ = np.unique(target)
        if len(self.classes_) != 2:
            raise ValueError("RiskScoreModel requer exatamente duas classes.")
        self.age_median_ = float(pd.to_numeric(pd.DataFrame(features)[AGE_COLUMN], errors="coerce").median())
        binary = self._binarize(features)
        self.feature_names_ = list(binary.columns)
        signed = np.where(target == self.classes_[1], 1, -1)
        optimizer = RiskScoreOptimizer(
            X=binary.to_numpy(), y=signed, k=self.k, lb=-self.max_points, ub=self.max_points,
            parent_size=self.parent_size,
            select_top_m=self.select_top_m,
            num_ray_search=self.num_ray_search,
        )
        optimizer.optimize()
        multipliers, intercepts, coefficients = optimizer.get_models()
        index = min(self.model_index, len(multipliers) - 1)
        self.multiplier_ = float(multipliers[index])
        self.intercept_ = float(intercepts[index])
        self.points_ = np.asarray(coefficients[index], dtype=float)
        self.classifier_ = RiskScoreClassifier(self.multiplier_, self.intercept_, self.points_)
        self.n_features_in_ = binary.shape[1]
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "classifier_")
        positive = np.asarray(self.classifier_.predict_prob(self._binarize(features).to_numpy()), dtype=float)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(features), axis=1)]

    def score_card(self) -> pd.DataFrame:
        """Atributos com pontos diferentes de zero.

        Probabilidade = 1 / (1 + exp(-(pontos + intercepto) / multiplicador)).
        """
        check_is_fitted(self, "classifier_")
        card = pd.DataFrame({"atributo": self.feature_names_, "pontos": self.points_.astype(int)})
        card = card[card.pontos != 0].sort_values("pontos", ascending=False).reset_index(drop=True)
        card.attrs.update(intercepto=self.intercept_, multiplicador=self.multiplier_)
        return card


def build_risk_score(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    k: int = 10,
    max_points: int = 5,
    parent_size: int = 10,
    select_top_m: int = 50,
    num_ray_search: int = 20,
) -> RiskScoreModel:
    """``k`` é o número máximo de itens no escore; ``random_state`` não é usado
    (o FasterRisk é determinístico)."""
    binary_columns = [column for column in spec.numeric_columns if column != AGE_COLUMN]
    return RiskScoreModel(
        binary_columns=binary_columns,
        k=k,
        max_points=max_points,
        parent_size=parent_size,
        select_top_m=select_top_m,
        num_ray_search=num_ray_search,
    )


def suggest_risk_score_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "k": trial.suggest_int("k", 4, 20),
        "max_points": trial.suggest_int("max_points", 3, 10),
        "parent_size": trial.suggest_int("parent_size", 5, 30),
        "select_top_m": trial.suggest_int("select_top_m", 10, 100, log=True),
        "num_ray_search": trial.suggest_int("num_ray_search", 10, 40),
    }
