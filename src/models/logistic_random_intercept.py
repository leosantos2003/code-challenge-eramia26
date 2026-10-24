"""Regressão logística com intercepto aleatório por UF (agrupamento parcial).

Num modelo misto, cada UF tem um intercepto próprio com prior gaussiano em torno
de zero: UFs com poucos pacientes ficam perto da média geral, UFs grandes se
afastam conforme os dados. A estimativa MAP desse modelo equivale a uma logística
com penalidade L2 em que as dummies da UF têm penalidade própria. Aqui isso é feito
multiplicando o bloco one-hot da UF por ``state_scale`` antes de uma logística L2
com parâmetro ``C``: a variância do intercepto aleatório é proporcional a
``C * state_scale**2``. Com ``state_scale`` pequeno, as UFs são quase ignoradas;
com ``state_scale`` grande, cada UF fica com o próprio intercepto.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.age_features import AGE_FEATURES, AgeFeatureAdder, spec_with_age_feature
from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.preprocessing import ScaleColumns

if TYPE_CHECKING:
    import optuna

STATE_COLUMN = "sociodemografico4"


def _one_hot(scale: float | None = None) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    if scale is not None:
        steps.append(("scale", ScaleColumns(scale)))
    return Pipeline(steps)


def build_logistic_random_intercept(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    C: float = 0.7,
    state_scale: float = 0.5,
    age_feature: str = "none",
    max_iter: int = 2_000,
) -> Pipeline:
    """``state_scale`` controla o quanto cada UF pode se afastar da média geral."""
    steps: list[tuple[str, Any]] = []
    if age_feature != "none":
        steps.append(("age_features", AgeFeatureAdder(age_feature)))
        spec = spec_with_age_feature(spec, age_feature)
    others = [column for column in spec.categorical_columns if column != STATE_COLUMN]
    transformers: list[tuple[str, Any, list[str]]] = [
        (
            "numeric",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
            spec.numeric_columns,
        ),
        ("state", _one_hot(state_scale), [STATE_COLUMN]),
    ]
    if others:
        transformers.append(("categorical", _one_hot(), others))
    preprocess = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
    estimator = LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)
    return Pipeline([*steps, ("preprocess", preprocess), ("model", estimator)])


def suggest_logistic_random_intercept_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "state_scale": trial.suggest_float("state_scale", 0.02, 5.0, log=True),
        "age_feature": trial.suggest_categorical("age_feature", list(AGE_FEATURES)),
    }
