"""Utilidades compartilhadas pelas fábricas de modelos."""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline

from src.age_features import AgeFeatureAdder, spec_with_age_feature
from src.data import FeatureSpec
from src.feature_weighting import FEATURE_WEIGHTINGS, CoefficientWeighter
from src.preprocessing import CatBoostPreprocessor, make_preprocessor
from src.uf_features import UFFeatureAdder, spec_with_uf_feature


def missing_dependency(package: str, model_name: str) -> ImportError:
    return ImportError(
        f"O modelo {model_name!r} exige o pacote {package!r}. "
        "Instale as dependências com: python -m pip install -r config/requirements.txt"
    )


def torch_device() -> str:
    """``"cuda"`` quando há GPU NVIDIA visível ao PyTorch; senão ``"cpu"``."""
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def tabular_pipeline(
    spec: FeatureSpec,
    estimator: Any,
    *,
    scale_numeric: bool,
    uf_feature: str = "none",
    age_feature: str = "none",
    categorical_encoding: str = "one_hot",
    target_smooth: float | str = "auto",
    feature_weighting: str = "none",
    weighting_C: float = 1.0,
) -> Pipeline:
    """Imputação, codificação das nominais e, se pedido, padronização antes do estimador.

    Com ``uf_feature`` ou ``age_feature`` diferentes de ``"none"``, passos
    iniciais acrescentam os atributos derivados da UF e da idade (ver
    ``src/uf_features.py`` e ``src/age_features.py``). As codificações estão
    descritas em ``src/encodings.py``; com ``"native"``, o estimador precisa
    receber as posições de ``native_categorical_positions``. Com
    ``feature_weighting="coef"``, as colunas pré-processadas são ponderadas por
    pesos aprendidos no treino (ver ``src/feature_weighting.py``).
    """
    steps: list[tuple[str, Any]] = []
    if uf_feature != "none":
        steps.append(("uf_features", UFFeatureAdder(uf_feature)))
        spec = spec_with_uf_feature(spec, uf_feature)
    if age_feature != "none":
        steps.append(("age_features", AgeFeatureAdder(age_feature)))
        spec = spec_with_age_feature(spec, age_feature)
    preprocessor = make_preprocessor(
        spec,
        scale_numeric=scale_numeric,
        categorical_encoding=categorical_encoding,
        target_smooth=target_smooth,
    )
    steps.append(("preprocess", preprocessor))
    if feature_weighting == "coef":
        steps.append(("weighting", CoefficientWeighter(C=weighting_C)))
    elif feature_weighting != "none":
        raise ValueError(
            f"feature_weighting deve ser um de {FEATURE_WEIGHTINGS}, não {feature_weighting!r}."
        )
    steps.append(("model", estimator))
    return Pipeline(steps)


def native_categorical_positions(spec: FeatureSpec, uf_feature: str) -> list[int]:
    """Posições das nominais na saída do pré-processamento com ``"native"``."""
    spec = spec_with_uf_feature(spec, uf_feature)
    first = len(spec.numeric_columns)
    return list(range(first, first + len(spec.categorical_columns)))


def native_categorical_pipeline(
    spec: FeatureSpec, estimator: Any, *, uf_feature: str = "none"
) -> Pipeline:
    """Mantém o DataFrame e as nominais como texto, para modelos com tratamento nativo."""
    steps: list[tuple[str, Any]] = []
    if uf_feature != "none":
        steps.append(("uf_features", UFFeatureAdder(uf_feature)))
        spec = spec_with_uf_feature(spec, uf_feature)
    steps += [("preprocess", CatBoostPreprocessor(spec)), ("model", estimator)]
    return Pipeline(steps)
