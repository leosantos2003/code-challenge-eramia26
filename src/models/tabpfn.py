"""TabPFN: modelo fundacional tabular pré-treinado (aprendizado em contexto).

``model_version="v3.5"`` (padrão) usa o TabPFN-3.5: em validação cruzada de 5
folds ficou 0,0019 acima do TabPFN-2 (melhor nos 5 folds), empatando com o
XGBoost. Os pesos têm licença não comercial (permite pesquisa acadêmica e
benchmarking) e exigem aceitar a licença uma vez: no Windows o login pelo
navegador falha, então use a chave de API em ``TABPFN_TOKEN`` (ver
documentation.md). Atribuição exigida: "The TABPFN-3.5 Model is licensed by
Prior Labs GmbH under the TABPFN-3.5 Non-Commercial License." Sem licença, use
``model_version="v2"`` (Apache 2.0 com atribuição, sem login).

Usa a GPU quando disponível; em CPU é lento acima de alguns milhares de linhas.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.models._common import missing_dependency
from src.preprocessing import NumericMatrixPreprocessor
from src.uf_features import UF_FEATURES, UFFeatureAdder, spec_with_uf_feature

if TYPE_CHECKING:
    import optuna

TABPFN_VERSIONS = ("v2", "v2.5", "v2.6", "v3", "v3.5", "v3.5-fast")


def build_tabpfn(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    model_version: str = "v3.5",
    n_estimators: int = 8,
    softmax_temperature: float = 0.9,
    average_before_softmax: bool = False,
    device: str = "auto",
    uf_feature: str = "none",
) -> Pipeline:
    """``n_estimators`` é o número de visões (permutações e transformações) combinadas.

    ``ignore_pretraining_limits`` libera o limite de linhas em CPU; os dados (6.332
    linhas, 26 atributos) estão dentro do que o TabPFN viu no pré-treino.
    """
    try:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
    except ImportError as error:
        raise missing_dependency("tabpfn", "tabpfn") from error
    if model_version not in TABPFN_VERSIONS:
        raise ValueError(f"model_version deve ser um de {TABPFN_VERSIONS}, não {model_version!r}.")
    steps: list[tuple[str, Any]] = []
    if uf_feature != "none":
        steps.append(("uf_features", UFFeatureAdder(uf_feature)))
        spec = spec_with_uf_feature(spec, uf_feature)
    first = len(spec.numeric_columns)
    estimator = TabPFNClassifier.create_default_for_version(
        ModelVersion(model_version),
        n_estimators=n_estimators,
        softmax_temperature=softmax_temperature,
        average_before_softmax=average_before_softmax,
        categorical_features_indices=list(range(first, first + len(spec.categorical_columns))),
        ignore_pretraining_limits=True,
        device=device,
        random_state=random_state,
    )
    steps += [("preprocess", NumericMatrixPreprocessor(spec)), ("model", estimator)]
    return Pipeline(steps)


def suggest_tabpfn_params(trial: optuna.Trial) -> dict[str, Any]:
    """Pré-treinado: poucos ajustes, ligados à combinação das visões."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 2, 32, log=True),
        "softmax_temperature": trial.suggest_float("softmax_temperature", 0.5, 1.2),
        "average_before_softmax": trial.suggest_categorical("average_before_softmax", [True, False]),
        "uf_feature": trial.suggest_categorical("uf_feature", list(UF_FEATURES)),
    }
