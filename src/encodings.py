"""Codificação das nominais e opções de atributos ajustadas junto com cada modelo.

A codificação das nominais (``sociodemografico4``, ``sociodemografico5`` e, se
escolhida, ``regiao_uf``) é um hiperparâmetro, como no ajuste do projeto de
fraude. Cada família de modelos só sorteia as codificações que fazem sentido
para ela:

- ``one_hot``: uma coluna 0/1 por categoria (padrão de todos os modelos);
- ``ordinal``: um inteiro arbitrário por categoria; só para árvores, que podem
  separar qualquer intervalo de códigos;
- ``target``: a proporção de óbitos da categoria, suavizada e calculada com
  validação cruzada interna (``TargetEncoder``), sem vazar o rótulo da própria linha;
- ``native``: códigos inteiros declarados como categóricos ao estimador, que
  ordena as categorias pelo gradiente a cada divisão (Hist. GB, LightGBM, XGBoost).

CatBoost e TabICL tratam as nominais nativamente e não usam estas opções.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.uf_features import UF_FEATURES

if TYPE_CHECKING:
    import optuna

CATEGORICAL_ENCODINGS = ("one_hot", "ordinal", "target", "native")
ONE_HOT_ONLY = ("one_hot",)
# Coeficientes, distâncias e densidades: códigos arbitrários não têm significado.
LINEAR_ENCODINGS = ("one_hot", "target")
TREE_ENCODINGS = ("one_hot", "ordinal", "target")
NATIVE_TREE_ENCODINGS = (*TREE_ENCODINGS, "native")


def check_encoding(categorical_encoding: str) -> None:
    if categorical_encoding not in CATEGORICAL_ENCODINGS:
        raise ValueError(
            f"categorical_encoding deve ser um de {CATEGORICAL_ENCODINGS}, "
            f"não {categorical_encoding!r}."
        )


def suggest_feature_params(
    trial: optuna.Trial, encodings: tuple[str, ...], age_features: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Atributos da UF e da idade e codificação das nominais.

    ``age_feature`` só é sorteado quando ``age_features`` é informado;
    ``target_smooth`` só quando a codificação sorteada é ``target``.
    """
    params: dict[str, Any] = {
        "uf_feature": trial.suggest_categorical("uf_feature", list(UF_FEATURES)),
        "categorical_encoding": trial.suggest_categorical("categorical_encoding", list(encodings)),
    }
    if age_features:
        params["age_feature"] = trial.suggest_categorical("age_feature", list(age_features))
    if params["categorical_encoding"] == "target":
        mode = trial.suggest_categorical("target_smooth_mode", ["auto", "fixed"])
        params["target_smooth"] = (
            "auto" if mode == "auto" else trial.suggest_float("target_smooth", 1e-2, 1e3, log=True)
        )
    return params
