"""Atributos derivados da UF (``sociodemografico4``), opcionais por modelo.

O enunciado não nomeia as UFs. Os códigos 1–27 foram inferidos na EDA como as
siglas em ordem alfabética (1 AC, 2 AL, 3 AM, 4 AP, … 26 SP, 27 TO); se essa
inferência estiver errada, os valores abaixo ficam associados às UFs erradas.

Cada atributo é uma função fixa do código, então não traz informação nova para
o modelo: só muda como ele agrupa UFs semelhantes (numa divisão de árvore, numa
distância ou num coeficiente regularizado). Numa validação cruzada repetida, o
ganho foi de cerca de 0,001–0,002 de AUC para Hist. Gradient Boosting e
LightGBM; por isso a escolha é um hiperparâmetro de cada modelo (``uf_feature``),
decidido no ajuste, com ``"none"`` como padrão. No Optuna, região e expectativa
de vida são dois liga/desliga independentes (``uf_regiao`` e
``uf_expectativa_vida``), então o ajuste também pode usar as duas juntas.

Fontes:
- Região: divisão regional do IBGE.
- Expectativa de vida ao nascer, ambos os sexos, 2022: estimativas do IBGE,
  conforme https://en.wikipedia.org/wiki/List_of_Brazilian_states_by_life_expectancy
"""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from typing import TYPE_CHECKING

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data import FeatureSpec

if TYPE_CHECKING:
    import optuna

UF_COLUMN = "sociodemografico4"
REGION_COLUMN = "regiao_uf"
LIFE_EXPECTANCY_COLUMN = "expectativa_vida_uf"
# Combinações de comorbidades (parte "comorbidades"). Pelo formulário de notificação
# de dengue do SINAN, identificado por ligação de registros com 99–100% de
# concordância: comorbidade1 hematológica, 2 autoimune, 3 doença ácido-péptica,
# 4 hepatopatia, 5 hipertensão, 6 diabetes, 7 doença renal crônica. O SINAN só foi
# usado para nomear as colunas; nenhum dado dele entra no modelo.
COMORBIDITY_COLUMNS = {
    "comorb_metabolico": ("comorbidade5", "comorbidade6", "comorbidade7"),  # soma
    "comorb_cardiorrenal": ("comorbidade5", "comorbidade7"),  # as duas
    "comorb_imuno_hemato": ("comorbidade1", "comorbidade2"),  # alguma
    "comorb_hepato_gastro": ("comorbidade3", "comorbidade4"),  # alguma
}
UF_PARTS = ("regiao", "expectativa_vida", "comorbidades")
# Combinações aceitas por ``uf_feature``; partes juntas são separadas por "+", na
# ordem de ``UF_PARTS``. O nome ficou ``uf_feature`` por histórico: é o gancho de
# atributos derivados que já chega a todos os modelos.
UF_FEATURES = ("none",) + tuple(
    "+".join(parts) for size in range(1, len(UF_PARTS) + 1) for parts in combinations(UF_PARTS, size)
)

UF_REGION = {
    **dict.fromkeys([1, 3, 4, 14, 21, 22, 27], "Norte"),
    **dict.fromkeys([2, 5, 6, 10, 15, 16, 17, 20, 25], "Nordeste"),
    **dict.fromkeys([7, 9, 12, 13], "Centro-Oeste"),
    **dict.fromkeys([8, 11, 19, 26], "Sudeste"),
    **dict.fromkeys([18, 23, 24], "Sul"),
}

UF_LIFE_EXPECTANCY_2022 = {
    1: 77.49, 2: 75.40, 3: 75.18, 4: 77.16, 5: 76.75, 6: 76.87, 7: 81.11,
    8: 81.63, 9: 76.97, 10: 74.11, 11: 80.42, 12: 78.80, 13: 77.62, 14: 75.21,
    15: 76.78, 16: 77.62, 17: 74.00, 18: 80.53, 19: 79.45, 20: 79.17, 21: 74.50,
    22: 75.28, 23: 81.00, 24: 82.51, 25: 75.90, 26: 81.26, 27: 76.81,
}


def uf_parts(uf_feature: str) -> tuple[str, ...]:
    """Atributos ativos em ``uf_feature`` (``"none"`` não ativa nenhum)."""
    if uf_feature not in UF_FEATURES:
        raise ValueError(f"uf_feature deve ser um de {UF_FEATURES}, não {uf_feature!r}.")
    return () if uf_feature == "none" else tuple(uf_feature.split("+"))


def uf_feature_from_flags(regiao: bool, expectativa_vida: bool, comorbidades: bool = False) -> str:
    """Combina as escolhas independentes no valor de ``uf_feature``."""
    parts = [name for name, active in zip(UF_PARTS, (regiao, expectativa_vida, comorbidades)) if active]
    return "+".join(parts) if parts else "none"


def suggest_uf_feature(trial: optuna.Trial) -> str:
    """Cada atributo derivado é um liga/desliga próprio no Optuna, e podem vir juntos.

    Estudos antigos, sem ``comorbidades``, continuam válidos: o Optuna trata o
    parâmetro novo como ausente nesses trials, equivalente a desligado.
    """
    return uf_feature_from_flags(
        trial.suggest_categorical("uf_regiao", [False, True]),
        trial.suggest_categorical("uf_expectativa_vida", [False, True]),
        trial.suggest_categorical("comorbidades", [False, True]),
    )


def spec_with_uf_feature(spec: FeatureSpec, uf_feature: str) -> FeatureSpec:
    """Inclui as colunas derivadas na especificação usada pelo pré-processamento."""
    parts = uf_parts(uf_feature)
    if "regiao" in parts:
        spec = replace(spec, categorical_columns=[*spec.categorical_columns, REGION_COLUMN])
    if "expectativa_vida" in parts:
        spec = replace(spec, numeric_columns=[*spec.numeric_columns, LIFE_EXPECTANCY_COLUMN])
    if "comorbidades" in parts:
        spec = replace(spec, numeric_columns=[*spec.numeric_columns, *COMORBIDITY_COLUMNS])
    return spec


class UFFeatureAdder(BaseEstimator, TransformerMixin):
    """Acrescenta ao DataFrame as colunas derivadas (UF e combinações de comorbidades).

    Códigos desconhecidos (por exemplo, uma UF ausente do treino) viram ausentes
    e são imputados pelo pré-processamento seguinte, em vez de interromper a predição.
    """

    def __init__(self, uf_feature: str = "none", uf_column: str = UF_COLUMN):
        self.uf_feature = uf_feature
        self.uf_column = uf_column

    def fit(self, features: pd.DataFrame, y: object = None) -> "UFFeatureAdder":
        uf_parts(self.uf_feature)
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame(features).copy()
        codes = pd.to_numeric(frame[self.uf_column], errors="coerce")
        parts = uf_parts(self.uf_feature)
        if "regiao" in parts:
            frame[REGION_COLUMN] = codes.map(UF_REGION)
        if "expectativa_vida" in parts:
            frame[LIFE_EXPECTANCY_COLUMN] = codes.map(UF_LIFE_EXPECTANCY_2022)
        if "comorbidades" in parts:
            for name, sources in COMORBIDITY_COLUMNS.items():
                values = frame[list(sources)].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
                if name == "comorb_metabolico":
                    frame[name] = values.sum(axis=1)
                elif name == "comorb_cardiorrenal":
                    frame[name] = values.min(axis=1)
                else:
                    frame[name] = values.max(axis=1)
        return frame
