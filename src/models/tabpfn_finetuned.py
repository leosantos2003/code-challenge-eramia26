"""TabPFN com ajuste fino dos pesos pré-treinados nos dados de treino (``tabpfn.finetuning``).

O TabPFN comum não treina: recebe o treino como contexto e prediz. Aqui os pesos
pré-treinados são ajustados por algumas épocas (AdamW, taxa ``learning_rate``
pequena) com o próprio treino dividido em contexto e consulta, usando uma parte
(``validation_split_ratio``) para parada antecipada pela AUC. Em cada fold da
validação cruzada o ajuste fino usa só o treino daquele fold.

Pesos do TabPFN-3.5 por padrão (licença não comercial aceita com ``TABPFN_TOKEN``);
a cópia ajustada é uma "versão modificada" e deve ser declarada como tal na
atribuição. ``model_version="v2"`` usa os pesos Apache 2.0, sem login.

Nestes dados cada época é um único passo de gradiente. Com o padrão do pacote
(1e-5) os pesos não mudavam; em 5 folds com o TabPFN-2, 1e-4 empatou com o TabPFN
sem ajuste (+0,0003 ± 0,0009) e taxas maiores pioraram (5e-4: −0,0029, pior nos 5
folds). O ajuste fino fica disponível para o Optuna, mas não se espera ganho. Exige GPU na prática: em CPU cada ajuste leva muito mais tempo.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.models._common import missing_dependency, torch_device
from src.models.tabpfn import TABPFN_VERSIONS
from src.preprocessing import NumericMatrixPreprocessor
from src.uf_features import UF_FEATURES, UFFeatureAdder, spec_with_uf_feature

if TYPE_CHECKING:
    import optuna


def build_tabpfn_finetuned(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    model_version: str = "v3.5",
    epochs: int = 30,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    early_stopping_patience: int = 8,
    validation_split_ratio: float = 0.1,
    n_estimators_finetune: int = 2,
    n_estimators_final_inference: int = 8,
    uf_feature: str = "none",
) -> Pipeline:
    """``epochs`` é o máximo de épocas; a parada antecipada pela AUC de validação
    interna (``early_stopping_patience`` épocas sem melhora) costuma parar antes."""
    try:
        from tabpfn.constants import ModelVersion
        from tabpfn.finetuning import FinetunedTabPFNClassifier
    except ImportError as error:
        raise missing_dependency("tabpfn", "tabpfn_finetuned") from error
    if model_version not in TABPFN_VERSIONS:
        raise ValueError(f"model_version deve ser um de {TABPFN_VERSIONS}, não {model_version!r}.")
    steps: list[tuple[str, Any]] = []
    if uf_feature != "none":
        steps.append(("uf_features", UFFeatureAdder(uf_feature)))
        spec = spec_with_uf_feature(spec, uf_feature)
    first = len(spec.numeric_columns)
    estimator = FinetunedTabPFNClassifier(
        device=torch_device(),
        model_version=ModelVersion(model_version),
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        early_stopping=True,
        early_stopping_patience=early_stopping_patience,
        validation_split_ratio=validation_split_ratio,
        n_estimators_finetune=n_estimators_finetune,
        n_estimators_validation=n_estimators_finetune,
        n_estimators_final_inference=n_estimators_final_inference,
        eval_metric="roc_auc",
        random_state=random_state,
        extra_classifier_kwargs={
            "categorical_features_indices": list(range(first, first + len(spec.categorical_columns))),
            "ignore_pretraining_limits": True,
        },
    )
    steps += [("preprocess", NumericMatrixPreprocessor(spec)), ("model", estimator)]
    return Pipeline(steps)


def suggest_tabpfn_finetuned_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "epochs": trial.suggest_int("epochs", 5, 50, log=True),
        # Cada época é um único passo de gradiente nestes dados: com 1e-5 (padrão do
        # pacote) os pesos quase não mudam e as predições ficam iguais às do TabPFN.
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 0.1, log=True),
        "early_stopping_patience": trial.suggest_int("early_stopping_patience", 3, 15),
        "n_estimators_final_inference": trial.suggest_int("n_estimators_final_inference", 2, 16, log=True),
        "uf_feature": trial.suggest_categorical("uf_feature", list(UF_FEATURES)),
    }
