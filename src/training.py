"""Orquestração da validação cruzada e ajuste final dos modelos."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import MODEL_NAMES, THRESHOLD_MIN_SPECIFICITY
from src.data import FeatureSpec
from src.metrics import evaluate, select_threshold
from src.models import make_model, validate_model_dependencies
from src.quiet import silenced


@dataclass
class TrainingResult:
    """Resultado de validação e pipeline final de um modelo."""

    model_name: str
    oof_probability: np.ndarray
    threshold: float
    metrics: dict[str, object]
    threshold_details: dict[str, object]
    final_model: object


def train_models(
    features: pd.DataFrame,
    target: pd.Series,
    spec: FeatureSpec,
    *,
    folds: int,
    seed: int,
    model_names: Sequence[str] = MODEL_NAMES,
    params_by_model: Mapping[str, Mapping[str, Any]] | None = None,
    report: Callable[[str], None] | None = None,
    on_result: Callable[[TrainingResult], None] | None = None,
) -> list[TrainingResult]:
    """Gera probabilidades OOF e pipelines finais para cada modelo solicitado.

    ``params_by_model`` sobrescreve os padrões de ``build_<modelo>`` (por exemplo,
    com os parâmetros ajustados de ``src/tuned_params.py``). ``on_result`` recebe
    cada resultado assim que o modelo termina (para salvar na hora); depois disso o
    modelo final sai da lista devolvida, para não acumular gigabytes em memória.
    """
    params_by_model = params_by_model or {}
    validate_model_dependencies(list(model_names))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    results: list[TrainingResult] = []
    for name in model_names:
        params = dict(params_by_model.get(name, {}))
        if report:
            report(f"\n[{name}] validação cruzada...")
        oof_probability = np.zeros(len(features), dtype=float)

        for fold, (train_index, validation_index) in enumerate(cv.split(features, target), start=1):
            # Alguns estimadores de terceiros, como CatBoost, não cumprem
            # integralmente o protocolo de clone do scikit-learn. Criar o
            # pipeline pelo factory em cada fold preserva os hiperparâmetros e
            # evita depender desse detalhe de implementação externo.
            with silenced():
                model = make_model(name, spec, random_state=seed, **params)
                model.fit(features.iloc[train_index], target.iloc[train_index])
                oof_probability[validation_index] = model.predict_proba(features.iloc[validation_index])[:, 1]
            if report:
                report(f"  fold {fold}/{folds} concluído")

        threshold, threshold_details = select_threshold(target, oof_probability)
        metrics: dict[str, object] = evaluate(target, oof_probability, threshold)
        metrics["model"] = name
        metrics["threshold_strategy"] = (
            f"OOF: menor LR- com especificidade >= {THRESHOLD_MIN_SPECIFICITY:.0%}, depois maior F1"
        )
        if report:
            report(
                f"  AUC-ROC={metrics['auc_roc']:.4f} | LR-={metrics['lr_negative']:.4f} | "
                f"F1={metrics['f1']:.4f} | limiar={threshold:.6f}"
            )
            report("  ajustando modelo final em todos os dados...")
        with silenced():
            final_model = make_model(name, spec, random_state=seed, **params).fit(features, target)
        result = TrainingResult(
            model_name=name,
            oof_probability=oof_probability,
            threshold=threshold,
            metrics=metrics,
            threshold_details={"model": name, **threshold_details},
            final_model=final_model,
        )
        if on_result is not None:
            on_result(result)
            result.final_model = None
        results.append(result)
    return results
