"""Persistência dos resultados de treinamento e carregamento de metadados."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd

from src.data import FeatureSpec
from src.training import TrainingResult


def save_training_artifacts(
    results: Iterable[TrainingResult],
    target: pd.Series,
    spec: FeatureSpec,
    output_dir: str | Path,
    *,
    seed: int,
    folds: int,
) -> pd.DataFrame:
    """Salva modelos, previsões OOF, métricas e metadados da execução."""
    output_path = Path(output_dir)
    models_dir = output_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    result_list = list(results)
    metrics_rows: list[dict[str, object]] = []
    thresholds: dict[str, float] = {}
    threshold_details: list[dict[str, object]] = []
    for result in result_list:
        pd.DataFrame({"prob_oof": result.oof_probability, "desfecho": target}).to_csv(
            output_path / f"oof_{result.model_name}.csv", index=False
        )
        joblib.dump(result.final_model, models_dir / f"{result.model_name}.joblib")
        metrics_rows.append(result.metrics)
        thresholds[result.model_name] = result.threshold
        threshold_details.append(result.threshold_details)

    metrics_frame = pd.DataFrame(metrics_rows).sort_values(
        ["auc_roc", "lr_negative", "f1"], ascending=[False, True, False]
    )
    metrics_frame.to_csv(output_path / "metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(threshold_details).to_csv(
        output_path / "threshold_details.csv", index=False, float_format="%.8f"
    )
    with (output_path / "thresholds.json").open("w", encoding="utf-8") as stream:
        json.dump(thresholds, stream, ensure_ascii=False, indent=2)
    with (output_path / "feature_spec.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "id_column_train": spec.id_column,
                "target_column": spec.target_column,
                "numeric_columns": spec.numeric_columns,
                "categorical_columns": spec.categorical_columns,
                "seed": seed,
                "folds": folds,
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
    return metrics_frame


def load_feature_spec(artifacts_dir: str | Path) -> FeatureSpec:
    """Carrega a especificação de atributos registrada no treinamento."""
    artifacts_path = Path(artifacts_dir)
    with (artifacts_path / "feature_spec.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    return FeatureSpec(
        id_column=data["id_column_train"],
        target_column=data["target_column"],
        numeric_columns=data["numeric_columns"],
        categorical_columns=data["categorical_columns"],
    )


def load_threshold(artifacts_dir: str | Path, model_name: str) -> float:
    """Carrega o limiar OOF correspondente ao modelo escolhido."""
    with (Path(artifacts_dir) / "thresholds.json").open(encoding="utf-8") as stream:
        thresholds = json.load(stream)
    try:
        return float(thresholds[model_name])
    except KeyError as exc:
        raise ValueError(f"Não há limiar salvo para o modelo {model_name!r}.") from exc
