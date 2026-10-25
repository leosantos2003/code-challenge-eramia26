"""Persistência dos resultados de treinamento e carregamento de metadados."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd

from src.data import FeatureSpec
from src.training import TrainingResult

WRITE_ATTEMPTS = 6


def write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Grava num arquivo temporário e renomeia, com novas tentativas.

    No OneDrive, um arquivo grande que ainda está sendo sincronizado pode recusar a
    abertura (``OSError`` 22 ou ``PermissionError``); esperar e tentar de novo
    resolve. A renomeação final evita deixar um arquivo truncado no lugar do antigo.
    """
    temporary = path.with_name(f".{path.name}.tmp")
    for attempt in range(WRITE_ATTEMPTS):
        try:
            write(temporary)
            os.replace(temporary, path)
            return
        except OSError:
            if attempt == WRITE_ATTEMPTS - 1:
                raise
            time.sleep(5 * (attempt + 1))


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
        oof = pd.DataFrame({"prob_oof": result.oof_probability, "desfecho": target})
        write_atomic(output_path / f"oof_{result.model_name}.csv", lambda path: oof.to_csv(path, index=False))
        if result.final_model is not None:
            write_atomic(
                models_dir / f"{result.model_name}.joblib",
                lambda path, model=result.final_model: joblib.dump(model, path),
            )
        metrics_rows.append(result.metrics)
        thresholds[result.model_name] = result.threshold
        threshold_details.append(result.threshold_details)

    metrics_frame = pd.DataFrame(metrics_rows)
    threshold_frame = pd.DataFrame(threshold_details)
    # Treino de só alguns modelos: mantém as linhas dos demais da execução anterior.
    trained = set(metrics_frame["model"])
    if (output_path / "metrics.csv").exists():
        previous = pd.read_csv(output_path / "metrics.csv")
        metrics_frame = pd.concat([previous[~previous["model"].isin(trained)], metrics_frame])
    if (output_path / "threshold_details.csv").exists():
        previous = pd.read_csv(output_path / "threshold_details.csv")
        threshold_frame = pd.concat([previous[~previous["model"].isin(trained)], threshold_frame])
    if (output_path / "thresholds.json").exists():
        with (output_path / "thresholds.json").open(encoding="utf-8") as stream:
            thresholds = {**json.load(stream), **thresholds}
    metrics_frame = metrics_frame.sort_values(
        ["auc_roc", "lr_negative", "f1"], ascending=[False, True, False]
    )
    metrics_frame.to_csv(output_path / "metrics.csv", index=False, float_format="%.8f")
    threshold_frame.to_csv(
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


def rebuild_from_oof(
    model_names: Iterable[str],
    target: pd.Series,
    spec: FeatureSpec,
    output_dir: str | Path,
    *,
    seed: int,
    folds: int,
) -> pd.DataFrame:
    """Recalcula métricas e limiares a partir dos ``oof_<modelo>.csv`` já gravados.

    Serve para recuperar uma execução interrompida depois de salvar as previsões
    OOF: os modelos finais em ``models/`` não são tocados.
    """
    from src.config import THRESHOLD_MIN_SPECIFICITY
    from src.metrics import evaluate, select_threshold

    output_path = Path(output_dir)
    results = []
    for name in model_names:
        path = output_path / f"oof_{name}.csv"
        if not path.exists():
            continue
        probability = pd.read_csv(path)["prob_oof"].to_numpy(dtype=float)
        threshold, details = select_threshold(target, probability)
        metrics: dict[str, object] = evaluate(target, probability, threshold)
        metrics["model"] = name
        metrics["threshold_strategy"] = (
            f"OOF: menor LR- com especificidade >= {THRESHOLD_MIN_SPECIFICITY:.0%}, depois maior F1"
        )
        results.append(TrainingResult(name, probability, threshold, metrics, {"model": name, **details}, None))
    return save_training_artifacts(results, target, spec, output_dir, seed=seed, folds=folds)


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
