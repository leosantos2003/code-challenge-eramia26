#!/usr/bin/env python3
"""Gera o CSV de submissão a partir de um dos modelos treinados."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bootstrap import PROJECT_ROOT
from src.artifacts import load_feature_spec, load_threshold
from src.config import MODEL_NAMES
from src.data import read_test_data, validate_test_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test", default=str(PROJECT_ROOT / "data" / "teste.csv"), help="CSV de teste liberado pela organização."
    )
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--model", choices=MODEL_NAMES, help="Modelo que gerará a submissão.")
    choice.add_argument(
        "--ensemble",
        action="store_true",
        help="Usa o ensemble salvo por scripts/ensemble.py --save (artifacts/models/ensemble.joblib).",
    )
    parser.add_argument(
        "--artifacts-dir", default=str(PROJECT_ROOT / "artifacts"), help="Diretório produzido pelo treinamento."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destino CSV (padrão: artifacts/submissions/submission_<modelo>.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts_dir)
    spec = load_feature_spec(artifacts_dir)
    test_features, ids, _ = read_test_data(args.test)
    test_features = validate_test_features(test_features, spec)

    if args.ensemble:
        bundle = joblib.load(artifacts_dir / "models" / "ensemble.joblib")
        # O combinador recebe as colunas de todos os modelos de base, na ordem do ajuste.
        columns = []
        for name in bundle["base_models"]:
            if name in bundle["selected_models"]:
                model = joblib.load(artifacts_dir / "models" / f"{name}.joblib")
                columns.append(np.asarray(model.predict_proba(test_features)[:, 1], dtype=float))
            else:
                columns.append(np.full(len(test_features), 0.5))
        probability = np.clip(bundle["combiner"].predict(np.column_stack(columns)), 0.0, 1.0)
        threshold = float(bundle["threshold"])
        label = "ensemble"
    else:
        threshold = load_threshold(artifacts_dir, args.model)
        model = joblib.load(artifacts_dir / "models" / f"{args.model}.joblib")
        probability = np.asarray(model.predict_proba(test_features)[:, 1], dtype=float)
        label = args.model
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("O modelo produziu probabilidades inválidas.")

    submission = pd.DataFrame(
        {"id": ids, "prob": probability, "desfecho": (probability >= threshold).astype(int)}
    )
    if submission.isna().any().any() or not set(submission["desfecho"].unique()).issubset({0, 1}):
        raise ValueError("A submissão contém valores inválidos.")
    output = Path(args.output or PROJECT_ROOT / "artifacts" / "submissions" / f"submission_{label}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False, float_format="%.10f")
    print(f"Submissão criada: {output.resolve()} ({len(submission)} linhas; limiar={threshold:.8f})")


if __name__ == "__main__":
    main()
