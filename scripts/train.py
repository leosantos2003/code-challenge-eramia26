#!/usr/bin/env python3
"""Treina e avalia os seis modelos exigidos no Code Challenge ERAMIA-RS 2026."""

from __future__ import annotations

import argparse
from pathlib import Path

from bootstrap import PROJECT_ROOT
from src.artifacts import save_training_artifacts
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.training import train_models
from src.visualization import generate_comparison_charts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        default=str(PROJECT_ROOT / "data" / "final_treino_val.csv"),
        help="CSV rotulado de treinamento.",
    )
    parser.add_argument(
        "--output-dir", default=str(PROJECT_ROOT / "artifacts"), help="Diretório para modelos e relatórios."
    )
    parser.add_argument("--folds", type=int, default=5, help="Número de folds estratificados (padrão: 5).")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Semente de reprodutibilidade.")
    parser.add_argument(
        "--figures-dir",
        default=None,
        help="Diretório dos gráficos (padrão: <output-dir>/figures).",
    )
    parser.add_argument(
        "--charts-markdown",
        default=str(PROJECT_ROOT / "docs" / "graficos.md"),
        help="Arquivo Markdown substituído pelos gráficos (padrão: docs/graficos.md).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds deve ser no mínimo 2.")

    features, target, spec = read_training_data(args.train)
    output_dir = Path(args.output_dir)
    print(f"Treino: {len(features)} registros, {len(spec.feature_columns)} preditores, {args.folds} folds.")
    results = train_models(
        features,
        target,
        spec,
        folds=args.folds,
        seed=args.seed,
        report=lambda message: print(message, flush=True),
    )
    metrics_frame = save_training_artifacts(
        results, target, spec, output_dir, seed=args.seed, folds=args.folds
    )
    figures_dir = Path(args.figures_dir) if args.figures_dir else output_dir / "figures"
    generate_comparison_charts(output_dir / "metrics.csv", figures_dir, args.charts_markdown)

    print("\nResumo (ordenado pela AUC-ROC OOF):")
    print(
        metrics_frame[
            ["model", "auc_roc", "auc_roc_rounded", "lr_negative", "f1", "threshold"]
        ].to_string(index=False)
    )
    print(f"\nArtefatos gravados em: {output_dir.resolve()}")
    print(f"Gráficos atualizados em: {figures_dir.resolve()}")
    print(f"Painel de gráficos atualizado: {Path(args.charts_markdown).resolve()}")


if __name__ == "__main__":
    main()
