#!/usr/bin/env python3
"""Treina, avalia e compara todos os modelos do projeto."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from bootstrap import PROJECT_ROOT
from src.artifacts import rebuild_from_oof, save_training_artifacts
from src.config import MODEL_NAMES, RANDOM_STATE
from src.data import read_training_data
from src.training import train_models
from src.tuned_params import MIN_TUNED_GAIN, load_tuned_params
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
    parser.add_argument(
        "--defaults",
        action="store_true",
        help="Ignora artifacts/tuning/best_params.json e usa os padrões de cada arquivo de modelo.",
    )
    parser.add_argument(
        "--min-tuned-gain",
        type=float,
        default=MIN_TUNED_GAIN,
        help=f"Ganho mínimo de AUC para usar os parâmetros ajustados (padrão: {MIN_TUNED_GAIN}).",
    )
    parser.add_argument(
        "--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES, help="Modelos a treinar."
    )
    parser.add_argument(
        "--rebuild-metrics",
        action="store_true",
        help="Não treina: recalcula métricas e limiares dos oof_<modelo>.csv já gravados.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds deve ser no mínimo 2.")

    features, target, spec = read_training_data(args.train)
    output_dir = Path(args.output_dir)
    if args.rebuild_metrics:
        metrics_frame = rebuild_from_oof(
            args.models, target, spec, output_dir, seed=args.seed, folds=args.folds
        )
        _finish(args, output_dir, metrics_frame)
        return
    print(f"Treino: {len(features)} registros, {len(spec.feature_columns)} preditores, {args.folds} folds.")
    params_by_model: dict[str, dict[str, object]] = {}
    if not args.defaults:
        choices = load_tuned_params(args.models, min_gain=args.min_tuned_gain)
        print("\nParâmetros por modelo:")
        for name, choice in choices.items():
            gain = "—" if choice.gain is None else f"{choice.gain:+.4f}"
            print(f"  {name:<28} {choice.source:<34} ganho={gain}")
        params_by_model = {name: choice.params for name, choice in choices.items()}
        output_dir.mkdir(parents=True, exist_ok=True)
        used_path = output_dir / "params_used.json"
        used = json.loads(used_path.read_text(encoding="utf-8")) if used_path.exists() else {}
        used.update(
            {
                name: {"source": choice.source, "gain": choice.gain, "params": choice.params}
                for name, choice in choices.items()
            }
        )
        used_path.write_text(json.dumps(used, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    results = train_models(
        features,
        target,
        spec,
        folds=args.folds,
        seed=args.seed,
        model_names=args.models,
        params_by_model=params_by_model,
        report=lambda message: print(message, flush=True),
        # Cada modelo é salvo assim que termina: uma falha adiante não perde os anteriores.
        on_result=lambda result: save_training_artifacts(
            [result], target, spec, output_dir, seed=args.seed, folds=args.folds
        ),
    )
    metrics_frame = pd.read_csv(output_dir / "metrics.csv")
    metrics_frame = metrics_frame[metrics_frame["model"].isin([result.model_name for result in results])]
    _finish(args, output_dir, metrics_frame)


def _finish(args: argparse.Namespace, output_dir: Path, metrics_frame: pd.DataFrame) -> None:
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
