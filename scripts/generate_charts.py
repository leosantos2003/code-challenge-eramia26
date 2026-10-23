#!/usr/bin/env python3
"""Gera os gráficos comparativos e atualiza graficos.md automaticamente."""

from __future__ import annotations

import argparse
from pathlib import Path

from bootstrap import PROJECT_ROOT
from src.visualization import generate_comparison_charts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics", default=str(PROJECT_ROOT / "artifacts" / "metrics.csv"), help="Arquivo metrics.csv de entrada."
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "artifacts" / "figures"),
        help="Diretório dos três arquivos PNG.",
    )
    parser.add_argument(
        "--markdown",
        default=str(PROJECT_ROOT / "docs" / "graficos.md"),
        help="Painel Markdown que será substituído a cada execução.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = generate_comparison_charts(args.metrics, args.output_dir, args.markdown)
    print("Gráficos atualizados:")
    for image in images:
        print(f"- {image.resolve()}")
    print(f"Painel Markdown atualizado: {Path(args.markdown).resolve()}")


if __name__ == "__main__":
    main()
