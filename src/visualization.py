"""Geração dos gráficos comparativos e do painel Markdown associado."""

from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path

# Ambientes restritos podem não permitir escrita em ~/.config; usar cache efêmero
# evita avisos e não mistura arquivos de configuração com os artefatos do projeto.
_matplotlib_cache = Path(tempfile.gettempdir()) / "eramia26-matplotlib"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import METRIC_CHARTS, MODEL_LABELS, MODEL_NAMES


def _model_label(model_name: str) -> str:
    return MODEL_LABELS.get(model_name, model_name.replace("_", " ").title())


def _format_value(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _chart_limits(values: pd.Series, metric_name: str) -> tuple[float, float]:
    minimum = float(values.min())
    maximum = float(values.max())
    if metric_name in {"auc_roc", "f1"}:
        padding = max(0.01, (maximum - minimum) * 0.25)
        return max(0.0, minimum - padding), min(1.0, maximum + padding)
    if maximum == 0:
        return 0.0, 0.05
    return 0.0, maximum * 1.18


def _ordered_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Aplica a ordem canônica de modelos, independente da métrica exibida."""
    order = {name: index for index, name in enumerate(MODEL_NAMES)}
    ordered = metrics.copy()
    ordered["_model_order"] = ordered["model"].map(order)
    # Modelos futuros não registrados ficam depois da lista oficial, por nome.
    return ordered.sort_values(["_model_order", "model"], na_position="last")


def _save_bar_chart(metrics: pd.DataFrame, chart: dict[str, object], output_path: Path) -> None:
    column = str(chart["column"])
    ordered = _ordered_metrics(metrics)
    values = ordered[column].astype(float)
    labels = [_model_label(model) for model in ordered["model"]]
    best_value = values.min() if bool(chart["ascending"]) else values.max()
    colors = [
        "#0f766e" if np.isclose(value, best_value, rtol=1e-10, atol=1e-12) else "#718096"
        for value in values
    ]
    lower, upper = _chart_limits(values, column)
    padding = (upper - lower) * 0.025

    figure_width = max(10, len(ordered) * 0.78)
    figure, axis = plt.subplots(figsize=(figure_width, 6), dpi=160)
    positions = np.arange(len(ordered))
    bars = axis.bar(positions, values, color=colors, width=0.68)
    axis.set_title(str(chart["title"]), fontsize=16, fontweight="bold", pad=14)
    axis.set_ylabel(str(chart["y_label"]), fontsize=11)
    axis.set_xticks(positions, labels, rotation=28 if len(labels) > 10 else 12, ha="right")
    axis.set_ylim(lower, upper)
    axis.grid(axis="y", color="#d9e2ec", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#9fb3c8")

    decimals = int(chart["decimals"])
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            max(float(value) + padding, lower + padding),
            _format_value(float(value), decimals),
            ha="center",
            va="bottom",
            fontsize=8 if len(labels) > 10 else 10,
            fontweight="bold",
            color="#102a43",
        )

    # Reserva margem fixa para rótulos de modelos, inclusive quando várias barras
    # possuem valor zero (caso comum para LR−).
    figure.subplots_adjust(left=0.085, right=0.99, top=0.89, bottom=0.27 if len(labels) > 10 else 0.22)
    figure.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _write_graphics_markdown(
    markdown_path: Path, image_paths: list[Path], charts: tuple[dict[str, object], ...]
) -> None:
    """Substitui o painel de gráficos, sem acumular referências antigas."""
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    sections = [
        "# Comparação visual dos modelos",
        "",
        "Este arquivo é gerado automaticamente por `generate_charts.py`. "
        "Cada nova execução substitui os gráficos e este conteúdo.",
        "",
        f"Última atualização: {generated_at}.",
    ]
    for chart, image_path in zip(charts, image_paths, strict=True):
        relative_image = Path(os.path.relpath(image_path, markdown_path.parent)).as_posix()
        sections.extend(
            [
                "",
                f"## {chart['title']}",
                "",
                f"![{chart['title']}]({relative_image})",
            ]
        )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(sections) + "\n", encoding="utf-8")


def generate_comparison_charts(
    metrics_path: str | Path,
    image_dir: str | Path,
    markdown_path: str | Path,
) -> list[Path]:
    """Gera os três PNGs a partir de `metrics.csv` e atualiza `graficos.md`."""
    metrics_csv = Path(metrics_path)
    output_dir = Path(image_dir)
    dashboard_path = Path(markdown_path)
    if not metrics_csv.is_file():
        raise FileNotFoundError(f"Arquivo de métricas não encontrado: {metrics_csv}")

    metrics = pd.read_csv(metrics_csv)
    required_columns = {"model", *(str(chart["column"]) for chart in METRIC_CHARTS)}
    missing = sorted(required_columns - set(metrics.columns))
    if missing:
        raise ValueError("metrics.csv não contém as colunas necessárias: " + ", ".join(missing))
    if metrics.empty:
        raise ValueError("metrics.csv não possui modelos para visualizar.")

    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[Path] = []
    for chart in METRIC_CHARTS:
        image_path = output_dir / str(chart["filename"])
        _save_bar_chart(metrics, chart, image_path)
        image_paths.append(image_path)
    _write_graphics_markdown(dashboard_path, image_paths, METRIC_CHARTS)
    return image_paths
