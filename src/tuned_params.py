"""Hiperparâmetros ajustados pelo Optuna, lidos de ``best_params.json``.

O ajuste (``scripts/tune.py``) grava, por modelo, os argumentos de
``build_<modelo>`` e o ganho de AUC sobre os padrões do arquivo. Quando houve
reavaliação em folds novos (``selected_by="recheck"``), vale o ganho dela; senão,
o do próprio ajuste, que tende a ser otimista.

Ganhos até ``MIN_TUNED_GAIN`` ficam dentro do ruído entre configurações avaliadas
nos mesmos folds; nesses casos o modelo mantém os padrões, que são mais simples e
não foram escolhidos olhando para esses dados.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.tuning import BEST_PARAMS_PATH

MIN_TUNED_GAIN = 0.001


@dataclass(frozen=True)
class TunedChoice:
    """Parâmetros usados por um modelo e o motivo da escolha."""

    params: dict[str, Any]
    source: str
    gain: float | None


def _gain(entry: dict[str, Any]) -> tuple[float | None, str]:
    recheck = entry.get("recheck")
    if entry.get("selected_by") == "recheck" and recheck:
        return recheck.get("gain"), "recheck"
    return entry.get("gain"), "tuning"


def load_tuned_params(
    model_names: list[str] | tuple[str, ...],
    path: str | Path = BEST_PARAMS_PATH,
    *,
    min_gain: float = MIN_TUNED_GAIN,
) -> dict[str, TunedChoice]:
    """Escolha de parâmetros por modelo: ajustados se o ganho passar de ``min_gain``."""
    path = Path(path)
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    choices: dict[str, TunedChoice] = {}
    for name in model_names:
        entry = entries.get(name)
        if entry is None:
            choices[name] = TunedChoice({}, "padrão (sem ajuste)", None)
            continue
        gain, stage = _gain(entry)
        if gain is None or gain <= min_gain:
            choices[name] = TunedChoice({}, f"padrão (ganho {stage} <= {min_gain:g})", gain)
        else:
            choices[name] = TunedChoice(dict(entry["params"]), f"ajustado ({stage})", gain)
    return choices
