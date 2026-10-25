"""Cálculo das métricas do regulamento e seleção de limiar."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src.config import THRESHOLD_MIN_SPECIFICITY, THRESHOLD_RULE, THRESHOLD_TARGET_CURA, TEST_SIZE

_DETAIL_KEYS = ("threshold", "lr_negative", "f1", "sensitivity", "specificity",
                "true_negative", "false_positive", "false_negative", "true_positive")


def threshold_strategy(rule: str = THRESHOLD_RULE) -> str:
    """Descrição da regra de limiar gravada nas métricas."""
    if rule == "cura":
        return f"OOF: quantil com ~{THRESHOLD_TARGET_CURA} 'cura' esperados em {TEST_SIZE} pacientes"
    return f"OOF: menor LR- com especificidade >= {THRESHOLD_MIN_SPECIFICITY:.0%}, depois maior F1"


def select_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    min_specificity: float = THRESHOLD_MIN_SPECIFICITY,
    *,
    rule: str = THRESHOLD_RULE,
    target_cura: int = THRESHOLD_TARGET_CURA,
) -> tuple[float, dict[str, float | int]]:
    """Escolhe o limiar pela regra ``rule`` (ver ``THRESHOLD_RULE`` em src/config.py).

    - ``"cura"``: quantil das probabilidades OOF que deixa abaixo do limiar a fração
      ``target_cura / TEST_SIZE`` das linhas, ou seja, ~``target_cura`` "cura"
      esperados no teste. Um limiar fixo escolhido no treino, não no teste.
    - ``"lr"``: menor LR− e, depois, maior F1, entre limiares com especificidade OOF
      de pelo menos ``min_specificity``, para que a LR− no teste não dependa de meia
      dúzia de sobreviventes. São avaliadas as probabilidades OOF distintas.

    A regra de decisão devolvida é sempre reproduzível por ``prob >= threshold``.
    """
    if not 0.0 <= min_specificity <= 1.0:
        raise ValueError("min_specificity deve estar entre 0 e 1.")
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if p.size == 0 or y.shape != p.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilidades inválidas para escolha de limiar.")
    if rule == "cura":
        if target_cura < 1:
            raise ValueError("target_cura deve ser no mínimo 1.")
        # Entre os cortes possíveis (valores distintos), o que deixa abaixo dele o nº
        # de linhas mais próximo do alvo, com pelo menos uma: com empates (árvores
        # rasas, Dummy), o quantil exato podia cair num bloco e não deixar ninguém.
        ordered = np.sort(p)
        target_rows = target_cura / TEST_SIZE * len(ordered)
        cuts = np.unique(ordered)[1:]
        if cuts.size == 0:
            cuts = np.array([float(np.nextafter(ordered[0], 2.0))])
        below = np.searchsorted(ordered, cuts, side="left")
        threshold = float(cuts[int(np.argmin(np.abs(below - target_rows)))])
        metrics = evaluate(y, p, threshold)
        return threshold, {key: metrics[key] for key in _DETAIL_KEYS}
    if rule != "lr":
        raise ValueError(f"rule deve ser 'cura' ou 'lr', não {rule!r}.")

    total_positive = int(y.sum())
    total_negative = int((y == 0).sum())
    ordered = np.argsort(-p, kind="mergesort")
    ordered_probabilities = p[ordered]
    ordered_labels = y[ordered]

    # "Todos negativos" sempre existe como candidato: sem ele, saídas saturadas em
    # 1,0 deixariam nenhum limiar com a especificidade mínima.
    candidates: list[tuple[float, int, int]] = [
        (1.0 if ordered_probabilities[0] < 1.0 else float(np.nextafter(1.0, 2.0)), 0, 0)
    ]

    true_positive = 0
    false_positive = 0
    index = 0
    while index < len(ordered_probabilities):
        threshold = float(ordered_probabilities[index])
        end = index
        while end < len(ordered_probabilities) and ordered_probabilities[end] == threshold:
            if ordered_labels[end] == 1:
                true_positive += 1
            else:
                false_positive += 1
            end += 1
        candidates.append((threshold, true_positive, false_positive))
        index = end

    best: tuple[float, float, float, dict[str, float | int]] | None = None
    for threshold, true_positive, false_positive in candidates:
        false_negative = total_positive - true_positive
        true_negative = total_negative - false_positive
        sensitivity = true_positive / total_positive
        specificity = true_negative / total_negative
        if specificity < min_specificity:
            continue
        lr_negative = float("inf") if specificity == 0 else (1 - sensitivity) / specificity
        f1 = (
            0.0
            if (2 * true_positive + false_positive + false_negative) == 0
            else (2 * true_positive) / (2 * true_positive + false_positive + false_negative)
        )
        details: dict[str, float | int] = {
            "threshold": threshold,
            "lr_negative": lr_negative,
            "f1": f1,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        }
        key = (lr_negative, -f1, -threshold)
        if best is None or key < best[:3]:
            best = (key[0], key[1], key[2], details)

    assert best is not None
    return float(best[3]["threshold"]), best[3]


def evaluate(
    y_true: pd.Series | np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """Calcula AUC-ROC e os critérios dependentes do limiar."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    predictions = (p >= threshold).astype(int)
    true_positive = int(((predictions == 1) & (y == 1)).sum())
    true_negative = int(((predictions == 0) & (y == 0)).sum())
    false_positive = int(((predictions == 1) & (y == 0)).sum())
    false_negative = int(((predictions == 0) & (y == 1)).sum())
    sensitivity = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    lr_negative = float("inf") if specificity == 0 else (1 - sensitivity) / specificity
    auc_roc = float(roc_auc_score(y, p))
    return {
        "auc_roc": auc_roc,
        "auc_roc_rounded": round(auc_roc, 3),
        "threshold": float(threshold),
        "lr_negative": float(lr_negative),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
    }
