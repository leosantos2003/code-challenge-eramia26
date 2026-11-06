"""Confronto direto entre blends pela chave completa do ranking do desafio.

Ranking (seção 8 do regulamento): AUC arredondada a 3 casas, com empate quando a
diferença para a melhor é de até 0,010; depois menor LR−; depois maior F1. As faixas são
relativas à maior AUC, não intervalos fixos, então num confronto de dois a AUC só decide
se a diferença passar de 0,010. Cada confronto sorteia um "teste" de 1.605 linhas,
escolhe o limiar de cada blend pela regra fixo-k nas demais linhas (só probabilidades,
sem rótulos) e compara as chaves dos dois blends no mesmo teste.

Para escolher um blend entre muitos sem se ajustar aos mesmos pacientes, os sorteios
de teste vêm de metades disjuntas de pacientes (``patient_halves``): escolhe-se numa
metade e confere-se na outra.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

TEST_SIZE = 1605
BAND = 0.010
BAND_TOLERANCE = 1e-9


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def logit_mean(*probabilities: np.ndarray) -> np.ndarray:
    """Média dos logits (``rule:logit_mean`` do ensemble), devolvida como probabilidade."""
    return 1 / (1 + np.exp(-np.mean([logit(p) for p in probabilities], axis=0)))


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUC por postos (Mann-Whitney); empates de probabilidade são raros e ignorados."""
    ranks = np.empty(len(p))
    ranks[np.argsort(p, kind="mergesort")] = np.arange(1, len(p) + 1)
    positives = y == 1
    n1 = positives.sum()
    n0 = len(y) - n1
    return float((ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fixed_k_threshold(p_sel: np.ndarray, k: int) -> float:
    """Limiar que deixa a fração k/1.605 de ``p_sel`` abaixo dele (~k "cura" no teste)."""
    index = int(round(k / TEST_SIZE * len(p_sel)))
    return float(np.partition(p_sel, index)[index])


def _threshold_outside(p: np.ndarray, test: np.ndarray, k: int) -> float:
    """Limiar fixo-k calculado nas linhas fora do teste (só probabilidades)."""
    keep = np.ones(len(p), dtype=bool)
    keep[test] = False
    return fixed_k_threshold(p[keep], k)


def ranking_key(y: np.ndarray, p: np.ndarray, threshold: float) -> tuple[float, float, float]:
    """Chave do ranking: AUC arredondada, LR−, F1 (compare com ``key_score``)."""
    auc = round(fast_auc(y, p), 3)
    cura = p < threshold
    tn = int(((y == 0) & cura).sum())
    fn = int(((y == 1) & cura).sum())
    tp = int(((y == 1) & ~cura).sum())
    fp = int(((y == 0) & ~cura).sum())
    specificity = tn / (tn + fp)
    lr = float("inf") if specificity == 0 else (fn / (fn + tp)) / specificity
    return (auc, lr, 2 * tp / (2 * tp + fp + fn))


def key_score(mine: tuple[float, float, float], theirs: tuple[float, float, float]) -> float:
    """1 se ``mine`` vence, 0,5 se empata e 0 se perde, no confronto entre duas equipes."""
    if abs(mine[0] - theirs[0]) > BAND + BAND_TOLERANCE:
        return float(mine[0] > theirs[0])
    if mine[1] != theirs[1]:
        return float(mine[1] < theirs[1])
    if mine[2] != theirs[2]:
        return float(mine[2] > theirs[2])
    return 0.5


def patient_halves(y: np.ndarray, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Duas metades estratificadas e disjuntas de pacientes."""
    first, second = next(StratifiedShuffleSplit(1, test_size=0.5, random_state=seed).split(np.zeros(len(y)), y))
    return np.sort(first), np.sort(second)


def test_draws(y: np.ndarray, pool: np.ndarray, repeat: int, splits: int) -> list[np.ndarray]:
    """``splits`` testes de 1.605 linhas tirados de ``pool``; o limiar de cada um é
    escolhido em todas as outras linhas (só as probabilidades delas)."""
    divider = StratifiedShuffleSplit(splits, test_size=TEST_SIZE, random_state=1000 + repeat)
    return [pool[test].astype(np.int32) for _, test in divider.split(np.zeros(len(pool)), y[pool])]


def win_rates(
    y: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    draws: list[list[np.ndarray]],
    k: int,
    reference_keys: list[list[tuple]] | None = None,
) -> np.ndarray:
    """Vitória (%) do candidato sobre a referência em cada repetição (empate = meia vitória).

    ``candidate`` e ``reference`` têm forma (repetições x n); ``draws[r]`` são os testes
    da repetição r. ``reference_keys`` evita recalcular a referência entre candidatos.
    """
    rates = np.zeros(len(draws))
    for repeat, repeat_draws in enumerate(draws):
        p, q = candidate[repeat], reference[repeat]
        score = 0.0
        for index, test in enumerate(repeat_draws):
            mine = ranking_key(y[test], p[test], _threshold_outside(p, test, k))
            theirs = (
                reference_keys[repeat][index]
                if reference_keys is not None
                else ranking_key(y[test], q[test], _threshold_outside(q, test, k))
            )
            score += key_score(mine, theirs)
        rates[repeat] = 100 * score / len(repeat_draws)
    return rates


def reference_keys_for(y: np.ndarray, reference: np.ndarray, draws: list[list[np.ndarray]], k: int) -> list[list[tuple]]:
    return [
        [ranking_key(y[test], reference[r][test], _threshold_outside(reference[r], test, k)) for test in d]
        for r, d in enumerate(draws)
    ]
