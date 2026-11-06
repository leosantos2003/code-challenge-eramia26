"""Ajuste com dois objetivos: AUC-ROC e a qualidade do fundo do ranking (proxy da LR−).

No ranking, a AUC é comparada em faixas de 0,010 e o desempate é a LR−. Dentro de um
modelo, o ajuste mexe na AUC em ~0,002, abaixo da faixa; trocar um pouco de AUC por
uma LR− melhor pode valer a pena. A LR− em si depende dos ~20 pacientes de menor
risco de cada fold e é ruidosa demais para guiar o Optuna, então o segundo objetivo
é uma AUC parcial do fundo do ranking:

    roc_auc_score(1 - y, -p, max_fpr=BOTTOM_MAX_FPR)

Invertendo rótulo e escore, "positivo" vira sobrevivente e o eixo x vira a fração
de óbitos abaixo do limiar (1 − sensibilidade); o eixo y é a especificidade. A
LR− de cada limiar é x / y, então uma curva alta no começo (poucos óbitos entre os
primeiros "cura") é exatamente o que dá LR− baixa. ``max_fpr`` restringe a área a
esse começo; o valor é padronizado pelo scikit-learn (McClish): 0,5 = acaso, 1 = perfeito.

Optuna devolve a fronteira de Pareto (trials que não perdem nos dois objetivos ao
mesmo tempo). A escolha final entre eles é feita no ensaio de LR−
(``scripts/rehearse_lr.py``), não aqui. Estudos multiobjetivo não aceitam poda.

Objetivo "lr" (``tune_lr_direct``): o ensaio de LR− vira o próprio objetivo. O fundo
acima olha ~355 linhas OOF (2% dos 3.624 óbitos), mas o limiar de ~8 "cura" só usa as
~32 de menor risco; melhorar a ordem entre as linhas 30 e 355 não muda a LR−. Aqui,
cada trial gera o OOF de cada repetição e sorteia divisões como no teste (limiar fixo-k
escolhido no restante, LR− medida em TEST_SIZE linhas). O valor é
P(LR− = 0) − P(LR− infinita), e a AUC entra como restrição: no máximo ``auc_margin``
abaixo da AUC do modelo de referência (best_params.json) nos mesmos folds.

As ~32 linhas do fundo são quase os mesmos pacientes em todas as repetições, então
refazer os folds não detecta um ajuste fino a esses pacientes. Por isso uma fração
``holdout`` das linhas fica fora do objetivo: o limiar é escolhido nas demais e a LR−
medida nelas só é relatada no fim, nunca usada pelo Optuna.
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit, train_test_split

from src.config import TEST_SIZE, THRESHOLD_TARGET_CURA
from src.data import FeatureSpec
from src.models import make_model, suggest_params, validate_model_dependencies
from src.quiet import silenced
from src.tuning import (
    BEST_PARAMS_PATH,
    TPE_STARTUP_TRIALS,
    TUNING_DIR,
    CVSettings,
    _jsonable,
    _requeue_interrupted_trial,
    _storage,
)

# ~2% dos óbitos de um fold de validação (~14 de ~725): perto da região que o limiar
# de LR− usa (sensibilidade de 98–100%), sem ficar à mercê de 2 ou 3 pacientes.
BOTTOM_MAX_FPR = 0.02
STUDY_SUFFIX = " (auc+fundo)"


def pareto_path(name: str) -> Path:
    return TUNING_DIR / f"pareto_{name}.json"


def bottom_pauc(y: np.ndarray, probability: np.ndarray, max_fpr: float = BOTTOM_MAX_FPR) -> float:
    """AUC parcial padronizada do fundo do ranking (ver docstring do módulo)."""
    return float(roc_auc_score(1 - np.asarray(y), -np.asarray(probability), max_fpr=max_fpr))


def make_bi_evaluator(name: str, features: pd.DataFrame, target: pd.Series, spec: FeatureSpec, settings: CVSettings):
    splits = list(
        RepeatedStratifiedKFold(n_splits=settings.folds, n_repeats=settings.repeats, random_state=settings.cv_seed)
        .split(features, target)
    )
    y = target.to_numpy()

    def evaluate(params: dict[str, Any]) -> tuple[float, float]:
        aucs, bottoms = [], []
        for train_index, valid_index in splits:
            with warnings.catch_warnings(), silenced():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = make_model(name, spec, settings.random_state, **params)
                model.fit(features.iloc[train_index], target.iloc[train_index])
                probability = model.predict_proba(features.iloc[valid_index])[:, 1]
            aucs.append(roc_auc_score(y[valid_index], probability))
            bottoms.append(bottom_pauc(y[valid_index], probability))
        return float(np.mean(aucs)), float(np.mean(bottoms))

    return evaluate


def open_bi_study(name: str, settings: CVSettings) -> optuna.Study:
    storage = _storage()
    study_name = f"{name}{STUDY_SUFFIX}"
    try:
        existing = len(optuna.load_study(study_name=study_name, storage=storage).trials)
    except KeyError:
        existing = 0
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        directions=["maximize", "maximize"],
        sampler=optuna.samplers.TPESampler(
            seed=settings.cv_seed + existing, multivariate=True, group=True, n_startup_trials=TPE_STARTUP_TRIALS
        ),
    )
    study.set_metric_names(["auc", "fundo"])
    for key, value in {"folds": settings.folds, "repeats": settings.repeats, "cv_seed": settings.cv_seed,
                       "random_state": settings.random_state, "bottom_max_fpr": BOTTOM_MAX_FPR}.items():
        stored = study.user_attrs.get(key)
        if stored is None:
            study.set_user_attr(key, value)
        elif stored != value:
            raise ValueError(f"O estudo {study_name!r} foi criado com {key}={stored}, não {value}; use --fresh.")
    _requeue_interrupted_trial(study)
    return study


def save_pareto(name: str, study: optuna.Study) -> list[dict[str, Any]]:
    """Grava a fronteira de Pareto, ordenada por AUC, em ``pareto_<modelo>.json``."""
    front = sorted(study.best_trials, key=lambda trial: trial.values[0], reverse=True)
    rows = [
        {
            "trial_number": trial.number,
            "cv_auc": trial.values[0],
            "cv_bottom_pauc": trial.values[1],
            "params": trial.user_attrs.get("build_params", {}),
            "trial_params": trial.params,
        }
        for trial in front
    ]
    payload = {
        "study": study.study_name,
        "cv": {key: study.user_attrs.get(key) for key in ("folds", "repeats", "cv_seed", "random_state")},
        "bottom_max_fpr": study.user_attrs.get("bottom_max_fpr"),
        "completed_trials": sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
        "baseline": study.user_attrs.get("baseline"),
        "updated": date.today().isoformat(),
        "front": rows,
    }
    path = pareto_path(name)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows


def tune_bi(
    names: list[str],
    features: pd.DataFrame,
    target: pd.Series,
    spec: FeatureSpec,
    settings: CVSettings,
    *,
    hours_per_model: float | None,
    n_trials: int | None,
) -> None:
    """Ajusta cada modelo em sequência; Ctrl+C salva a fronteira do que já rodou."""
    validate_model_dependencies(names)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for name in names:
        print(f"\n{'=' * 70}\n{name}: AUC + fundo do ranking (max_fpr={BOTTOM_MAX_FPR})\n{'=' * 70}", flush=True)
        study = open_bi_study(name, settings)
        evaluate = make_bi_evaluator(name, features, target, spec, settings)
        if "baseline" not in study.user_attrs:
            study.set_user_attr("baseline", list(evaluate({})))
        base_auc, base_bottom = study.user_attrs["baseline"]
        print(f"  baseline AUC={base_auc:.4f} fundo={base_bottom:.4f} | trials já no estudo: {len(study.trials)}",
              flush=True)

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            params = suggest_params(name, trial)
            trial.set_user_attr("build_params", _jsonable(params))
            return evaluate(params)

        def heartbeat(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            seconds = trial.duration.total_seconds() if trial.duration else float("nan")
            if trial.state != optuna.trial.TrialState.COMPLETE:
                print(f"  [{name}] trial {trial.number:>4} | [{trial.state.name}] | {seconds:6.1f}s", flush=True)
                return
            on_front = any(best.number == trial.number for best in study.best_trials)
            print(f"  [{name}] trial {trial.number:>4} | AUC={trial.values[0]:.4f} fundo={trial.values[1]:.4f}"
                  f"{' | fronteira' if on_front else ''} | fronteira={len(study.best_trials)} | {seconds:6.1f}s",
                  flush=True)

        start = time.time()
        try:
            study.optimize(objective, n_trials=n_trials,
                           timeout=None if hours_per_model is None else hours_per_model * 3600,
                           callbacks=[heartbeat], catch=(Exception,))
        except KeyboardInterrupt:
            print("\n[interrompido] salvando a fronteira...", flush=True)
            raise
        finally:
            rows = save_pareto(name, study)
            print(f"\n  [{name}] {len(rows)} trials na fronteira ({(time.time() - start) / 60:.0f} min):")
            for row in rows:
                print(f"    trial {row['trial_number']:>4} | AUC={row['cv_auc']:.4f} fundo={row['cv_bottom_pauc']:.4f}")
            print(f"  {pareto_path(name)}", flush=True)


# --- Objetivo "lr": o ensaio de LR− como objetivo ---------------------------------

LR_STUDY_SUFFIX = " (lr-direto)"
LR_TOP_N = 10


def lr_direct_path(name: str) -> Path:
    return TUNING_DIR / f"lr_direto_{name}.json"


def _cut_index(k: int, n_rows: int) -> int:
    """Posição, nas probabilidades ordenadas, do limiar fixo-k (mesma conta do ensaio)."""
    return int(round(k / TEST_SIZE * n_rows))


def make_lr_evaluator(
    name: str,
    features: pd.DataFrame,
    target: pd.Series,
    spec: FeatureSpec,
    settings: CVSettings,
    *,
    cura: int,
    holdout: float,
    rehearsals: int,
):
    """Avaliador do objetivo "lr" (ver docstring do módulo).

    Devolve um dict com ``auc`` (média por fold, todas as linhas), ``lr0`` e ``inf``
    (frações de LR− = 0 e infinita nos ensaios sobre as linhas de ajuste), ``score``
    (lr0 − inf) e ``holdout_lr``/``holdout_lr0`` (LR− nas linhas reservadas, média e
    fração de repetições com LR− = 0).
    """
    folds = list(
        RepeatedStratifiedKFold(n_splits=settings.folds, n_repeats=settings.repeats, random_state=settings.cv_seed)
        .split(features, target)
    )
    y = target.to_numpy()
    rows = np.arange(len(y))
    if holdout > 0:
        tune_rows, held_rows = train_test_split(rows, test_size=holdout, stratify=y, random_state=settings.cv_seed)
    else:
        tune_rows, held_rows = rows, rows[:0]
    if len(tune_rows) <= TEST_SIZE:
        raise ValueError(f"Com holdout={holdout}, sobram {len(tune_rows)} linhas: poucas para ensaios de {TEST_SIZE}.")
    # Mesmas divisões em todos os trials: as diferenças entre trials vêm do modelo, não do sorteio.
    divider = StratifiedShuffleSplit(n_splits=rehearsals, test_size=TEST_SIZE, random_state=settings.cv_seed + 1)
    pairs = list(divider.split(np.zeros(len(tune_rows)), y[tune_rows]))
    sel = np.stack([tune_rows[s] for s, _ in pairs])
    test = np.stack([tune_rows[t] for _, t in pairs])
    y_test = y[test]
    sel_cut = _cut_index(cura, sel.shape[1])
    tune_cut = _cut_index(cura, len(tune_rows))

    def rehearse(p: np.ndarray) -> tuple[float, float]:
        threshold = np.sort(p[sel], axis=1)[:, sel_cut]
        below = p[test] < threshold[:, None]
        fn = (below & (y_test == 1)).sum(axis=1)
        tn = (below & (y_test == 0)).sum(axis=1)
        return float(np.mean((fn == 0) & (tn > 0))), float(np.mean(tn == 0))

    def held_out(p: np.ndarray) -> float:
        threshold = np.sort(p[tune_rows])[tune_cut]
        below, yh = p[held_rows] < threshold, y[held_rows]
        fn, tn = int((below & (yh == 1)).sum()), int((below & (yh == 0)).sum())
        specificity = tn / int((yh == 0).sum())
        return float("inf") if specificity == 0 else (fn / int(yh.sum())) / specificity

    def evaluate(params: dict[str, Any]) -> dict[str, float]:
        aucs, lr0s, infs, helds = [], [], [], []
        for repeat in range(settings.repeats):
            oof = np.zeros(len(y))
            for train_index, valid_index in folds[repeat * settings.folds : (repeat + 1) * settings.folds]:
                with warnings.catch_warnings(), silenced():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model = make_model(name, spec, settings.random_state, **params)
                    model.fit(features.iloc[train_index], target.iloc[train_index])
                    oof[valid_index] = model.predict_proba(features.iloc[valid_index])[:, 1]
                aucs.append(roc_auc_score(y[valid_index], oof[valid_index]))
            lr0, inf = rehearse(oof)
            lr0s.append(lr0)
            infs.append(inf)
            if len(held_rows):
                helds.append(held_out(oof))
        held = np.array(helds)
        return {
            "auc": float(np.mean(aucs)),
            "lr0": float(np.mean(lr0s)),
            "inf": float(np.mean(infs)),
            "score": float(np.mean(lr0s) - np.mean(infs)),
            "holdout_lr": float(np.mean(held)) if held.size else float("nan"),
            "holdout_lr0": float(np.mean(held == 0)) if held.size else float("nan"),
        }

    return evaluate


def _reference_params(name: str) -> tuple[dict[str, Any], str]:
    best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")) if BEST_PARAMS_PATH.exists() else {}
    if name in best:
        return best[name]["params"], "best_params.json"
    return {}, "padrão"


def _feasible(trial: optuna.trial.FrozenTrial) -> bool:
    return trial.state == optuna.trial.TrialState.COMPLETE and trial.user_attrs.get("constraint", [1.0])[0] <= 0


def save_lr_direct(name: str, study: optuna.Study) -> list[dict[str, Any]]:
    """Grava os ``LR_TOP_N`` melhores trials viáveis (AUC acima do piso) em ``lr_direto_<modelo>.json``."""
    ranked = sorted((t for t in study.trials if _feasible(t)),
                    key=lambda t: (t.value, t.user_attrs["auc"]), reverse=True)[:LR_TOP_N]
    rows = [
        {
            "trial_number": trial.number,
            "cv_auc": trial.user_attrs["auc"],
            **{key: trial.user_attrs[key] for key in ("score", "lr0", "inf", "holdout_lr", "holdout_lr0")},
            "params": trial.user_attrs.get("build_params", {}),
            "trial_params": trial.params,
        }
        for trial in ranked
    ]
    payload = {
        "study": study.study_name,
        **{key: study.user_attrs.get(key) for key in ("cv", "cura", "holdout", "rehearsals", "auc_floor")},
        "reference": study.user_attrs.get("reference"),
        "completed_trials": sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
        "updated": date.today().isoformat(),
        "top": rows,
    }
    lr_direct_path(name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows


def tune_lr_direct(
    names: list[str],
    features: pd.DataFrame,
    target: pd.Series,
    spec: FeatureSpec,
    settings: CVSettings,
    *,
    hours_per_model: float | None,
    n_trials: int | None,
    cura: int = THRESHOLD_TARGET_CURA,
    holdout: float = 0.25,
    rehearsals: int = 200,
    auc_margin: float = 0.003,
) -> None:
    """Maximiza P(LR− = 0) − P(LR− infinita) com a AUC restrita; Ctrl+C salva o que já rodou."""
    validate_model_dependencies(names)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for name in names:
        print(f"\n{'=' * 70}\n{name}: LR- direto (~{cura} 'cura', holdout {holdout:.0%}, "
              f"AUC >= referência - {auc_margin})\n{'=' * 70}", flush=True)
        storage = _storage()
        study_name = f"{name}{LR_STUDY_SUFFIX}"
        try:
            existing = len(optuna.load_study(study_name=study_name, storage=storage).trials)
        except KeyError:
            existing = 0
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=settings.cv_seed + existing, multivariate=True, group=True,
                n_startup_trials=TPE_STARTUP_TRIALS,
                constraints_func=lambda trial: trial.user_attrs.get("constraint", [1.0]),
            ),
        )
        expected = {"cv": {"folds": settings.folds, "repeats": settings.repeats, "cv_seed": settings.cv_seed,
                           "random_state": settings.random_state},
                    "cura": cura, "holdout": holdout, "rehearsals": rehearsals, "auc_margin": auc_margin}
        for key, value in expected.items():
            stored = study.user_attrs.get(key)
            if stored is None:
                study.set_user_attr(key, value)
            elif stored != value:
                raise ValueError(f"O estudo {study_name!r} foi criado com {key}={stored}, não {value}; use --fresh.")
        _requeue_interrupted_trial(study)

        evaluate = make_lr_evaluator(name, features, target, spec, settings,
                                     cura=cura, holdout=holdout, rehearsals=rehearsals)
        if "reference" not in study.user_attrs:
            params, source = _reference_params(name)
            print(f"  avaliando a referência ({source})...", flush=True)
            study.set_user_attr("reference", {"source": source, **evaluate(params)})
            study.set_user_attr("auc_floor", study.user_attrs["reference"]["auc"] - auc_margin)
        ref, floor = study.user_attrs["reference"], study.user_attrs["auc_floor"]
        print(f"  referência: AUC={ref['auc']:.4f} LR-=0 {ref['lr0']:.1%} inf {ref['inf']:.1%} "
              f"| piso de AUC {floor:.4f} | trials já no estudo: {len(study.trials)}", flush=True)

        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(name, trial)
            trial.set_user_attr("build_params", _jsonable(params))
            result = evaluate(params)
            for key, value in result.items():
                trial.set_user_attr(key, value)
            trial.set_user_attr("constraint", [floor - result["auc"]])
            return result["score"]

        def heartbeat(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            seconds = trial.duration.total_seconds() if trial.duration else float("nan")
            if trial.state != optuna.trial.TrialState.COMPLETE:
                print(f"  [{name}] trial {trial.number:>4} | [{trial.state.name}] | {seconds:6.1f}s", flush=True)
                return
            a = trial.user_attrs
            print(f"  [{name}] trial {trial.number:>4} | LR-=0 {a['lr0']:6.1%} inf {a['inf']:5.1%} "
                  f"| AUC={a['auc']:.4f}{'' if _feasible(trial) else ' (abaixo do piso)'} | {seconds:6.1f}s",
                  flush=True)

        start = time.time()
        try:
            study.optimize(objective, n_trials=n_trials,
                           timeout=None if hours_per_model is None else hours_per_model * 3600,
                           callbacks=[heartbeat], catch=(Exception,))
        except KeyboardInterrupt:
            print("\n[interrompido] salvando os melhores trials...", flush=True)
            raise
        finally:
            rows = save_lr_direct(name, study)
            print(f"\n  [{name}] {len(rows)} melhores trials viáveis ({(time.time() - start) / 60:.0f} min); "
                  f"holdout = linhas fora do objetivo, só para conferência:")
            print(f"    referência | LR-=0 {ref['lr0']:6.1%} inf {ref['inf']:5.1%} | AUC={ref['auc']:.4f} "
                  f"| holdout LR- {ref['holdout_lr']:.3f} (=0 em {ref['holdout_lr0']:.0%} das repetições)")
            for row in rows:
                print(f"    trial {row['trial_number']:>4} | LR-=0 {row['lr0']:6.1%} inf {row['inf']:5.1%} "
                      f"| AUC={row['cv_auc']:.4f} | holdout LR- {row['holdout_lr']:.3f} "
                      f"(=0 em {row['holdout_lr0']:.0%} das repetições)")
            print(f"  {lr_direct_path(name)}", flush=True)
