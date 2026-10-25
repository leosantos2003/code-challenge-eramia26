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
from sklearn.model_selection import RepeatedStratifiedKFold

from src.data import FeatureSpec
from src.models import make_model, suggest_params, validate_model_dependencies
from src.quiet import silenced
from src.tuning import TPE_STARTUP_TRIALS, TUNING_DIR, CVSettings, _jsonable, _requeue_interrupted_trial, _storage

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
