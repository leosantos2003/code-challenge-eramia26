#!/usr/bin/env python3
"""Ajuste conjunto dos membros do blend: um estudo Optuna para todos de uma vez.

Cada trial sorteia os hiperparâmetros de todos os membros (nomes prefixados,
"lightgbm.learning_rate" etc.), treina cada um em cada fold e mede a AUC da média
dos logits (``rule:logit_mean``, a regra do ensemble). Assim o Optuna pode preferir
membros individualmente piores que se complementam melhor.

O primeiro trial de um estudo novo parte dos ``trial_params`` atuais
(best_params.json). Como os espaços de busca mudaram depois (opções novas, faixas
refeitas), ele é só um ponto de partida próximo; a referência exata é a AUC da
configuração atual nos mesmos folds, calculada uma vez e guardada no estudo. Membros em ``--fixed`` ficam com os parâmetros atuais e não são
treinados a cada trial: suas previsões por fold são calculadas uma vez.

``--recheck-top K`` reavalia os K melhores trials (e a configuração atual) em folds
novos (5x3, semente 7). O resultado vai para artifacts/tuning/conjunto_<membros>.json,
que ``scripts/blend_search.py --joint`` usa no confronto direto.

Exemplos:
    uv run python scripts/tune_joint.py --hours 8
    uv run python scripts/tune_joint.py --fixed tabpfn_finetuned --hours 4
    uv run python scripts/tune_joint.py --n-trials 0 --recheck-top 10
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RepeatedStratifiedKFold

from bootstrap import PROJECT_ROOT
from src.blend_eval import fast_auc, logit
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.models import make_model, suggest_params, validate_model_dependencies
from src.quiet import silenced
from src.tuning import (
    BEST_PARAMS_PATH,
    CV_SEED,
    RECHECK_CV_SEED,
    RECHECK_REPEATS,
    TUNABLE_MODEL_NAMES,
    TUNING_DIR,
    CVSettings,
    _jsonable,
    delete_studies,
    open_study,
)

DEFAULT_MEMBERS = ("lightgbm", "tabpfn_finetuned", "xgboost")


class Prefixed:
    """Repassa ``suggest_*`` ao trial com o nome do membro na frente do parâmetro."""

    def __init__(self, trial: optuna.Trial, prefix: str) -> None:
        self._trial, self._prefix = trial, prefix

    def suggest_int(self, name: str, *args: Any, **kwargs: Any) -> int:
        return self._trial.suggest_int(f"{self._prefix}.{name}", *args, **kwargs)

    def suggest_float(self, name: str, *args: Any, **kwargs: Any) -> float:
        return self._trial.suggest_float(f"{self._prefix}.{name}", *args, **kwargs)

    def suggest_categorical(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return self._trial.suggest_categorical(f"{self._prefix}.{name}", *args, **kwargs)

    def __getattr__(self, attribute: str) -> Any:
        return getattr(self._trial, attribute)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", nargs="+", default=list(DEFAULT_MEMBERS), choices=TUNABLE_MODEL_NAMES,
                        metavar="MODELO", help="Membros do blend.")
    parser.add_argument("--fixed", nargs="*", default=[], choices=TUNABLE_MODEL_NAMES, metavar="MODELO",
                        help="Membros mantidos com os parâmetros de best_params.json (não ajustados).")
    parser.add_argument("--n-trials", type=int, default=None, help="Número de trials (sem limite com --hours).")
    parser.add_argument("--hours", type=float, default=None, help="Tempo de ajuste em horas.")
    parser.add_argument("--recheck-top", type=int, default=0, help="Reavalia os K melhores trials em folds novos.")
    parser.add_argument("--recheck-repeats", type=int, default=RECHECK_REPEATS)
    parser.add_argument("--fresh", action="store_true", help="Apaga o estudo conjunto antes de começar.")
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--train", default=str(PROJECT_ROOT / "data" / "final_treino_val.csv"))
    args = parser.parse_args()
    unknown = set(args.fixed) - set(args.members)
    if unknown:
        parser.error(f"--fixed {sorted(unknown)} não está em --members.")
    if len(args.fixed) == len(args.members):
        parser.error("Todos os membros estão em --fixed: não há o que ajustar.")
    return args


def study_base_name(members: list[str], fixed: list[str]) -> str:
    tuned = [m for m in members if m not in fixed]
    return "conjunto:" + "+".join(tuned) + ("|fixos:" + "+".join(fixed) if fixed else "")


def output_path(members: list[str], fixed: list[str]) -> Path:
    slug = "_".join(m for m in members if m not in fixed) + ("__fixos_" + "_".join(fixed) if fixed else "")
    return TUNING_DIR / f"conjunto_{slug}.json"


def predict_fold(name: str, params: dict, features, target, spec, train_index, valid_index, random_state: int) -> np.ndarray:
    with warnings.catch_warnings(), silenced():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = make_model(name, spec, random_state, **params)
        model.fit(features.iloc[train_index], target.iloc[train_index])
        return model.predict_proba(features.iloc[valid_index])[:, 1]



def blend_cv(
    params_by_member: dict[str, dict],
    splits: list,
    features,
    target,
    spec,
    random_state: int,
    fixed_logits: dict[str, list[np.ndarray]] | None = None,
    trial: optuna.Trial | None = None,
) -> float:
    """AUC média nos folds da média dos logits dos membros."""
    y = target.to_numpy()
    scores = []
    for step, (train_index, valid_index) in enumerate(splits):
        logits = [values[step] for values in (fixed_logits or {}).values()]
        for name, params in params_by_member.items():
            logits.append(logit(predict_fold(name, params, features, target, spec, train_index, valid_index, random_state)))
        scores.append(fast_auc(y[valid_index], np.mean(logits, axis=0)))
        if trial is not None:
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(scores))


def main() -> None:
    args = parse_args()
    members, fixed = list(args.members), list(args.fixed)
    tuned = [m for m in members if m not in fixed]
    validate_model_dependencies(members)
    best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    missing = [m for m in members if m not in best]
    if missing:
        raise SystemExit(f"{missing} não estão em {BEST_PARAMS_PATH}; ajuste-os antes com scripts/tune.py.")
    current = {m: best[m]["params"] for m in members}

    features, target, spec = read_training_data(args.train)
    base_name = study_base_name(members, fixed)
    if args.fresh:
        delete_studies([base_name])
    settings = CVSettings(folds=5, repeats=1, cv_seed=CV_SEED, random_state=RANDOM_STATE, prune=not args.no_prune)
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=CV_SEED).split(features, target))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = open_study(base_name, None, settings)
    print(f"Estudo {study.study_name!r}: ajustando {tuned}, fixos {fixed or '—'}, {len(study.trials)} trials já feitos.",
          flush=True)

    def fixed_fold_logits(fold_splits: list) -> dict[str, list[np.ndarray]]:
        out = {}
        for name in fixed:
            start = time.perf_counter()
            out[name] = [logit(predict_fold(name, current[name], features, target, spec, tr, va, RANDOM_STATE))
                         for tr, va in fold_splits]
            print(f"  previsões fixas de {name}: {time.perf_counter() - start:.0f}s", flush=True)
        return out

    if args.hours is not None or args.n_trials:
        fixed_logits = fixed_fold_logits(splits)
        if "atual_auc" not in study.user_attrs:
            print("  avaliando a configuração atual nos folds do ajuste...", flush=True)
            study.set_user_attr("atual_auc", blend_cv({m: current[m] for m in tuned}, splits, features, target, spec,
                                                      RANDOM_STATE, fixed_logits))
        reference = study.user_attrs["atual_auc"]
        print(f"  configuração atual: AUC={reference:.4f}", flush=True)
        if not study.trials:
            study.enqueue_trial(
                {f"{m}.{key}": value for m in tuned for key, value in best[m].get("trial_params", {}).items()},
                user_attrs={"semente": True},
            )

        def objective(trial: optuna.Trial) -> float:
            params = {m: suggest_params(m, Prefixed(trial, m)) for m in tuned}
            trial.set_user_attr("build_params", {m: _jsonable(p) for m, p in params.items()})
            return blend_cv(params, splits, features, target, spec, RANDOM_STATE, fixed_logits,
                            trial if settings.prune else None)

        def heartbeat(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            best_value = max(t.value for t in done) if done else float("nan")
            seconds = trial.duration.total_seconds() if trial.duration else float("nan")
            if trial.state == optuna.trial.TrialState.COMPLETE:
                score = f"AUC={trial.value:.4f}" + (" (semente)" if trial.user_attrs.get("semente") else "")
            else:
                score = f"[{trial.state.name}]"
            print(f"  trial {trial.number:>4} | {score} | melhor={best_value:.4f} | atual={reference:.4f} "
                  f"| {seconds:6.1f}s", flush=True)

        try:
            study.optimize(objective, n_trials=args.n_trials,
                           timeout=None if args.hours is None else args.hours * 3600,
                           callbacks=[heartbeat], catch=(Exception,))
        except KeyboardInterrupt:
            print("\n[interrompido]", flush=True)

    completed = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
                       key=lambda t: t.value, reverse=True)
    if not completed:
        print("Nenhum trial completo ainda.")
        return

    def full_params(trial: optuna.trial.FrozenTrial) -> dict[str, dict]:
        return {m: (trial.user_attrs["build_params"][m] if m in tuned else current[m]) for m in members}

    recheck: dict[str, Any] | None = None
    if args.recheck_top:
        cache_key = f"recheck_cv{RECHECK_CV_SEED}_5x{args.recheck_repeats}"
        cache: dict[str, float] = dict(study.user_attrs.get(cache_key, {}))
        recheck_splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=args.recheck_repeats,
                                                      random_state=RECHECK_CV_SEED).split(features, target))
        seen, candidates = set(), []
        for trial in completed:
            key = json.dumps(trial.user_attrs.get("build_params"), sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                candidates.append(trial)
            if len(candidates) == args.recheck_top:
                break
        print(f"\nReavaliando a configuração atual e {len(candidates)} trials em {cache_key}...", flush=True)

        def cached(key: str, params: dict[str, dict]) -> float:
            if key not in cache:
                cache[key] = blend_cv(params, recheck_splits, features, target, spec, RANDOM_STATE)
                study.set_user_attr(cache_key, cache)
            return cache[key]

        reference = cached("atual", current)
        print(f"  atual      | reavaliação={reference:.4f}", flush=True)
        rows = []
        for trial in candidates:
            auc = cached(str(trial.number), full_params(trial))
            rows.append({"trial_number": trial.number, "tuning_auc": trial.value, "recheck_auc": auc,
                         "params": full_params(trial)})
            print(f"  trial {trial.number:>4} | ajuste={trial.value:.4f} | reavaliação={auc:.4f} "
                  f"({auc - reference:+.4f} vs atual)", flush=True)
        recheck = {"cv": {"folds": 5, "repeats": args.recheck_repeats, "cv_seed": RECHECK_CV_SEED},
                   "reference_auc": reference, "rows": sorted(rows, key=lambda r: r["recheck_auc"], reverse=True)}

    path = output_path(members, fixed)
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    summary = {
        "members": members,
        "fixed": fixed,
        "study": study.study_name,
        "completed_trials": len(completed),
        "updated": date.today().isoformat(),
        "reference_tuning_auc": study.user_attrs.get("atual_auc"),
        "top": [{"trial_number": t.number, "tuning_auc": t.value, "params": full_params(t)} for t in completed[:20]],
        "recheck": recheck if recheck is not None else previous.get("recheck"),
    }
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    atual = study.user_attrs.get("atual_auc")
    print(f"\nMelhor AUC de ajuste: {completed[0].value:.4f} (trial {completed[0].number}); "
          f"configuração atual nos mesmos folds: {'—' if atual is None else f'{atual:.4f}'}")
    print(f"Resumo: {path}")


if __name__ == "__main__":
    main()
