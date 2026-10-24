#!/usr/bin/env python3
"""Ajusta os hiperparâmetros dos modelos com Optuna (AUC-ROC em validação cruzada).

Exemplos:
    uv run python scripts/tune.py --names lightgbm --n-trials 100
    uv run python scripts/tune.py --names knn svm_rbf --n-trials 30 --no-prune

    # Orçamento compartilhado entre todos os modelos ajustáveis, retomável:
    uv run python scripts/tune.py --hours 8

    # Recomeçar do zero só os estudos indicados:
    uv run python scripts/tune.py --names catboost --hours 1 --fresh

    # Estudo separado (ex.: CV repetida), sem misturar com o anterior:
    uv run python scripts/tune.py --names lightgbm --repeats 3 --study-suffix " (cv-auc 5x3)"

    # Testar primeiro uma configuração conhecida (trial_params de best_params.json):
    uv run python scripts/tune.py --names lightgbm --seed-trial-json minha_config.json

    # Ver os melhores resultados sem rodar trials:
    uv run python scripts/tune.py --show

    # Reavaliar os 10 melhores trials de cada modelo em folds novos (5x3) e escolher por
    # eles, sem rodar novos trials (recomendado antes de adotar parâmetros):
    uv run python scripts/tune.py --n-trials 0 --recheck-top 10

Os melhores parâmetros vão para artifacts/tuning/best_params.json; para adotá-los,
copie ``params`` para os padrões de build_<modelo> em src/models/<modelo>.py. Com
``--recheck-top``, ``params`` é o vencedor da reavaliação (``selected_by="recheck"``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import optuna

from bootstrap import PROJECT_ROOT
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.tuning import (
    BEST_PARAMS_PATH,
    CV_SEED,
    STORAGE_PATH,
    STUDY_SUFFIX,
    TUNABLE_MODEL_NAMES,
    RECHECK_CV_SEED,
    RECHECK_REPEATS,
    CVSettings,
    delete_studies,
    print_results,
    recheck_top,
    tune,
    tune_all_adaptive,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--names",
        nargs="*",
        choices=TUNABLE_MODEL_NAMES,
        default=None,
        metavar="MODELO",
        help="Modelos a ajustar (padrão: todos menos dummy_classifier).",
    )
    parser.add_argument(
        "--train",
        default=str(PROJECT_ROOT / "data" / "final_treino_val.csv"),
        help="CSV rotulado de treinamento.",
    )
    parser.add_argument(
        "--n-trials", type=int, default=50, help="Trials por modelo (ignorado com --hours)."
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        help="Orçamento de horas compartilhado entre os modelos (agendador adaptativo).",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=60.0,
        help="Com --hours: tempo mínimo de trials para cada modelo que ainda não rodou.",
    )
    parser.add_argument("--folds", type=int, default=5, help="Folds estratificados por trial.")
    parser.add_argument("--repeats", type=int, default=1, help="Repetições da validação cruzada.")
    parser.add_argument(
        "--cv-seed", type=int, default=CV_SEED, help="Semente da partição dos folds do ajuste."
    )
    parser.add_argument(
        "--seed", type=int, default=RANDOM_STATE, help="Semente passada aos modelos (random_state)."
    )
    parser.add_argument(
        "--no-prune", action="store_true", help="Avalia todos os folds de todo trial, sem poda."
    )
    parser.add_argument(
        "--study-suffix",
        default=None,
        help="Sufixo do nome do estudo, para começar um estudo separado dos anteriores.",
    )
    parser.add_argument(
        "--fresh", action="store_true", help="Apaga os estudos dos modelos selecionados antes de começar."
    )
    parser.add_argument(
        "--seed-trial-json",
        default=None,
        help="JSON com parâmetros do Optuna (trial_params) a testar primeiro; exige um único modelo.",
    )
    parser.add_argument(
        "--show", action="store_true", help="Mostra os melhores resultados salvos e sai."
    )
    parser.add_argument(
        "--recheck-top",
        type=int,
        default=0,
        help="Depois do ajuste, reavalia os K melhores trials de cada modelo em folds novos (0 = não).",
    )
    parser.add_argument(
        "--recheck-repeats",
        type=int,
        default=RECHECK_REPEATS,
        help="Repetições da validação cruzada na reavaliação.",
    )
    parser.add_argument(
        "--recheck-seed",
        type=int,
        default=RECHECK_CV_SEED,
        help="Semente dos folds da reavaliação (diferente da do ajuste).",
    )
    return parser.parse_args()


def show(names: list[str], study_suffix: str | None) -> None:
    storage = f"sqlite:///{STORAGE_PATH.as_posix()}"
    if not STORAGE_PATH.exists():
        print("Nenhum estudo salvo ainda.")
        return
    existing = {summary.study_name for summary in optuna.get_all_study_summaries(storage)}
    suffix = STUDY_SUFFIX if study_suffix is None else study_suffix
    studies = {
        name: optuna.load_study(study_name=f"{name}{suffix}", storage=storage)
        for name in names
        if f"{name}{suffix}" in existing
    }
    print_results(studies)
    print(f"\nParâmetros completos: {BEST_PARAMS_PATH}")


def main() -> None:
    args = parse_args()
    names = list(args.names or TUNABLE_MODEL_NAMES)
    if args.show:
        show(names, args.study_suffix)
        return
    if args.folds < 2 or args.repeats < 1:
        raise ValueError("--folds deve ser no mínimo 2 e --repeats no mínimo 1.")
    if args.recheck_top and args.recheck_seed == args.cv_seed:
        raise ValueError("--recheck-seed deve ser diferente de --cv-seed: a reavaliação precisa de folds novos.")
    seed_trial_params = None
    if args.seed_trial_json:
        if len(names) != 1 or args.hours is not None:
            raise ValueError("--seed-trial-json exige exatamente um modelo em --names e não vale com --hours.")
        seed_trial_params = json.loads(Path(args.seed_trial_json).read_text(encoding="utf-8"))

    if args.fresh:
        delete_studies(names, args.study_suffix)

    features, target, spec = read_training_data(args.train)
    settings = CVSettings(
        folds=args.folds,
        repeats=args.repeats,
        cv_seed=args.cv_seed,
        random_state=args.seed,
        prune=not args.no_prune,
    )
    print(
        f"Ajuste: {len(names)} modelo(s), {len(features)} registros, "
        f"{args.folds} folds x {args.repeats}, poda {'desligada' if args.no_prune else 'ligada'}."
    )
    if args.n_trials == 0 and args.hours is None:
        pass  # só a reavaliação abaixo
    elif args.hours is not None:
        tune_all_adaptive(
            names,
            features,
            target,
            spec,
            settings,
            hours=args.hours,
            warmup_seconds=args.warmup_seconds,
            study_suffix=args.study_suffix,
        )
    else:
        tune(
            names,
            features,
            target,
            spec,
            settings,
            n_trials=args.n_trials,
            study_suffix=args.study_suffix,
            seed_trial_params=seed_trial_params,
        )
    if args.recheck_top > 0:
        recheck_top(
            names,
            features,
            target,
            spec,
            top_k=args.recheck_top,
            recheck_settings=CVSettings(
                folds=args.folds,
                repeats=args.recheck_repeats,
                cv_seed=args.recheck_seed,
                random_state=args.seed,
                prune=False,
            ),
            study_suffix=args.study_suffix,
        )
    print(f"\nEstudos: {STORAGE_PATH}\nMelhores parâmetros: {BEST_PARAMS_PATH}")


if __name__ == "__main__":
    main()
