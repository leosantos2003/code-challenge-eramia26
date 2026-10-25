#!/usr/bin/env python3
"""Ajuste com dois objetivos (AUC-ROC e fundo do ranking, proxy da LR−); ver src/lr_tuning.py.

Estudos separados dos de AUC (sufixo " (auc+fundo)"); nada aqui altera
best_params.json. A fronteira de Pareto de cada modelo vai para
artifacts/tuning/pareto_<modelo>.json e é comparada no ensaio de LR−:

    uv run python scripts/tune_lr.py --names lightgbm --hours 6
    uv run python scripts/tune_lr.py --names catboost --hours 6
    uv run python scripts/rehearse_lr.py --pareto lightgbm catboost

Cada trial roda todos os folds (estudos multiobjetivo não têm poda).
"""

from __future__ import annotations

import argparse

from bootstrap import PROJECT_ROOT
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.lr_tuning import STUDY_SUFFIX, tune_bi
from src.tuning import CV_SEED, TUNABLE_MODEL_NAMES, CVSettings, delete_studies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--names", nargs="+", choices=TUNABLE_MODEL_NAMES, required=True, metavar="MODELO")
    parser.add_argument("--train", default=str(PROJECT_ROOT / "data" / "final_treino_val.csv"))
    parser.add_argument("--hours", type=float, default=None, help="Horas por modelo.")
    parser.add_argument("--n-trials", type=int, default=None, help="Trials por modelo.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cv-seed", type=int, default=CV_SEED)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--fresh", action="store_true", help="Apaga os estudos (auc+fundo) desses modelos antes.")
    args = parser.parse_args()
    if args.hours is None and args.n_trials is None:
        parser.error("informe --hours e/ou --n-trials.")
    if args.fresh:
        delete_studies(args.names, STUDY_SUFFIX)
    features, target, spec = read_training_data(args.train)
    settings = CVSettings(folds=args.folds, repeats=args.repeats, cv_seed=args.cv_seed,
                          random_state=args.seed, prune=False)
    try:
        tune_bi(args.names, features, target, spec, settings, hours_per_model=args.hours, n_trials=args.n_trials)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
