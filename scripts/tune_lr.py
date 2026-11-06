#!/usr/bin/env python3
"""Ajuste com dois objetivos (AUC-ROC e fundo do ranking, proxy da LR−); ver src/lr_tuning.py.

Estudos separados dos de AUC (sufixo " (auc+fundo)"); nada aqui altera
best_params.json. A fronteira de Pareto de cada modelo vai para
artifacts/tuning/pareto_<modelo>.json e é comparada no ensaio de LR−:

    uv run python scripts/tune_lr.py --names lightgbm --hours 6
    uv run python scripts/tune_lr.py --names catboost --hours 6
    uv run python scripts/rehearse_lr.py --pareto lightgbm catboost

Cada trial roda todos os folds (estudos multiobjetivo não têm poda).

Com ``--objective lr``, o objetivo passa a ser o próprio ensaio de LR− (fração de
ensaios com LR− = 0, menos a de LR− infinita), com a AUC restrita a no máximo
``--auc-margin`` abaixo da do modelo de best_params.json; estudo " (lr-direto)",
resultado em artifacts/tuning/lr_direto_<modelo>.json:

    uv run python scripts/tune_lr.py --objective lr --names lightgbm --hours 6
    uv run python scripts/rehearse_lr.py --models lightgbm --lr-direto lightgbm
"""

from __future__ import annotations

import argparse

from bootstrap import PROJECT_ROOT
from src.config import RANDOM_STATE, THRESHOLD_TARGET_CURA
from src.data import read_training_data
from src.lr_tuning import LR_STUDY_SUFFIX, STUDY_SUFFIX, tune_bi, tune_lr_direct
from src.tuning import CV_SEED, TUNABLE_MODEL_NAMES, CVSettings, delete_studies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--names", nargs="+", choices=TUNABLE_MODEL_NAMES, required=True, metavar="MODELO")
    parser.add_argument("--train", default=str(PROJECT_ROOT / "data" / "final_treino_val.csv"))
    parser.add_argument("--hours", type=float, default=None, help="Horas por modelo.")
    parser.add_argument("--n-trials", type=int, default=None, help="Trials por modelo.")
    parser.add_argument("--objective", choices=["fundo", "lr"], default="fundo",
                        help="fundo: AUC + AUC parcial do fundo (Pareto); lr: o ensaio de LR- com piso de AUC.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=None, help="Padrão: 2 (fundo) ou 4 (lr).")
    parser.add_argument("--cv-seed", type=int, default=CV_SEED)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--cura", type=int, default=THRESHOLD_TARGET_CURA, help="(lr) k da regra fixo-k.")
    parser.add_argument("--holdout", type=float, default=0.25,
                        help="(lr) Fração das linhas fora do objetivo, só para conferência.")
    parser.add_argument("--rehearsals", type=int, default=200, help="(lr) Ensaios por repetição.")
    parser.add_argument("--auc-margin", type=float, default=0.003,
                        help="(lr) Quanto a AUC pode ficar abaixo da do modelo de referência.")
    parser.add_argument("--fresh", action="store_true", help="Apaga os estudos deste objetivo desses modelos antes.")
    args = parser.parse_args()
    if args.hours is None and args.n_trials is None:
        parser.error("informe --hours e/ou --n-trials.")
    lr = args.objective == "lr"
    if args.fresh:
        delete_studies(args.names, LR_STUDY_SUFFIX if lr else STUDY_SUFFIX)
    features, target, spec = read_training_data(args.train)
    repeats = args.repeats if args.repeats is not None else (4 if lr else 2)
    settings = CVSettings(folds=args.folds, repeats=repeats, cv_seed=args.cv_seed,
                          random_state=args.seed, prune=False)
    try:
        if lr:
            tune_lr_direct(args.names, features, target, spec, settings, hours_per_model=args.hours,
                           n_trials=args.n_trials, cura=args.cura, holdout=args.holdout,
                           rehearsals=args.rehearsals, auc_margin=args.auc_margin)
        else:
            tune_bi(args.names, features, target, spec, settings, hours_per_model=args.hours,
                    n_trials=args.n_trials)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
