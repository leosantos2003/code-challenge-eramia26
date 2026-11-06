#!/usr/bin/env python3
"""Ensaio de LR−: compara modelos, candidatos de Pareto, blends e regras de limiar.

Cada candidato (modelo + parâmetros) gera probabilidades OOF em folds que o ajuste
não usou (5x3, semente 7). Para cada repetição, sorteiam-se ``--splits`` divisões
estratificadas: o limiar é escolhido em 4.727 linhas (o "treino") e aplicado às
outras 1.605 (o tamanho do teste). Isso imita o dia do evento: limiar fixado sem os
rótulos do teste, LR− medida em 1.605 pacientes.

Regras de limiar ("cura" = prob abaixo do limiar):

- ``regra``: a anterior do projeto (menor LR− com especificidade OOF >= 2%, depois maior F1);
- ``fixo-k``: o limiar que deixa a fração k/1605 das linhas de escolha abaixo dele,
  ou seja, ~k "cura" esperados no teste (a regra atual do projeto, com k = 8);
- ``exato-k``: exatamente os k menores do próprio teste. Usa as probabilidades do
  teste (não os rótulos); o regulamento não diz se isso é permitido, então fica
  marcado com "*" e só vale depois de confirmado com a organização.

Saída: uma linha por candidato x regra, com LR− mediana e média, fração de LR− = 0
e infinita, nº mediano de "cura", F1 e quantas vezes a combinação venceu o
confronto (menor LR−, depois maior F1) entre todas. Grava
artifacts/rehearsal/lr_rehearsal.csv.

Exemplos:
    uv run python scripts/rehearse_lr.py --models lightgbm catboost xgboost tabpfn_finetuned
    uv run python scripts/rehearse_lr.py --models lightgbm catboost xgboost \\
        --blend catboost,xgboost,tabpfn_finetuned --pareto lightgbm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit

from bootstrap import PROJECT_ROOT
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.lr_tuning import lr_direct_path, pareto_path
from src.metrics import select_threshold
from src.models import make_model
from src.quiet import silenced
from src.tuning import BEST_PARAMS_PATH, RECHECK_CV_SEED, TUNABLE_MODEL_NAMES

TEST_SIZE = 1605
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "rehearsal"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=[], choices=TUNABLE_MODEL_NAMES, metavar="MODELO",
                        help="Modelos com os parâmetros de best_params.json.")
    parser.add_argument("--defaults", nargs="*", default=[], choices=TUNABLE_MODEL_NAMES, metavar="MODELO",
                        help="Modelos com os parâmetros padrão (referência).")
    parser.add_argument("--pareto", nargs="*", default=[], choices=TUNABLE_MODEL_NAMES, metavar="MODELO",
                        help="Candidatos da fronteira de Pareto de scripts/tune_lr.py.")
    parser.add_argument("--lr-direto", nargs="*", default=[], choices=TUNABLE_MODEL_NAMES, metavar="MODELO",
                        help="Melhores trials do ajuste --objective lr de scripts/tune_lr.py.")
    parser.add_argument("--lr-direto-top", type=int, default=5, help="Quantos trials de --lr-direto entram.")
    parser.add_argument("--pareto-window", type=float, default=0.002,
                        help="Só entram candidatos de Pareto até esta AUC abaixo do melhor da fronteira.")
    parser.add_argument("--blend", action="append", default=[], metavar="A,B,C",
                        help="Média dos logits de candidatos já listados (repetível).")
    parser.add_argument("--cura", nargs="*", type=int, default=[4, 6, 8, 12],
                        help="Valores de k das regras fixo-k e exato-k.")
    parser.add_argument("--no-exact", action="store_true", help="Não inclui as regras exato-k.")
    parser.add_argument("--splits", type=int, default=200, help="Divisões por repetição.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=RECHECK_CV_SEED, help="Semente dos folds OOF.")
    parser.add_argument("--train", default=str(PROJECT_ROOT / "data" / "final_treino_val.csv"))
    return parser.parse_args()


def candidates(args: argparse.Namespace) -> dict[str, tuple[str, dict]]:
    found: dict[str, tuple[str, dict]] = {}
    best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")) if BEST_PARAMS_PATH.exists() else {}
    for name in args.models:
        if name not in best:
            raise SystemExit(f"{name} não está em {BEST_PARAMS_PATH}.")
        found[name] = (name, best[name]["params"])
    for name in args.defaults:
        found[f"{name}@padrão"] = (name, {})
    for name in args.lr_direto:
        path = lr_direct_path(name)
        if not path.exists():
            raise SystemExit(f"{path} não existe; rode scripts/tune_lr.py --objective lr --names {name} antes.")
        for row in json.loads(path.read_text(encoding="utf-8"))["top"][: args.lr_direto_top]:
            found[f"{name}#lr{row['trial_number']}"] = (name, row["params"])
    for name in args.pareto:
        path = pareto_path(name)
        if not path.exists():
            raise SystemExit(f"{path} não existe; rode scripts/tune_lr.py --names {name} antes.")
        front = json.loads(path.read_text(encoding="utf-8"))["front"]
        top = max(row["cv_auc"] for row in front)
        for row in front:
            if row["cv_auc"] >= top - args.pareto_window:
                found[f"{name}#t{row['trial_number']}"] = (name, row["params"])
    return found


def oof_predictions(label: str, name: str, params: dict, features, target, spec, args) -> np.ndarray:
    """OOF por repetição (forma repeats x n), em cache por modelo, parâmetros e folds."""
    key = hashlib.sha1(json.dumps([name, params, args.seed, args.repeats], sort_keys=True, default=str)
                       .encode()).hexdigest()[:12]
    path = OUTPUT_DIR / "oof" / f"{label.replace('#', '_').replace('@', '_')}_{key}.npy"
    if path.exists():
        return np.load(path)
    start = time.perf_counter()
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed)
                  .split(features, target))
    oof = np.zeros((args.repeats, len(target)))
    for step, (train_index, valid_index) in enumerate(splits):
        with warnings.catch_warnings(), silenced():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = make_model(name, spec, RANDOM_STATE, **params)
            model.fit(features.iloc[train_index], target.iloc[train_index])
            oof[step // 5, valid_index] = model.predict_proba(features.iloc[valid_index])[:, 1]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, oof)
    print(f"  OOF {label}: {time.perf_counter() - start:.0f}s", flush=True)
    return oof


def lr_f1(y: np.ndarray, p: np.ndarray, threshold: float) -> tuple[float, float, int]:
    cura = p < threshold
    tn = int(((y == 0) & cura).sum())
    fn = int(((y == 1) & cura).sum())
    tp = int(((y == 1) & ~cura).sum())
    fp = int(((y == 0) & ~cura).sum())
    spec = tn / (tn + fp)
    lr = float("inf") if spec == 0 else (fn / (fn + tp)) / spec
    f1 = 2 * tp / (2 * tp + fp + fn)
    return lr, f1, tn + fn


def thresholds(rules: list[str], y_sel: np.ndarray, p_sel: np.ndarray, p_test: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    ordered_sel, ordered_test = np.sort(p_sel), np.sort(p_test)
    for rule in rules:
        if rule == "regra":
            out[rule] = select_threshold(y_sel, p_sel, rule="lr")[0]
        elif rule.startswith("fixo-"):
            k = int(rule.split("-")[1])
            out[rule] = float(ordered_sel[int(round(k / TEST_SIZE * len(p_sel)))])
        else:  # exato-k*
            k = int(rule.split("-")[1].rstrip("*"))
            out[rule] = float(ordered_test[k])
    return out


def main() -> None:
    args = parse_args()
    features, target, spec = read_training_data(args.train)
    y = target.to_numpy()
    found = candidates(args)
    if not found and not args.blend:
        raise SystemExit("Nada a ensaiar: use --models, --defaults, --pareto, --lr-direto e/ou --blend.")
    print(f"{len(found)} candidato(s): {', '.join(found)}", flush=True)
    oofs = {label: oof_predictions(label, name, params, features, target, spec, args) for label, (name, params) in found.items()}
    for blend in args.blend:
        parts = blend.split(",")
        missing = [part for part in parts if part not in oofs]
        if missing:
            raise SystemExit(f"--blend {blend}: {missing} não estão entre os candidatos (adicione em --models).")
        logits = [np.log(np.clip(oofs[p], 1e-6, 1 - 1e-6) / (1 - np.clip(oofs[p], 1e-6, 1 - 1e-6))) for p in parts]
        oofs["blend:" + "+".join(parts)] = 1 / (1 + np.exp(-np.mean(logits, axis=0)))

    rules = ["regra"] + [f"fixo-{k}" for k in args.cura] + ([] if args.no_exact else [f"exato-{k}*" for k in args.cura])
    combos = [(label, rule) for label in oofs for rule in rules]
    records = {combo: {"lr": [], "f1": [], "cura": []} for combo in combos}
    wins = {combo: 0 for combo in combos}
    for repeat in range(args.repeats):
        divider = StratifiedShuffleSplit(n_splits=args.splits, test_size=TEST_SIZE, random_state=1000 + repeat)
        for sel, test in divider.split(np.zeros(len(y)), y):
            results = {}
            for label, oof in oofs.items():
                p = oof[repeat]
                for rule, th in thresholds(rules, y[sel], p[sel], p[test]).items():
                    lr, f1, cura = lr_f1(y[test], p[test], th)
                    results[(label, rule)] = (lr, -f1)
                    records[(label, rule)]["lr"].append(lr)
                    records[(label, rule)]["f1"].append(f1)
                    records[(label, rule)]["cura"].append(cura)
            wins[min(results, key=results.get)] += 1

    total = args.repeats * args.splits
    rows = []
    for (label, rule), rec in records.items():
        lr = np.array(rec["lr"])
        finite = lr[np.isfinite(lr)]
        rows.append({
            "candidato": label,
            "regra": rule,
            "auc_oof": float(np.mean([roc_auc_score(y, oofs[label][r]) for r in range(args.repeats)])),
            "lr_mediana": float(np.median(lr)),
            "lr_media_finita": float(finite.mean()) if finite.size else float("inf"),
            "lr_zero": float(np.mean(lr == 0)),
            "lr_inf": float(np.mean(np.isinf(lr))),
            "cura_mediana": float(np.median(rec["cura"])),
            "f1": float(np.mean(rec["f1"])),
            "vitorias": wins[(label, rule)] / total,
        })
    table = pd.DataFrame(rows).sort_values(["lr_mediana", "lr_zero", "f1"], ascending=[True, False, False])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "lr_rehearsal.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(f"\n{total} ensaios por combinação (limiar em {len(y) - TEST_SIZE} linhas, LR- em {TEST_SIZE}):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n* exato-k usa as probabilidades do teste para o limiar; confirme com a organização antes de usar.")
    print(f"Tabela: {OUTPUT_DIR / 'lr_rehearsal.csv'}")


if __name__ == "__main__":
    main()
