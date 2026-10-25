#!/usr/bin/env python3
"""Avalia combinações (ensembles) das probabilidades OOF dos modelos treinados.

Lê ``artifacts/oof_<modelo>.csv`` (gerados por ``run_all.py``) e valida cada
combinador de ``src/ensembles.py`` por uma segunda validação cruzada repetida
sobre essas linhas: pesos, escolha dos ``k`` melhores modelos e meta-modelos são
ajustados só no treino de cada fold. A AUC é a do OOF agrupado de cada repetição,
média entre repetições; LR− e F1 usam a mesma regra de limiar dos modelos.

Grava ``artifacts/ensembles/ensembles.csv`` e, com ``--save``, ajusta o
combinador escolhido em todas as linhas OOF e salva
``artifacts/models/ensemble.joblib`` para o ``predict.py --ensemble``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold

from bootstrap import PROJECT_ROOT
from src.config import MODEL_NAMES
from src.ensembles import Combiner, Rule, TopK, _auc, combiner_catalog
from src.metrics import evaluate, select_threshold

TOP_K = (2, 3, 5, 8, 12, None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", default=str(PROJECT_ROOT / "artifacts"))
    parser.add_argument("--min-auc", type=float, default=0.70, help="AUC OOF mínima para entrar no conjunto.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11, help="Semente da validação de segundo nível.")
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--methods", nargs="*", default=None, help="Filtra combinadores pelo prefixo do nome.")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        choices=MODEL_NAMES,
        metavar="MODELO",
        help="Usa só estes modelos de base, todos juntos (sem escolha dos k melhores); "
        "grava ensembles_<modelos>.csv em vez da tabela completa.",
    )
    parser.add_argument(
        "--save",
        default=None,
        metavar="MÉTODO@K",
        help="Ajusta e salva este combinador (ex.: caruana:rank@12, k=all para todos).",
    )
    return parser.parse_args()


def load_oof(
    artifacts_dir: Path, min_auc: float, only: list[str] | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    columns: dict[str, np.ndarray] = {}
    target: np.ndarray | None = None
    for name in only or MODEL_NAMES:
        path = artifacts_dir / f"oof_{name}.csv"
        if name == "dummy_classifier" or not path.exists():
            continue
        frame = pd.read_csv(path)
        if target is None:
            target = frame["desfecho"].to_numpy(dtype=int)
        elif not np.array_equal(target, frame["desfecho"].to_numpy(dtype=int)):
            raise ValueError(f"oof_{name}.csv tem outra ordem de linhas.")
        if only or _auc(target, frame["prob_oof"].to_numpy()) >= min_auc:
            columns[name] = frame["prob_oof"].to_numpy(dtype=float)
    if target is None:
        raise FileNotFoundError("Nenhum oof_<modelo>.csv encontrado; rode scripts/run_all.py antes.")
    return pd.DataFrame(columns), target


def evaluate_combiner(
    label: str, combiner: Combiner, P: np.ndarray, y: np.ndarray, splits: list, repeats: int
) -> dict[str, object]:
    start = time.perf_counter()
    folds_per_repeat = len(splits) // repeats
    aucs, lrs, f1s = [], [], []
    for repeat in range(repeats):
        oof = np.zeros(len(y))
        for train, test in splits[repeat * folds_per_repeat : (repeat + 1) * folds_per_repeat]:
            model = clone(combiner).fit(P[train], y[train])
            oof[test] = model.predict(P[test])
        oof = np.clip(np.nan_to_num(oof, nan=0.5), 0, 1)
        threshold, _ = select_threshold(y, oof)
        metrics = evaluate(y, oof, threshold)
        aucs.append(metrics["auc_roc"])
        lrs.append(metrics["lr_negative"])
        f1s.append(metrics["f1"])
    return {
        "ensemble": label,
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "lr_negative": float(np.mean(lrs)),
        "f1": float(np.mean(f1s)),
        "seconds": time.perf_counter() - start,
    }


def build(method: str, k: int | None, catalog: dict) -> Combiner:
    return TopK(catalog[method](), k=k)


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts_dir)
    frame, y = load_oof(artifacts_dir, args.min_auc, args.only)
    if args.only and len(frame.columns) != len(args.only):
        missing = sorted(set(args.only) - set(frame.columns))
        raise SystemExit(f"Sem oof_<modelo>.csv para: {', '.join(missing)}.")
    top_k = (None,) if args.only else TOP_K
    P = frame.to_numpy()
    names = list(frame.columns)
    catalog = combiner_catalog(random_state=args.seed)

    if args.save:
        method, _, k_text = args.save.partition("@")
        k = None if k_text in {"", "all"} else int(k_text)
        model = build(method, k, catalog).fit(P, y)
        cv_summary = evaluate_combiner(args.save, build(method, k, catalog), P, y, _splits(args, y), args.repeats)
        fitted = model.predict(P)
        # O limiar vem das previsões de segundo nível (honestas), não do ajuste em tudo.
        cv_oof = _cv_predictions(build(method, k, catalog), P, y, _splits(args, y)[: args.folds])
        threshold, details = select_threshold(y, cv_oof)
        bundle = {
            "method": method,
            "k": k,
            "base_models": names,
            "selected_models": [names[j] for j in model.columns_],
            "combiner": model,
            "threshold": threshold,
            "threshold_details": details,
            "cv": cv_summary,
        }
        joblib.dump(bundle, artifacts_dir / "models" / "ensemble.joblib")
        summary = {key: value for key, value in bundle.items() if key != "combiner"}
        summary["in_sample_auc"] = _auc(y, fitted)
        (artifacts_dir / "ensemble.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
        return

    if args.only:
        print(f"{len(names)} modelos (--only): {', '.join(names)}")
    else:
        print(f"{len(names)} modelos com AUC OOF >= {args.min_auc}: {', '.join(names)}")
    splits = _splits(args, y)
    tasks: list[tuple[str, Combiner]] = []
    for name in names:
        single = TopK(Rule("mean"), k=None)
        tasks.append((f"single:{name}", _Fixed(names.index(name), single)))
    for method in catalog:
        if args.methods and not any(method.startswith(prefix) for prefix in args.methods):
            continue
        for k in top_k:
            tasks.append((f"{method}@{'all' if k is None else k}", build(method, k, catalog)))
    print(f"{len(tasks)} combinações x {len(splits)} folds...", flush=True)
    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(evaluate_combiner)(label, combiner, P, y, splits, args.repeats) for label, combiner in tasks
    )
    results = pd.DataFrame(rows)
    results["auc_rounded"] = results["auc_mean"].round(3)
    results = results.sort_values(["auc_mean", "lr_negative", "f1"], ascending=[False, True, False])
    output = artifacts_dir / "ensembles"
    output.mkdir(parents=True, exist_ok=True)
    filename = f"ensembles_{'+'.join(names)}.csv" if args.only else "ensembles.csv"
    results.to_csv(output / filename, index=False, float_format="%.6f")
    pd.set_option("display.width", 200)
    print(results.head(60).to_string(index=False))
    print(f"\nTabela completa: {(output / filename).resolve()}")


class _Fixed(Combiner):
    """Um único modelo de base (referência)."""

    def __init__(self, column: int, combiner: Combiner | None = None):
        self.column = column
        self.combiner = combiner

    def predict(self, P: np.ndarray) -> np.ndarray:
        return P[:, self.column]


def _splits(args: argparse.Namespace, y: np.ndarray) -> list:
    cv = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed)
    return list(cv.split(np.zeros(len(y)), y))


def _cv_predictions(combiner: Combiner, P: np.ndarray, y: np.ndarray, splits: list) -> np.ndarray:
    oof = np.zeros(len(y))
    for train, test in splits:
        oof[test] = clone(combiner).fit(P[train], y[train]).predict(P[test])
    return np.clip(oof, 0, 1)


if __name__ == "__main__":
    main()
