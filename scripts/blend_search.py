#!/usr/bin/env python3
"""Busca de blend: combina candidatos de cada membro e confronta com o blend atual.

Para cada membro entram os parâmetros atuais (best_params.json) e os melhores trials
do seu estudo (primeiro os reavaliados em folds novos, depois os de maior AUC de
ajuste). As previsões OOF (10 repetições de 5 folds, semente 7) ficam no cache de
``scripts/rehearse_lr.py``. Toda combinação de um candidato por membro vira um blend
pela média dos logits, e cada blend é confrontado com o blend atual pela chave
completa do ranking (faixa de AUC, LR−, F1; ``src/blend_eval.py``), com ~k "cura".

Escolha e conferência usam pacientes diferentes: os testes sorteados para escolher
saem da metade A dos pacientes, e os da conferência, da metade B. Critério fixado
antes: adotar um blend só se ele vencer o atual na metade B em pelo menos 7 das 10
repetições.

``--joint`` acrescenta os trios reavaliados de ``scripts/tune_joint.py``; ``--pareto``, a
fronteira AUC+fundo de ``scripts/tune_lr.py``; ``--top-per`` muda o número de candidatos
de um membro (ex.: muitos para os modelos rápidos, 1 para o TabPFN ajustado).
``--reference`` muda o blend a ser batido, para testar um membro a mais (ex.: os blends de
quatro membros contra o atual de três).

Exemplos:
    uv run python scripts/blend_search.py
    uv run python scripts/blend_search.py --top 5 --k 10
    uv run python scripts/blend_search.py --top-per lightgbm=60 xgboost=60 tabpfn_finetuned=1 --pareto lightgbm
    uv run python scripts/blend_search.py --members lightgbm tabpfn_finetuned xgboost catboost         --reference lightgbm tabpfn_finetuned xgboost --top-per lightgbm=1 tabpfn_finetuned=1 xgboost=1
    uv run python scripts/blend_search.py --joint artifacts/tuning/conjunto_lightgbm_tabpfn_finetuned_xgboost.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, cpu_count, delayed

from bootstrap import PROJECT_ROOT
from rehearse_lr import OUTPUT_DIR, oof_predictions
from src.blend_eval import fast_auc, logit_mean, patient_halves, reference_keys_for, test_draws, win_rates
from src.data import read_training_data
from src.lr_tuning import pareto_path
from src.tuning import BEST_PARAMS_PATH, RECHECK_CV_SEED, RECHECK_REPEATS, STORAGE_PATH, STUDY_SUFFIX, TUNABLE_MODEL_NAMES

WIN_REPEATS_NEEDED = 7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", nargs="+", default=["lightgbm", "tabpfn_finetuned", "xgboost"],
                        choices=TUNABLE_MODEL_NAMES, metavar="MODELO")
    parser.add_argument("--top", type=int, default=10, help="Candidatos por membro (inclui os parâmetros atuais).")
    parser.add_argument("--top-per", nargs="*", default=[], metavar="MODELO=N",
                        help="Candidatos de um membro, no lugar de --top.")
    parser.add_argument("--pareto", nargs="*", default=[], choices=TUNABLE_MODEL_NAMES, metavar="MODELO",
                        help="Acrescenta a fronteira de Pareto (AUC+fundo) do membro.")
    parser.add_argument("--reference", nargs="+", default=None, choices=TUNABLE_MODEL_NAMES, metavar="MODELO",
                        help="Membros do blend a ser batido, com os parâmetros atuais (padrão: --members).")
    parser.add_argument("--joint", nargs="*", default=[], help="JSONs de scripts/tune_joint.py.")
    parser.add_argument("--joint-top", type=int, default=10, help="Trios reavaliados de cada --joint.")
    parser.add_argument("--k", type=int, default=10, help="~k \"cura\" no teste (regra fixo-k).")
    parser.add_argument("--confirm", type=int, default=10, help="Quantos melhores na metade A são conferidos na B.")
    parser.add_argument("--repeats", type=int, default=10, help="Repetições OOF.")
    parser.add_argument("--splits", type=int, default=200, help="Sorteios de teste por repetição e metade.")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--train", default=str(PROJECT_ROOT / "data" / "final_treino_val.csv"))
    args = parser.parse_args()
    try:
        args.top_per = {name: int(n) for name, n in (item.split("=") for item in args.top_per)}
    except ValueError:
        raise SystemExit("--top-per espera MODELO=N, ex.: lightgbm=60.")
    unknown = (set(args.top_per) | set(args.pareto) | set(args.reference or [])) - set(args.members)
    if unknown:
        raise SystemExit(f"{sorted(unknown)} não estão em --members {args.members}.")
    if any(n < 1 for n in args.top_per.values()):
        raise SystemExit("--top-per: N >= 1 (1 = só os parâmetros atuais).")
    return args


def params_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True, default=str)


def member_candidates(name: str, best: dict, top: int) -> list[tuple[str, dict]]:
    """[(rótulo, parâmetros)]: os atuais primeiro, depois reavaliados, depois por AUC de ajuste."""
    found = [(name, best[name]["params"])]
    seen = {params_key(best[name]["params"])}
    storage = f"sqlite:///{STORAGE_PATH.as_posix()}"
    try:
        study = optuna.load_study(study_name=f"{name}{STUDY_SUFFIX}", storage=storage)
    except KeyError:
        return found
    rechecked = study.user_attrs.get(f"recheck_cv{RECHECK_CV_SEED}_5x{RECHECK_REPEATS}", {})
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and "build_params" in t.user_attrs]
    ordered = sorted(completed, key=lambda t: (str(t.number) not in rechecked,
                                               -rechecked.get(str(t.number), 0.0), -t.value))
    for trial in ordered:
        if len(found) == top:
            break
        key = params_key(trial.user_attrs["build_params"])
        if key not in seen:
            seen.add(key)
            found.append((f"{name}#t{trial.number}", trial.user_attrs["build_params"]))
    return found


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    features, target, spec = read_training_data(args.train)
    y = target.to_numpy()
    best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    oof_args = SimpleNamespace(seed=RECHECK_CV_SEED, repeats=args.repeats)

    oofs: dict[str, np.ndarray] = {}
    by_params: dict[tuple[str, str], str] = {}

    def add(label: str, name: str, params: dict) -> str:
        """Calcula (ou lê do cache) a OOF; parâmetros repetidos reaproveitam o rótulo."""
        key = (name, params_key(params))
        if key not in by_params:
            by_params[key] = label
            oofs[label] = oof_predictions(label, name, params, features, target, spec, oof_args)
        return by_params[key]

    pools: dict[str, list[str]] = {}
    for name in args.members:
        found = member_candidates(name, best, args.top_per.get(name, args.top))
        if name in args.pareto:
            path = pareto_path(name)
            if not path.exists():
                raise SystemExit(f"{path} não existe; rode scripts/tune_lr.py --names {name} antes.")
            found += [(f"{name}#p{row['trial_number']}", row["params"])
                      for row in json.loads(path.read_text(encoding="utf-8"))["front"]]
        pools[name] = list(dict.fromkeys(add(label, name, params) for label, params in found))
        print(f"{name}: {len(pools[name])} candidato(s)", flush=True)
    combos = {tuple(c) for c in itertools.product(*(pools[m] for m in args.members))}
    for path in args.joint:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if list(data["members"]) != list(args.members):
            raise SystemExit(f"{path}: membros {data['members']} diferentes de --members {args.members}.")
        rows = (data.get("recheck") or {}).get("rows") or data["top"]
        for row in rows[: args.joint_top]:
            combos.add(tuple(add(f"{m}#c{row['trial_number']}", m, row["params"][m]) for m in args.members))
    reference = tuple(args.reference or args.members)
    combos.discard(reference)
    combos = sorted(combos)
    print(f"{len(combos)} combinação(ões) contra o blend atual {'+'.join(reference)}, ~{args.k} \"cura\".", flush=True)

    first_half, second_half = patient_halves(y)
    draws = {half: [test_draws(y, pool, r, args.splits) for r in range(args.repeats)]
             for half, pool in (("A", first_half), ("B", second_half))}
    reference_blend = logit_mean(*(oofs[m] for m in reference))
    ref_keys = {half: reference_keys_for(y, reference_blend, d, args.k) for half, d in draws.items()}

    def scores(chunk: list[tuple[str, ...]], half: str) -> list[np.ndarray]:
        return [win_rates(y, logit_mean(*(oofs[label] for label in combo)), reference_blend, draws[half], args.k,
                          ref_keys[half]) for combo in chunk]

    def run(chosen: list[tuple[str, ...]], half: str) -> list[np.ndarray]:
        """Um bloco de combinações por processo: os dados são enviados uma vez por bloco."""
        jobs = min(len(chosen), cpu_count() if args.n_jobs < 0 else args.n_jobs)
        chunks = [chosen[i::jobs] for i in range(jobs)]
        results = Parallel(n_jobs=jobs)(delayed(scores)(chunk, half) for chunk in chunks)
        by_combo = {c: r for chunk, rs in zip(chunks, results) for c, r in zip(chunk, rs)}
        return [by_combo[c] for c in chosen]

    half_a = run(combos, "A")
    auc = {c: float(np.mean([fast_auc(y, logit_mean(*(oofs[l][r] for l in c))) for r in range(args.repeats)]))
           for c in combos}
    reference_auc = float(np.mean([fast_auc(y, reference_blend[r]) for r in range(args.repeats)]))
    table = pd.DataFrame({"combinacao": [" + ".join(c) for c in combos], "auc_oof": [auc[c] for c in combos],
                          "vitoria_A": [float(np.mean(v)) for v in half_a]})
    table = table.sort_values("vitoria_A", ascending=False).reset_index(drop=True)

    chosen = [combos[i] for i in np.argsort([-float(np.mean(v)) for v in half_a])[: args.confirm]]
    half_b = run(chosen, "B")
    confirm = pd.DataFrame([{
        "combinacao": " + ".join(c),
        "auc_oof": auc[c],
        "vitoria_A": float(np.mean(half_a[combos.index(c)])),
        "vitoria_B": float(np.mean(v)),
        "repeticoes_B": f"{int((v > 50).sum())}/{int((v < 50).sum())}",
        "passa": bool((v > 50).sum() >= WIN_REPEATS_NEEDED),
    } for c, v in zip(chosen, half_b)])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "blend_search.csv", index=False, float_format="%.4f")
    params_of = {label: (name, json.loads(key)) for (name, key), label in by_params.items()}
    (OUTPUT_DIR / "blend_search.json").write_text(json.dumps({
        "reference": list(reference), "reference_auc": reference_auc, "k": args.k,
        "repeats": args.repeats, "splits": args.splits, "rule": f">= {WIN_REPEATS_NEEDED} de {args.repeats} repetições na metade B",
        "confirmed": [{**row, "params": {params_of[l][0]: params_of[l][1] for l in row["combinacao"].split(" + ")}}
                      for row in confirm.to_dict("records")],
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    print(f"\nBlend atual: AUC OOF {reference_auc:.4f}. Vitória (%) contra ele; 50 = empate.")
    print(f"\nMelhores na metade A (de {len(combos)}):")
    print(table.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nConferência na metade B (critério: vencer em >= {WIN_REPEATS_NEEDED} de {args.repeats} repetições):")
    print(confirm.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nTabelas: {OUTPUT_DIR / 'blend_search.csv'} e {OUTPUT_DIR / 'blend_search.json'}")


if __name__ == "__main__":
    main()
