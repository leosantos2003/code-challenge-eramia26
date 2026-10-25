"""Ajuste de hiperparâmetros com Optuna (TPE), um estudo por modelo.

Cada trial sorteia os hiperparâmetros de ``suggest_<modelo>_params``, monta o
pipeline com ``make_model`` e é avaliado pela AUC-ROC média de uma validação
cruzada estratificada (opcionalmente repetida). A partição dos folds usa uma
semente própria (``cv_seed``), diferente da usada por ``train.py``, para que a
comparação final dos modelos não reutilize exatamente os mesmos folds. Ainda
assim os dados são os mesmos: a AUC do melhor trial é otimista, e a comparação
honesta continua sendo o ``train.py`` com os parâmetros escolhidos.

Os estudos ficam em SQLite (``STORAGE_PATH``) e podem ser retomados. Ao final,
``BEST_PARAMS_PATH`` recebe, por modelo, os argumentos de ``build_<modelo>``
do melhor trial, a AUC obtida e a AUC da configuração atual (baseline). Para
adotar um resultado, copie ``params`` para os padrões de ``build_<modelo>``.

Dois modos:

- ``tune``: um modelo por vez, com número de trials e/ou tempo por modelo;
- ``tune_all_adaptive``: um orçamento de horas compartilhado entre modelos;
  depois de um aquecimento, cada novo trial vai para o modelo com maior
  prioridade (ganho recente por segundo de trial).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from optuna.exceptions import ExperimentalWarning
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from src.config import MODEL_NAMES, RANDOM_STATE
from src.data import FeatureSpec
from src.models import make_model, suggest_params, validate_model_dependencies
from src.quiet import silenced

# multivariate/group do TPE ainda são marcados como experimentais no Optuna.
warnings.filterwarnings("ignore", category=ExperimentalWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TUNING_DIR = PROJECT_ROOT / "artifacts" / "tuning"
STORAGE_PATH = TUNING_DIR / "optuna_studies.db"
BEST_PARAMS_PATH = TUNING_DIR / "best_params.json"

STUDY_SUFFIX = " (cv-auc)"
CV_SEED = 42
# O baseline não tem hiperparâmetros a ajustar.
TUNABLE_MODEL_NAMES = tuple(name for name in MODEL_NAMES if name != "dummy_classifier")

# Poda: depois de 8 trials completos, um trial cuja média parcial de AUC fique entre
# os 25% piores dos anteriores no mesmo fold é interrompido (a partir do 2º fold).
# Com a mediana, perto do ótimo quase todos os trials são bons e a média de 2 folds
# (desvio de ~0,03 entre folds) é ruidosa demais para separá-los: o melhor podia
# ser podado. O quartil inferior ainda corta a maior parte do tempo gasto em trials ruins.
# Atenção: no Optuna, ``PercentilePruner(p)`` *mantém* os ``p``% melhores. Para podar
# os 25% piores, p = 75. Até 25/10/2026 o valor era 25, que podava 75% dos trials,
# inclusive bons (parciais de 0,741 eram cortados com o melhor completo em 0,735).
PRUNER_PERCENTILE = 75.0
PRUNER_STARTUP_TRIALS = 8
PRUNER_WARMUP_STEPS = 1

# TPE multivariado e agrupado: modela a dependência entre hiperparâmetros (taxa de
# aprendizado x número de árvores) e trata os ramos condicionais (DART, lossguide,
# tipo de bootstrap) como subespaços próprios. Com 20+ hiperparâmetros por modelo,
# os primeiros 20 trials são aleatórios.
TPE_STARTUP_TRIALS = 20

# Reavaliação: os melhores trials do ajuste são reavaliados em folds novos, com mais
# repetições, e o vencedor é escolhido por essa AUC. Com diferenças de ~0,002 entre
# boas configurações, o melhor trial de centenas tende a ser o que teve sorte nos
# folds do ajuste (maldição do vencedor); a reavaliação corrige esse otimismo.
RECHECK_CV_SEED = 7
RECHECK_REPEATS = 3

# Agendador adaptativo: janela do "ganho recente", piso de prioridade e
# decaimento por trials sem melhora, para um modelo barato e estagnado não
# monopolizar o orçamento.
RECENT_GAIN_WINDOW = 10
PRIORITY_EPSILON = 1e-4
PLATEAU_DECAY_TRIALS = 50
SUMMARY_EVERY_SECONDS = 300


@dataclass(frozen=True)
class CVSettings:
    folds: int = 5
    repeats: int = 1
    cv_seed: int = CV_SEED
    random_state: int = RANDOM_STATE
    prune: bool = True


def _jsonable(params: dict[str, Any]) -> dict[str, Any]:
    """Tuplas (ex.: camadas do MLP) viram listas para caber no JSON."""
    return {key: list(value) if isinstance(value, tuple) else value for key, value in params.items()}


def make_evaluator(
    name: str, features: pd.DataFrame, target: pd.Series, spec: FeatureSpec, settings: CVSettings
) -> Callable[[dict[str, Any], optuna.Trial | None], float]:
    """Devolve ``evaluate(params, trial)``: AUC média nos folds, com poda opcional."""
    splitter = RepeatedStratifiedKFold(
        n_splits=settings.folds, n_repeats=settings.repeats, random_state=settings.cv_seed
    )
    splits = list(splitter.split(features, target))

    def evaluate(params: dict[str, Any], trial: optuna.Trial | None = None) -> float:
        scores = []
        for step, (train_index, valid_index) in enumerate(splits):
            with warnings.catch_warnings(), silenced():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = make_model(name, spec, settings.random_state, **params)
                model.fit(features.iloc[train_index], target.iloc[train_index])
                probability = model.predict_proba(features.iloc[valid_index])[:, 1]
            scores.append(roc_auc_score(target.iloc[valid_index], probability))
            if trial is not None and settings.prune:
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(scores))

    return evaluate


def make_objective(
    name: str, evaluate: Callable[[dict[str, Any], optuna.Trial | None], float]
) -> Callable[[optuna.Trial], float]:
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(name, trial)
        # trial.params traz os nomes do Optuna (inclui auxiliares como
        # bound_depth); guardamos também os argumentos prontos para build_<modelo>.
        trial.set_user_attr("build_params", _jsonable(params))
        return evaluate(params, trial)

    return objective


def _storage() -> optuna.storages.RDBStorage:
    """SQLite compartilhado; o tempo de espera por trava permite rodar dois processos
    ao mesmo tempo (por exemplo, modelos de GPU e de CPU em paralelo)."""
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            return optuna.storages.RDBStorage(
                f"sqlite:///{STORAGE_PATH.as_posix()}",
                engine_kwargs={"connect_args": {"timeout": 60}},
            )
        except Exception as error:  # noqa: BLE001
            # Dois processos criando o banco novo ao mesmo tempo: o segundo vê
            # "table ... already exists"; basta esperar o primeiro terminar.
            if "already exists" not in str(error) or attempt == 4:
                raise
            time.sleep(1 + attempt)
    raise RuntimeError("inalcançável")


def _study_name(name: str, study_suffix: str | None) -> str:
    return f"{name}{STUDY_SUFFIX if study_suffix is None else study_suffix}"


def delete_studies(names: list[str], study_suffix: str | None = None) -> None:
    """Apaga só os estudos dos modelos indicados; os demais continuam no banco."""
    storage = _storage()
    existing = {summary.study_name for summary in optuna.get_all_study_summaries(storage)}
    for name in names:
        study_name = _study_name(name, study_suffix)
        if study_name in existing:
            optuna.delete_study(study_name=study_name, storage=storage)
            print(f"  estudo apagado: {study_name}", flush=True)


def _requeue_interrupted_trial(study: optuna.Study) -> None:
    """Um Ctrl+C marca o trial em andamento como FAIL e descarta seus parâmetros.
    Recolocá-los na fila faz a próxima execução (mesmo em outro processo)
    testá-los antes de sortear novos, sem perder o tempo já investido."""
    if study.trials and study.trials[-1].state == optuna.trial.TrialState.FAIL:
        print(f"  repetindo os parâmetros do trial {study.trials[-1].number} interrompido", flush=True)
        study.enqueue_trial(study.trials[-1].params)


def open_study(name: str, study_suffix: str | None, settings: CVSettings) -> optuna.Study:
    storage = _storage()
    study_name = _study_name(name, study_suffix)
    try:
        existing_trials = len(optuna.load_study(study_name=study_name, storage=storage).trials)
    except KeyError:
        existing_trials = 0
    pruner = (
        optuna.pruners.PercentilePruner(
            PRUNER_PERCENTILE,
            n_startup_trials=PRUNER_STARTUP_TRIALS,
            n_warmup_steps=PRUNER_WARMUP_STEPS,
        )
        if settings.prune
        else optuna.pruners.NopPruner()
    )
    # Semente deslocada pelos trials já feitos: retomar não repete os mesmos sorteios iniciais.
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=settings.cv_seed + existing_trials,
            multivariate=True,
            group=True,
            n_startup_trials=TPE_STARTUP_TRIALS,
        ),
        pruner=pruner,
    )
    for key, value in {
        "folds": settings.folds,
        "repeats": settings.repeats,
        "cv_seed": settings.cv_seed,
        "random_state": settings.random_state,
    }.items():
        stored = study.user_attrs.get(key)
        if stored is None:
            study.set_user_attr(key, value)
        elif stored != value:
            raise ValueError(
                f"O estudo {study_name!r} foi criado com {key}={stored}, não {value}. "
                "Misturar avaliações diferentes num estudo confunde o TPE: use outro "
                "--study-suffix ou --fresh."
            )
    _requeue_interrupted_trial(study)
    return study


def ensure_baseline(study: optuna.Study, name: str, evaluate: Callable[..., float]) -> float:
    """AUC da configuração atual (padrões de build_<modelo>), calculada uma vez por estudo."""
    if "baseline_auc" not in study.user_attrs:
        print(f"  [{name}] avaliando a configuração atual (baseline)...", flush=True)
        study.set_user_attr("baseline_auc", evaluate({}))
    return float(study.user_attrs["baseline_auc"])


def _completed(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    return [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]


def _trial_line(name: str, trial: optuna.trial.FrozenTrial, best: float | None, seconds: float) -> str:
    if trial.state == optuna.trial.TrialState.COMPLETE:
        score = f"AUC={trial.value:.4f}"
    elif trial.state == optuna.trial.TrialState.PRUNED and trial.intermediate_values:
        # Média só dos folds avaliados antes da poda: não é comparável ao melhor AUC.
        last_step = max(trial.intermediate_values)
        score = f"podado no fold {last_step + 1} (parcial={trial.intermediate_values[last_step]:.4f})"
    else:
        score = f"[{trial.state.name}]"
    best_text = f"{best:.4f}" if best is not None else "—"
    return (
        f"  [{name}] trial {trial.number:>4} | {score} | melhor={best_text} "
        f"| {seconds:6.1f}s | {trial.user_attrs.get('build_params', trial.params)}"
    )


def save_best_params(studies: dict[str, optuna.Study], path: Path = BEST_PARAMS_PATH) -> None:
    """Atualiza o JSON de melhores parâmetros só para os modelos com trial completo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name, study in studies.items():
        completed = _completed(study)
        if not completed:
            continue
        best = study.best_trial
        baseline = study.user_attrs.get("baseline_auc")
        results[name] = {
            "cv_auc": best.value,
            "baseline_cv_auc": baseline,
            "gain": None if baseline is None else best.value - baseline,
            "params": best.user_attrs.get("build_params", {}),
            "trial_params": best.params,
            "trial_number": best.number,
            "completed_trials": len(completed),
            "study": study.study_name,
            "cv": {key: study.user_attrs.get(key) for key in ("folds", "repeats", "cv_seed", "random_state")},
            "selected_by": "tuning",
            "updated": date.today().isoformat(),
        }
    ordered = dict(sorted(results.items(), key=lambda item: item[1]["cv_auc"], reverse=True))
    path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def print_results(studies: dict[str, optuna.Study]) -> None:
    rows = []
    for name, study in studies.items():
        if not _completed(study):
            continue
        baseline = study.user_attrs.get("baseline_auc")
        rows.append((name, study.best_value, baseline, len(_completed(study)), len(study.trials)))
    if not rows:
        return
    print(f"\n{'modelo':<26} {'melhor AUC':>10} {'baseline':>9} {'ganho':>8} {'completos':>9} {'trials':>7}")
    for name, best, baseline, completed, total in sorted(rows, key=lambda row: row[1], reverse=True):
        gain = f"{best - baseline:+.4f}" if baseline is not None else "—"
        baseline_text = f"{baseline:.4f}" if baseline is not None else "—"
        print(f"{name:<26} {best:>10.4f} {baseline_text:>9} {gain:>8} {completed:>9} {total:>7}")


def tune(
    names: list[str],
    features: pd.DataFrame,
    target: pd.Series,
    spec: FeatureSpec,
    settings: CVSettings,
    *,
    n_trials: int | None = 50,
    timeout_seconds: float | None = None,
    study_suffix: str | None = None,
    seed_trial_params: dict[str, Any] | None = None,
) -> dict[str, optuna.Study]:
    """Ajusta cada modelo em sequência, com ``n_trials`` e/ou ``timeout_seconds`` por modelo."""
    validate_model_dependencies(names)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    studies: dict[str, optuna.Study] = {}
    try:
        for name in names:
            print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
            study = open_study(name, study_suffix, settings)
            studies[name] = study
            evaluate = make_evaluator(name, features, target, spec, settings)
            baseline = ensure_baseline(study, name, evaluate)
            print(f"  baseline AUC={baseline:.4f} | trials já no estudo: {len(study.trials)}", flush=True)
            if seed_trial_params is not None:
                study.enqueue_trial(seed_trial_params)

            def heartbeat(study: optuna.Study, trial: optuna.trial.FrozenTrial, name: str = name) -> None:
                best = study.best_value if _completed(study) else None
                seconds = trial.duration.total_seconds() if trial.duration else float("nan")
                print(_trial_line(name, trial, best, seconds), flush=True)

            study.optimize(
                make_objective(name, evaluate),
                n_trials=n_trials,
                timeout=timeout_seconds,
                callbacks=[heartbeat],
                # Qualquer erro de um trial (CatBoost, XGBoost, falta de memória na GPU)
                # vira FAIL e o estudo segue, como no modo --hours.
                catch=(Exception,),
            )
            save_best_params({name: study})
    except KeyboardInterrupt:
        print("\n[interrompido] salvando o que foi concluído...", flush=True)
    finally:
        save_best_params(studies)
        print_results(studies)
    return studies


@dataclass
class _ModelState:
    """Contabilidade por modelo do agendador adaptativo, reconstruída do histórico do estudo."""

    name: str
    study: optuna.Study
    objective: Callable[[optuna.Trial], float]
    trial_count: int = 0
    total_duration: float = 0.0
    best_value_history: list[float] = field(default_factory=list)
    trials_since_improvement: int = 0

    @classmethod
    def from_study(
        cls, name: str, study: optuna.Study, objective: Callable[[optuna.Trial], float]
    ) -> "_ModelState":
        finished = sorted(
            (
                trial
                for trial in study.trials
                if trial.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
            ),
            key=lambda trial: trial.number,
        )
        state = cls(name=name, study=study, objective=objective)
        best = float("-inf")
        for trial in finished:
            # Trials podados também consomem tempo e contam para o custo médio.
            state.trial_count += 1
            if trial.duration:
                state.total_duration += trial.duration.total_seconds()
            if trial.state == optuna.trial.TrialState.COMPLETE and trial.value > best:
                best = trial.value
                state.trials_since_improvement = 0
            else:
                state.trials_since_improvement += 1
            state.best_value_history.append(best)
        return state

    @property
    def avg_duration(self) -> float:
        return self.total_duration / self.trial_count if self.trial_count else 0.0

    @property
    def best_value(self) -> float:
        return self.best_value_history[-1] if self.best_value_history else float("-inf")

    def recent_gain(self, window: int = RECENT_GAIN_WINDOW) -> float:
        finite = [value for value in self.best_value_history if math.isfinite(value)]
        if not finite:
            return float("inf")
        return finite[-1] - finite[max(0, len(finite) - window)]

    def priority(self) -> float:
        """Ganho recente de AUC por segundo de trial.

        ``PRIORITY_EPSILON`` entra no numerador, então um modelo estagnado continua
        sendo escolhido na proporção inversa do seu custo: um trial de 0,2 s volta
        muito mais vezes que um de 15 min. Antes, o piso era somado depois da
        divisão e todos os estagnados empatavam por trial, não por tempo. A queda
        por estagnação só começa depois dos trials aleatórios iniciais do TPE.
        """
        if self.trial_count == 0:
            return float("inf")
        stalled = self.trials_since_improvement if self.trial_count >= TPE_STARTUP_TRIALS else 0
        decay = math.exp(-stalled / PLATEAU_DECAY_TRIALS)
        return decay * (self.recent_gain() + PRIORITY_EPSILON) / (self.avg_duration or 1e-9)


def _run_one_trial(state: _ModelState) -> None:
    """Um trial via ask/tell; falhas e podas são registradas sem derrubar o agendador."""
    start = time.time()
    trial = state.study.ask()
    value: float | None = None
    try:
        value = state.objective(trial)
        state.study.tell(trial, value)
    except optuna.TrialPruned:
        state.study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    except KeyboardInterrupt:
        state.study.tell(trial, state=optuna.trial.TrialState.FAIL)
        raise
    except Exception as error:  # noqa: BLE001 - um trial inválido não deve parar o orçamento
        state.study.tell(trial, state=optuna.trial.TrialState.FAIL)
        print(f"  [{state.name}] trial {trial.number} FALHOU: {type(error).__name__}: {error}", flush=True)
        return

    duration = time.time() - start
    state.trial_count += 1
    state.total_duration += duration
    previous = state.best_value
    current = max(previous, value) if value is not None else previous
    state.trials_since_improvement = 0 if current > previous else state.trials_since_improvement + 1
    state.best_value_history.append(current)
    frozen = state.study.trials[trial.number]
    best = state.best_value if math.isfinite(state.best_value) else None
    print(_trial_line(state.name, frozen, best, duration), flush=True)


def _print_progress(states: list[_ModelState], deadline: float) -> None:
    remaining = max(0.0, deadline - time.time())
    print(f"\n--- progresso (restam {remaining / 60:.0f} min) ---")
    for state in sorted(states, key=lambda state: state.best_value, reverse=True):
        best = f"{state.best_value:.4f}" if math.isfinite(state.best_value) else "  —   "
        print(
            f"  {state.name:<26} melhor={best}  trials={state.trial_count:>4}  "
            f"médio={state.avg_duration:6.1f}s  sem_melhora={state.trials_since_improvement:>4}  "
            f"prioridade={state.priority():.6f}"
        )
    print(flush=True)


def tune_all_adaptive(
    names: list[str],
    features: pd.DataFrame,
    target: pd.Series,
    spec: FeatureSpec,
    settings: CVSettings,
    *,
    hours: float,
    warmup_seconds: float = 60.0,
    study_suffix: str | None = None,
) -> dict[str, optuna.Study]:
    """Divide ``hours`` entre os modelos: aquecimento garante ao menos um trial para
    quem nunca rodou; depois cada trial vai para o modelo de maior prioridade.

    ``hours`` vale a partir de agora em cada execução, não é um total acumulado.
    """
    validate_model_dependencies(names)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    states: list[_ModelState] = []
    deadline = time.time() + hours * 3600
    try:
        for name in names:
            study = open_study(name, study_suffix, settings)
            evaluate = make_evaluator(name, features, target, spec, settings)
            ensure_baseline(study, name, evaluate)
            states.append(_ModelState.from_study(name, study, make_objective(name, evaluate)))

        print(
            f"\n{'=' * 70}\nAJUSTE ADAPTATIVO: {len(states)} modelos, {hours:.2f}h "
            f"(até {time.strftime('%H:%M:%S', time.localtime(deadline))})\n{'=' * 70}",
            flush=True,
        )
        for state in states:
            if time.time() >= deadline:
                break
            if state.trial_count > 0:
                continue
            warmup_end = min(deadline, time.time() + warmup_seconds)
            _run_one_trial(state)
            while time.time() < warmup_end:
                _run_one_trial(state)

        last_progress = time.time()
        while time.time() < deadline:
            _run_one_trial(max(states, key=lambda state: state.priority()))
            if time.time() - last_progress > SUMMARY_EVERY_SECONDS:
                _print_progress(states, deadline)
                save_best_params({state.name: state.study for state in states})
                last_progress = time.time()
    except KeyboardInterrupt:
        print("\n[interrompido] salvando o que foi concluído...", flush=True)
    finally:
        studies = {state.name: state.study for state in states}
        if states:
            _print_progress(states, deadline)
        save_best_params(studies)
        print_results(studies)
    return studies


def recheck_top(
    names: list[str],
    features: pd.DataFrame,
    target: pd.Series,
    spec: FeatureSpec,
    *,
    top_k: int,
    recheck_settings: CVSettings,
    study_suffix: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Reavalia os ``top_k`` melhores trials de cada estudo em folds novos e escolhe por eles.

    O baseline (padrões de ``build_<modelo>``) é reavaliado nos mesmos folds, para o
    ganho não herdar o otimismo do ajuste. As AUCs ficam em cache no estudo (por
    semente e repetições), então rodar de novo só avalia candidatos novos. O vencedor
    vai para ``best_params.json`` com ``selected_by="recheck"``; um ajuste posterior
    reescreve a entrada com ``selected_by="tuning"`` e a reavaliação deve ser refeita.
    """
    validate_model_dependencies(names)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = _storage()
    existing = {summary.study_name for summary in optuna.get_all_study_summaries(storage)}
    cv = recheck_settings
    cache_key = f"recheck_cv{cv.cv_seed}_{cv.folds}x{cv.repeats}"
    summaries: dict[str, dict[str, Any]] = {}
    studies: dict[str, optuna.Study] = {}
    for name in names:
        study_name = _study_name(name, study_suffix)
        if study_name not in existing:
            continue
        study = optuna.load_study(study_name=study_name, storage=storage)
        candidates: list[optuna.trial.FrozenTrial] = []
        seen: set[str] = set()
        for trial in sorted(_completed(study), key=lambda trial: trial.value, reverse=True):
            params = trial.user_attrs.get("build_params", trial.params)
            key = json.dumps(params, sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                candidates.append(trial)
            if len(candidates) == top_k:
                break
        if not candidates:
            continue
        studies[name] = study
        print(f"\n[{name}] reavaliando {len(candidates)} trials em {cache_key}...", flush=True)
        evaluate = make_evaluator(name, features, target, spec, recheck_settings)
        cache: dict[str, float] = dict(study.user_attrs.get(cache_key, {}))

        def cached(key: str, params: dict[str, Any], study: optuna.Study = study) -> float:
            if key not in cache:
                cache[key] = evaluate(params)
                study.set_user_attr(cache_key, cache)
            return cache[key]

        baseline = cached("baseline", {})
        rows = []
        for trial in candidates:
            auc = cached(str(trial.number), trial.user_attrs.get("build_params", {}))
            rows.append({"trial_number": trial.number, "tuning_auc": trial.value, "recheck_auc": auc})
            print(f"  trial {trial.number:>4} | ajuste={trial.value:.4f} | reavaliação={auc:.4f}", flush=True)
        winner_row = max(rows, key=lambda row: row["recheck_auc"])
        winner = study.trials[winner_row["trial_number"]]
        summaries[name] = {
            "cv": {"folds": cv.folds, "repeats": cv.repeats, "cv_seed": cv.cv_seed},
            "auc": winner_row["recheck_auc"],
            "baseline_auc": baseline,
            "gain": winner_row["recheck_auc"] - baseline,
            "trial_number": winner.number,
            "params": winner.user_attrs.get("build_params", {}),
            "trial_params": winner.params,
            "candidates": rows,
        }

    if summaries:
        save_best_params(studies)
        results = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
        for name, summary in summaries.items():
            entry = results.setdefault(name, {})
            entry.update(
                params=summary["params"],
                trial_params=summary["trial_params"],
                trial_number=summary["trial_number"],
                selected_by="recheck",
                recheck={k: v for k, v in summary.items() if k not in ("params", "trial_params")},
            )
        BEST_PARAMS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n{'modelo':<26} {'ajuste':>8} {'reavaliado':>10} {'baseline':>9} {'ganho':>8}")
        for name, summary in sorted(summaries.items(), key=lambda item: item[1]["auc"], reverse=True):
            tuning_best = max(row["tuning_auc"] for row in summary["candidates"])
            print(
                f"{name:<26} {tuning_best:>8.4f} {summary['auc']:>10.4f} "
                f"{summary['baseline_auc']:>9.4f} {summary['gain']:>+8.4f}"
            )
    return summaries
