"""RealMLP (Holzmüller et al., NeurIPS 2024) via ``pytabkit``.

MLP com embeddings periódicos das numéricas, suavização de rótulos e padrões
"TD" (ajustados por meta-aprendizado em muitos conjuntos). No TabArena, RealMLP
ajustado e em ensemble está entre os melhores modelos não fundacionais. Argumentos
``None`` mantêm o padrão TD da biblioteca. Usa a GPU quando disponível.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import FeatureSpec
from src.models._common import missing_dependency, torch_device
from src.preprocessing import CategoryDtypePreprocessor
from src.uf_features import UF_FEATURES, UFFeatureAdder, spec_with_uf_feature

if TYPE_CHECKING:
    import optuna


def build_realmlp(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    n_epochs: int | None = None,
    hidden_sizes: list[int] | None = None,
    lr: float | None = None,
    wd: float | None = None,
    p_drop: float | None = None,
    act: str | None = None,
    num_emb_type: str | None = None,
    plr_sigma: float | None = None,
    ls_eps: float | None = None,
    add_front_scale: bool | None = None,
    n_ens: int = 1,
    uf_feature: str = "none",
) -> Pipeline:
    """``num_emb_type`` escolhe o embedding das numéricas (``"pbld"``, ``"pl"``,
    ``"plr"`` ou ``"none"``); ``n_ens`` treina e média vários modelos."""
    try:
        from pytabkit import RealMLP_TD_Classifier
    except ImportError as error:
        raise missing_dependency("pytabkit", "realmlp") from error
    steps: list[tuple[str, Any]] = []
    if uf_feature != "none":
        steps.append(("uf_features", UFFeatureAdder(uf_feature)))
        spec = spec_with_uf_feature(spec, uf_feature)
    estimator = RealMLP_TD_Classifier(
        device=torch_device(),
        random_state=random_state,
        verbosity=0,
        n_epochs=n_epochs,
        hidden_sizes=hidden_sizes,
        lr=lr,
        wd=wd,
        p_drop=p_drop,
        act=act,
        num_emb_type=num_emb_type,
        plr_sigma=plr_sigma,
        ls_eps=ls_eps,
        add_front_scale=add_front_scale,
        n_ens=n_ens,
    )
    steps += [("preprocess", CategoryDtypePreprocessor(spec)), ("model", estimator)]
    return Pipeline(steps)


def suggest_realmlp_params(trial: optuna.Trial) -> dict[str, Any]:
    """Espaço inspirado na busca do artigo do RealMLP."""
    hidden = trial.suggest_categorical("hidden", ["256x3", "64x5", "512x1"])
    return {
        "hidden_sizes": {"256x3": [256] * 3, "64x5": [64] * 5, "512x1": [512]}[hidden],
        "lr": trial.suggest_float("lr", 2e-3, 3e-1, log=True),
        "wd": trial.suggest_categorical("wd", [0.0, 0.02]),
        "p_drop": trial.suggest_categorical("p_drop", [0.0, 0.15, 0.3]),
        "act": trial.suggest_categorical("act", ["relu", "selu", "mish"]),
        "num_emb_type": trial.suggest_categorical("num_emb_type", ["none", "pbld", "pl", "plr"]),
        "plr_sigma": trial.suggest_float("plr_sigma", 0.05, 0.5, log=True),
        "ls_eps": trial.suggest_categorical("ls_eps", [0.0, 0.1]),
        "add_front_scale": trial.suggest_categorical("add_front_scale", [True, False]),
        "uf_feature": trial.suggest_categorical("uf_feature", list(UF_FEATURES)),
    }
