"""TabM (Gorishniy et al., ICLR 2025) via ``pytabkit``.

Um MLP que treina ``tabm_k`` submodelos de uma vez, compartilhando a maior parte
dos pesos (estilo BatchEnsemble), e faz a média das predições. No TabArena, TabM
ajustado está entre os melhores modelos não fundacionais. Argumentos ``None``
mantêm o padrão da biblioteca. Usa a GPU quando disponível.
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


def build_tabm(
    spec: FeatureSpec,
    random_state: int = RANDOM_STATE,
    *,
    arch_type: str | None = None,
    tabm_k: int | None = None,
    n_blocks: int | None = None,
    d_block: int | None = None,
    dropout: float | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    num_emb_type: str | None = None,
    num_emb_n_bins: int | None = None,
    d_embedding: int | None = None,
    patience: int | None = None,
    uf_feature: str = "none",
) -> Pipeline:
    """``arch_type="tabm"`` é o TabM completo; ``num_emb_type="pwl"`` usa embeddings
    lineares por partes das numéricas, com ``num_emb_n_bins`` intervalos."""
    try:
        from pytabkit import TabM_D_Classifier
    except ImportError as error:
        raise missing_dependency("pytabkit", "tabm") from error
    steps: list[tuple[str, Any]] = []
    if uf_feature != "none":
        steps.append(("uf_features", UFFeatureAdder(uf_feature)))
        spec = spec_with_uf_feature(spec, uf_feature)
    estimator = TabM_D_Classifier(
        device=torch_device(),
        random_state=random_state,
        verbosity=0,
        arch_type=arch_type,
        tabm_k=tabm_k,
        n_blocks=n_blocks,
        d_block=d_block,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        num_emb_type=num_emb_type,
        num_emb_n_bins=num_emb_n_bins,
        d_embedding=d_embedding,
        patience=patience,
    )
    steps += [("preprocess", CategoryDtypePreprocessor(spec)), ("model", estimator)]
    return Pipeline(steps)


def suggest_tabm_params(trial: optuna.Trial) -> dict[str, Any]:
    """Espaço inspirado na busca do artigo do TabM."""
    num_emb = trial.suggest_categorical("num_emb_type", ["none", "pwl"])
    return {
        "arch_type": trial.suggest_categorical("arch_type", ["tabm", "tabm-mini"]),
        "d_embedding": trial.suggest_int("d_embedding", 8, 32, step=4) if num_emb == "pwl" else None,
        "n_blocks": trial.suggest_int("n_blocks", 1, 5),
        "d_block": trial.suggest_int("d_block", 64, 1024, step=16),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_categorical("weight_decay", [0.0, 1e-4, 1e-3, 1e-2]),
        "num_emb_type": num_emb,
        "num_emb_n_bins": trial.suggest_int("num_emb_n_bins", 2, 64) if num_emb == "pwl" else None,
        "uf_feature": trial.suggest_categorical("uf_feature", list(UF_FEATURES)),
    }
