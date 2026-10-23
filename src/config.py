"""Constantes e metadados compartilhados pelo projeto."""

from __future__ import annotations


RANDOM_STATE = 2026
MODEL_NAMES = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "svm_rbf",
    "mlp",
)

MODEL_LABELS = {
    "logistic_regression": "Regressão logística",
    "decision_tree": "Árvore de decisão",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "svm_rbf": "SVM RBF calibrado",
    "mlp": "MLP",
}

NOMINAL_FEATURES = frozenset({"sociodemografico4", "sociodemografico5"})

METRIC_CHARTS = (
    {
        "column": "auc_roc",
        "title": "Comparação de AUC-ROC OOF",
        "y_label": "AUC-ROC (maior é melhor)",
        "filename": "auc_roc_oof.png",
        "ascending": False,
        "decimals": 4,
    },
    {
        "column": "lr_negative",
        "title": "Comparação de LR−",
        "y_label": "LR− (menor é melhor)",
        "filename": "lr_negative.png",
        "ascending": True,
        "decimals": 5,
    },
    {
        "column": "f1",
        "title": "Comparação de F1-score",
        "y_label": "F1-score (maior é melhor)",
        "filename": "f1_score.png",
        "ascending": False,
        "decimals": 4,
    },
)
