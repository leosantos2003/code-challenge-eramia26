"""Constantes e metadados compartilhados pelo projeto."""

from __future__ import annotations


RANDOM_STATE = 2026
MODEL_NAMES = (
    "logistic_regression",
    "logistic_elastic_net",
    "lda",
    "qda",
    "bernoulli_nb",
    "knn",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
    "svm_rbf",
    "linear_svm_calibrated",
    "mlp",
    "ebm",
    "stacking_ensemble",
)

MODEL_LABELS = {
    "logistic_regression": "Regressão logística",
    "logistic_elastic_net": "Logística Elastic Net",
    "lda": "LDA",
    "qda": "QDA",
    "bernoulli_nb": "Bernoulli NB",
    "knn": "KNN",
    "decision_tree": "Árvore de decisão",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "gradient_boosting": "Gradient Boosting",
    "hist_gradient_boosting": "Hist. Gradient Boosting",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "svm_rbf": "SVM RBF calibrado",
    "linear_svm_calibrated": "SVM linear calibrado",
    "mlp": "MLP",
    "ebm": "EBM",
    "stacking_ensemble": "Stacking ensemble",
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
