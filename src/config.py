"""Constantes e metadados compartilhados pelo projeto."""

from __future__ import annotations


RANDOM_STATE = 2026
MODEL_NAMES = (
    "dummy_classifier",
    "logistic_regression",
    "logistic_elastic_net",
    "logistic_random_intercept",
    "risk_score",
    "symbolic_regression",
    "lda",
    "qda",
    "bernoulli_nb",
    "aode",
    "knn",
    "decision_tree",
    "hs_decision_tree",
    "random_forest",
    "hs_random_forest",
    "extra_trees",
    "gradient_boosting",
    "rulefit_like",
    "figs",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
    "bart",
    "tabicl",
    "tabpfn",
    "tabpfn_finetuned",
    "realmlp",
    "tabm",
    "svm_rbf",
    "linear_svm_calibrated",
    "mlp",
    "ebm",
    "stacking_ensemble",
    "kde_bayes",
    "gaussian_mixture_bayes",
    "isolation_forest_anomaly",
    "sgd_one_class_svm_anomaly",
)

MODEL_LABELS = {
    "dummy_classifier": "Dummy (prior)",
    "logistic_regression": "Regressão logística",
    "logistic_elastic_net": "Logística Elastic Net",
    "logistic_random_intercept": "Logística c/ intercepto por UF",
    "risk_score": "Escore de risco (pontos)",
    "symbolic_regression": "Regressão simbólica",
    "lda": "LDA",
    "qda": "QDA",
    "bernoulli_nb": "Bernoulli NB",
    "aode": "AODE",
    "knn": "KNN",
    "decision_tree": "Árvore de decisão",
    "hs_decision_tree": "Árvore c/ encolhimento",
    "random_forest": "Random Forest",
    "hs_random_forest": "Random Forest c/ encolhimento",
    "extra_trees": "Extra Trees",
    "gradient_boosting": "Gradient Boosting",
    "rulefit_like": "RuleFit-like",
    "figs": "FIGS",
    "hist_gradient_boosting": "Hist. Gradient Boosting",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "bart": "BART",
    "tabicl": "TabICL",
    "tabpfn": "TabPFN",
    "tabpfn_finetuned": "TabPFN (ajuste fino)",
    "realmlp": "RealMLP",
    "tabm": "TabM",
    "svm_rbf": "SVM RBF calibrado",
    "linear_svm_calibrated": "SVM linear calibrado",
    "mlp": "MLP",
    "ebm": "EBM",
    "stacking_ensemble": "Stacking ensemble",
    "kde_bayes": "KDE Bayes",
    "gaussian_mixture_bayes": "Mistura Gaussiana",
    "isolation_forest_anomaly": "Isolation Forest",
    "sgd_one_class_svm_anomaly": "SGD One-Class SVM",
}

NOMINAL_FEATURES = frozenset({"sociodemografico4", "sociodemografico5"})

# Especificidade OOF mínima do limiar. Sem piso, o menor LR− OOF é obtido com
# sensibilidade 1 e especificidade perto de zero (0,04% a 1,2% nos modelos), e no
# teste basta nenhum sobrevivente ficar abaixo do limiar para a LR− virar infinita.
# Em 1.600 simulações (4.727 linhas para escolher o limiar, 1.605 para avaliar),
# o piso de 2% nunca gerou LR− infinita e manteve a LR− mediana entre 0,12 e 0,19.
THRESHOLD_MIN_SPECIFICITY = 0.02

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
