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

# Regra de limiar usada no projeto. "cura": o limiar é o quantil das probabilidades
# OOF que deixa abaixo dele, em média, THRESHOLD_TARGET_CURA dos TEST_SIZE pacientes
# do teste (só esses viram "cura"). "lr": menor LR− OOF com especificidade >=
# THRESHOLD_MIN_SPECIFICITY, depois maior F1 (regra anterior). Ambas usam só o
# treino; o limiar fica fixo antes de o teste existir.
# No ensaio de LR− (scripts/rehearse_lr.py; limiar escolhido em 4.727 linhas e LR−
# medida em 1.605), a regra "lr" chegava a LR− = 0 em 5–22% dos ensaios, porque
# chamava ~18–23 pacientes de "cura"; mirando ~8, a fração foi de 43–62% nos
# melhores modelos, com LR− infinita em 0–0,3% dos ensaios (nenhum sobrevivente
# abaixo do limiar). Mirar ~6 sobe a fração, mas o desempate não é só LR− = 0:
# quando os dois têm LR− = 0, vence o maior F1, isto é, mais "cura" corretos. Em
# confrontos diretos (10 repetições x 200 divisões), o blend LightGBM + TabPFN
# ajustado com ~10 "cura" venceu um blend LightGBM + XGBoost com ~8 em 8 de 10
# repetições, e com ~6 perdeu em 8 de 10. Mirar 10 também deixa margem para a
# mudança de ano, que reduz os "cura" de um limiar fixo no teste.
THRESHOLD_RULE = "cura"
THRESHOLD_TARGET_CURA = 10
TEST_SIZE = 1605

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
