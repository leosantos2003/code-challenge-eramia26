"""Fábricas dos seis estimadores avaliados no desafio."""

from __future__ import annotations

from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import MODEL_NAMES, RANDOM_STATE
from src.data import FeatureSpec
from src.preprocessing import make_preprocessor


def make_model(name: str, spec: FeatureSpec, random_state: int = RANDOM_STATE) -> Pipeline:
    """Cria um modelo com seu pré-processamento, pronto para ajuste."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Modelo inválido: {name}. Opções: {', '.join(MODEL_NAMES)}")

    scaled = name in {"logistic_regression", "svm_rbf", "mlp"}
    if name == "logistic_regression":
        estimator: Any = LogisticRegression(C=0.7, max_iter=2_000, random_state=random_state)
    elif name == "decision_tree":
        estimator = DecisionTreeClassifier(
            criterion="entropy", max_depth=7, min_samples_leaf=20, random_state=random_state
        )
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=400,
            max_features="sqrt",
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=random_state,
        )
    elif name == "gradient_boosting":
        estimator = GradientBoostingClassifier(
            n_estimators=250,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=20,
            subsample=0.85,
            random_state=random_state,
        )
    elif name == "svm_rbf":
        estimator = CalibratedClassifierCV(
            estimator=SVC(C=1.0, gamma="scale", random_state=random_state),
            method="sigmoid",
            cv=3,
        )
    else:
        estimator = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=1e-3,
            batch_size=128,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            max_iter=500,
            random_state=random_state,
        )
    return Pipeline(
        [("preprocess", make_preprocessor(spec, scale_numeric=scaled)), ("model", estimator)]
    )
