"""Fábricas dos modelos avaliados no desafio."""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import MODEL_NAMES, RANDOM_STATE
from src.data import FeatureSpec
from src.experimental_models import (
    AnomalyScoreClassifier,
    ClassConditionalDensityClassifier,
    RuleFitLikeClassifier,
)
from src.preprocessing import CatBoostPreprocessor, make_preprocessor


_EXTERNAL_DEPENDENCIES = {
    "catboost": ("catboost", "catboost"),
    "ebm": ("interpret", "interpret-core"),
    "lightgbm": ("lightgbm", "lightgbm"),
    "tabicl": ("tabicl", "tabicl"),
    "xgboost": ("xgboost", "xgboost"),
}


def _missing_dependency(package: str, model_name: str, error: ImportError) -> ImportError:
    return ImportError(
        f"O modelo {model_name!r} exige o pacote {package!r}. "
        "Instale as dependências com: python -m pip install -r config/requirements.txt"
    )


def validate_model_dependencies(model_names: tuple[str, ...] | list[str]) -> None:
    """Interrompe antes do treino se faltar pacote de algum modelo solicitado."""
    missing = []
    for model_name in model_names:
        dependency = _EXTERNAL_DEPENDENCIES.get(model_name)
        if dependency is not None and find_spec(dependency[0]) is None:
            missing.append(f"{model_name} ({dependency[1]})")
    if missing:
        raise ImportError(
            "Dependências ausentes para: "
            + ", ".join(missing)
            + ". Instale com: python -m pip install -r config/requirements.txt"
        )


def _make_catboost_model(spec: FeatureSpec, random_state: int) -> Pipeline:
    try:
        from catboost import CatBoostClassifier
    except ImportError as error:
        raise _missing_dependency("catboost", "catboost", error) from error
    estimator = CatBoostClassifier(
        iterations=400,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=5.0,
        loss_function="Logloss",
        eval_metric="AUC",
        cat_features=spec.categorical_columns,
        random_seed=random_state,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )
    return Pipeline([("preprocess", CatBoostPreprocessor(spec)), ("model", estimator)])


def _make_tabicl_model(spec: FeatureSpec, random_state: int) -> Pipeline:
    try:
        from tabicl import TabICLClassifier
    except ImportError as error:
        raise _missing_dependency("tabicl", "tabicl", error) from error
    estimator = TabICLClassifier(
        n_estimators=4,
        batch_size=4,
        kv_cache=False,
        random_state=random_state,
        n_jobs=-1,
        verbose=False,
    )
    # TabICL lida nativamente com dados tabulares, inclusive as duas variáveis
    # nominais. A transformação apenas completa ausências e preserva o DataFrame.
    return Pipeline([("preprocess", CatBoostPreprocessor(spec)), ("model", estimator)])


def _make_xgboost_model(random_state: int) -> Any:
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise _missing_dependency("xgboost", "xgboost", error) from error
    return XGBClassifier(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_lambda=5.0,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
    )


def _make_lightgbm_model(random_state: int) -> Any:
    try:
        from lightgbm import LGBMClassifier
    except ImportError as error:
        raise _missing_dependency("lightgbm", "lightgbm", error) from error
    return LGBMClassifier(
        n_estimators=400,
        num_leaves=15,
        learning_rate=0.03,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        n_jobs=-1,
        random_state=random_state,
        verbosity=-1,
    )


def _make_ebm_model(random_state: int) -> Any:
    try:
        from interpret.glassbox import ExplainableBoostingClassifier
    except ImportError as error:
        raise _missing_dependency("interpret", "ebm", error) from error
    return ExplainableBoostingClassifier(
        interactions=10,
        max_rounds=1_000,
        learning_rate=0.03,
        outer_bags=8,
        validation_size=0.15,
        n_jobs=-1,
        random_state=random_state,
    )


def _make_stacking_model(spec: FeatureSpec, random_state: int) -> StackingClassifier:
    """Ensemble de modelos complementares, calibrado por CV interna."""
    base_names = ("logistic_regression", "extra_trees", "hist_gradient_boosting")
    estimators = [(name, make_model(name, spec, random_state)) for name in base_names]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.7, max_iter=2_000, random_state=random_state),
        stack_method="predict_proba",
        cv=3,
        n_jobs=1,
        passthrough=False,
    )


def make_model(name: str, spec: FeatureSpec, random_state: int = RANDOM_STATE) -> Any:
    """Cria um modelo com seu pré-processamento, pronto para ajuste."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Modelo inválido: {name}. Opções: {', '.join(MODEL_NAMES)}")

    if name == "catboost":
        return _make_catboost_model(spec, random_state)
    if name == "tabicl":
        return _make_tabicl_model(spec, random_state)
    if name == "stacking_ensemble":
        return _make_stacking_model(spec, random_state)

    scaled = name in {
        "logistic_regression",
        "logistic_elastic_net",
        "knn",
        "svm_rbf",
        "linear_svm_calibrated",
        "mlp",
        "kde_bayes",
        "gaussian_mixture_bayes",
        "isolation_forest_anomaly",
        "sgd_one_class_svm_anomaly",
    }
    if name == "dummy_classifier":
        estimator: Any = DummyClassifier(strategy="prior")
    elif name == "logistic_regression":
        estimator: Any = LogisticRegression(C=0.7, max_iter=2_000, random_state=random_state)
    elif name == "logistic_elastic_net":
        estimator = LogisticRegression(
            solver="saga",
            C=0.7,
            l1_ratio=0.5,
            max_iter=5_000,
            random_state=random_state,
        )
    elif name == "lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif name == "qda":
        estimator = QuadraticDiscriminantAnalysis(reg_param=0.1)
    elif name == "bernoulli_nb":
        estimator = BernoulliNB(alpha=1.0)
    elif name == "knn":
        estimator = KNeighborsClassifier(n_neighbors=51, weights="distance", n_jobs=-1)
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
    elif name == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=4,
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
    elif name == "rulefit_like":
        estimator = RuleFitLikeClassifier(random_state=random_state)
    elif name == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        )
    elif name == "xgboost":
        estimator = _make_xgboost_model(random_state)
    elif name == "lightgbm":
        estimator = _make_lightgbm_model(random_state)
    elif name == "svm_rbf":
        estimator = CalibratedClassifierCV(
            estimator=SVC(C=1.0, gamma="scale", random_state=random_state),
            method="sigmoid",
            cv=3,
        )
    elif name == "linear_svm_calibrated":
        estimator = CalibratedClassifierCV(
            estimator=LinearSVC(C=0.7, random_state=random_state),
            method="sigmoid",
            cv=3,
        )
    elif name == "mlp":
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
    elif name == "ebm":
        estimator = _make_ebm_model(random_state)
    elif name == "kde_bayes":
        estimator = ClassConditionalDensityClassifier(
            density="kde",
            bandwidth=0.8,
            random_state=random_state,
        )
    elif name == "gaussian_mixture_bayes":
        estimator = ClassConditionalDensityClassifier(
            density="gaussian_mixture",
            n_components=3,
            reg_covar=1e-4,
            random_state=random_state,
        )
    elif name == "isolation_forest_anomaly":
        estimator = AnomalyScoreClassifier(detector="isolation_forest", random_state=random_state)
    else:  # sgd_one_class_svm_anomaly
        estimator = AnomalyScoreClassifier(detector="sgd_one_class_svm", random_state=random_state)
    return Pipeline(
        [("preprocess", make_preprocessor(spec, scale_numeric=scaled)), ("model", estimator)]
    )
