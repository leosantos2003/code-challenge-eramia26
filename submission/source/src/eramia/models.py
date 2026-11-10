"""Model factories. Each returns fit_predict(X_tr, y_tr, X_te) -> P(óbito)."""

import lightgbm as lgb
import pandas as pd
import xgboost

from .data import NOMINAL


def lgbm(**params):
    base = dict(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=30,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                verbose=-1, n_jobs=2)
    base.update(params)

    def fit_predict(X_tr, y_tr, X_te):
        X_tr, X_te = X_tr.copy(), X_te.copy()
        for c in [c for c in NOMINAL if c in X_tr]:
            X_tr[c] = X_tr[c].astype("category")
            X_te[c] = pd.Categorical(X_te[c], categories=X_tr[c].cat.categories)
        m = lgb.LGBMClassifier(**base)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_te)[:, 1]

    return fit_predict


def xgb(**params):
    base = dict(n_estimators=400, learning_rate=0.02, max_depth=4, min_child_weight=5,
                subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=2,
                tree_method="hist")
    base.update(params)

    def fit_predict(X_tr, y_tr, X_te):
        m = xgboost.XGBClassifier(**base)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_te)[:, 1]

    return fit_predict
