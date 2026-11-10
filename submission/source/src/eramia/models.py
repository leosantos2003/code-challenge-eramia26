"""Model factories. Each returns fit_predict(X_tr, y_tr, X_te) -> P(óbito).

Hyperparameters come from final.MEMBERS; only fixed settings live here.
"""

import lightgbm as lgb
import pandas as pd
import xgboost

from .data import NOMINAL


def lgbm(**params):
    base = dict(subsample_freq=1, verbose=-1, n_jobs=2, **params)

    def fit_predict(X_tr, y_tr, X_te):
        X_tr, X_te = X_tr.copy(), X_te.copy()
        for c in NOMINAL:
            X_tr[c] = X_tr[c].astype("category")
            # Same categories as training; a value unseen in training becomes missing.
            X_te[c] = pd.Categorical(X_te[c], categories=X_tr[c].cat.categories)
        m = lgb.LGBMClassifier(**base)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_te)[:, 1]

    return fit_predict


def xgb(**params):
    base = dict(n_jobs=2, tree_method="hist", **params)

    def fit_predict(X_tr, y_tr, X_te):
        m = xgboost.XGBClassifier(**base)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_te)[:, 1]

    return fit_predict
