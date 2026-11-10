"""The submitted solution: one blend and one decision rule."""

import numpy as np

from . import models

# (factory, kwargs) pairs; the blend is the mean of their probabilities.
# Hyperparameters from an Optuna search on separate CV splits (3 x 5-fold, seed 7), rounded.
MEMBERS = [
    (models.lgbm, dict(n_estimators=1167, learning_rate=0.005821, num_leaves=9,
                       min_child_samples=7, subsample=0.963017, colsample_bytree=0.618354,
                       reg_lambda=13.523465, reg_alpha=0.02231, cat_smooth=3.572225,
                       cat_l2=4.82797, min_data_per_group=16)),
    (models.xgb, dict(n_estimators=366, learning_rate=0.013004, max_depth=6,
                      min_child_weight=0.815815, subsample=0.955333, colsample_bytree=0.360993,
                      reg_lambda=0.001557, reg_alpha=0.010084, gamma=1.178925)),
]
SEEDS = (0, 1, 2, 3, 4)

# Only the N_CURA lowest test probabilities get desfecho 0 (cura). The LR- tie-breaker is 0
# when no record labelled cura died and infinite when none is labelled cura, so a small fixed
# count keeps cura to the safest records and never leaves zero. 6 was chosen on training
# data only (out-of-fold predictions and 200 simulated test splits).
N_CURA = 6


def fit_predict(X_tr, y_tr, X_te, seeds=SEEDS):
    preds = [f(**kw, random_state=s)(X_tr, y_tr, X_te) for f, kw in MEMBERS for s in seeds]
    return np.mean(preds, axis=0)
