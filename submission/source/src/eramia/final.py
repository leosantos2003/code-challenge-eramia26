"""The submitted solution: one blend and one decision rule."""

import numpy as np

from . import models

# (factory, kwargs) pairs; the blend is the mean of their probabilities.
# Tuned hyperparameters, rounded.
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

# Only the N_CURA lowest test probabilities get desfecho 0 (cura). The number 6 was chosen
# on the training data alone (out-of-fold predictions and simulated test splits).
N_CURA = 6


def fit_predict(X_tr, y_tr, X_te, seeds=SEEDS):
    preds = [f(**kw, random_state=s)(X_tr, y_tr, X_te) for f, kw in MEMBERS for s in seeds]
    return np.mean(preds, axis=0)
