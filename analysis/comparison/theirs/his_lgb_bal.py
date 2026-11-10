import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
sys.path.insert(0, r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/eramia-II/src")
from eramia import final
from eramia.data import TRAIN, load
OUT = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/theirs")
X, y, _ = load(TRAIN)
f, kw = final.MEMBERS[0]
for cs in (101, 202):
    o = np.zeros((6, len(y)))
    for step, (tr, va) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=6, random_state=cs).split(X, y)):
        o[step // 5, va] = np.mean([f(**kw, class_weight="balanced", random_state=s)(X.iloc[tr], y[tr], X.iloc[va]) for s in final.SEEDS], axis=0)
    np.save(OUT / f"fresh_hislgbbal_{cs}.npy", o); print("hislgb balanced", cs, flush=True)
