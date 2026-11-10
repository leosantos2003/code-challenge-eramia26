import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
sys.path.insert(0, r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/eramia-II/src")
from eramia import final
from eramia.data import TRAIN, load
OUT = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/theirs")
X, y, _ = load(TRAIN)
for cs in (101, 202):
    for i, tag in ((0, "hislgb"), (1, "hisxgb")):
        f, kw = final.MEMBERS[i]; o = np.zeros((6, len(y)))
        for step, (tr, va) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=6, random_state=cs).split(X, y)):
            o[step // 5, va] = np.mean([f(**kw, random_state=s)(X.iloc[tr], y[tr], X.iloc[va]) for s in final.SEEDS], axis=0)
        np.save(OUT / f"fresh_{tag}_{cs}.npy", o); print(tag, cs, flush=True)
