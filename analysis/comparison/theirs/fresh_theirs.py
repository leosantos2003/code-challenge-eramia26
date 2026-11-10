import sys, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
REPO = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/eramia-II")
OUT = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/theirs")
sys.path.insert(0, str(REPO / "src"))
from eramia import final
from eramia.data import TRAIN, load
X, y, _ = load(TRAIN)
for cs in (101, 202, 303):
    p = OUT / f"fresh_theirs_{cs}.npy"
    if p.exists(): continue
    oof = np.zeros((6, len(y))); t0 = time.time()
    for step, (tr, va) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=6, random_state=cs).split(X, y)):
        oof[step // 5, va] = final.fit_predict(X.iloc[tr], y[tr], X.iloc[va])
    np.save(p, oof); print(f"theirs folds {cs}: {time.time()-t0:.0f}s", flush=True)
