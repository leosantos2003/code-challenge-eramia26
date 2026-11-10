import json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
sys.path.insert(0, "scripts")
import bootstrap  # noqa: F401
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.models import make_model
from src.quiet import silenced
from src.tuning import BEST_PARAMS_PATH
OUT = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/theirs")
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
b = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
for cs in (101, 202, 303):
    for m in ("lightgbm", "xgboost"):
        p = OUT / f"fresh_{m}_{cs}.npy"
        if p.exists(): continue
        oof = np.zeros((6, len(y))); t0 = time.time()
        for step, (tr, va) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=6, random_state=cs).split(f, t)):
            with warnings.catch_warnings(), silenced():
                warnings.simplefilter("ignore")
                mod = make_model(m, s, RANDOM_STATE, **b[m]["params"]); mod.fit(f.iloc[tr], t.iloc[tr])
                oof[step // 5, va] = mod.predict_proba(f.iloc[va])[:, 1]
        np.save(p, oof); print(f"ours {m} folds {cs}: {time.time()-t0:.0f}s", flush=True)
