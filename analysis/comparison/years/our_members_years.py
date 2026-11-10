import json, sys, warnings
from pathlib import Path
import numpy as np
D = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/years")
sys.path.insert(0, str(D)); sys.path.insert(0, "scripts")
import bootstrap  # noqa: F401
from splits import splits
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.models import make_model
from src.quiet import silenced
from src.tuning import BEST_PARAMS_PATH
f, t, s = read_training_data("data/final_treino_val.csv")
b = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")); out = {}
for name, (tr, te) in splits().items():
    for m, tag in (("lightgbm", "mylgb"), ("xgboost", "myxgb")):
        with warnings.catch_warnings(), silenced():
            warnings.simplefilter("ignore")
            mod = make_model(m, s, RANDOM_STATE, **b[m]["params"]); mod.fit(f.iloc[tr], t.iloc[tr]); out[f"{tag}_{name}"] = mod.predict_proba(f.iloc[te])[:, 1]
    print("my members", name, flush=True)
np.savez(D / "my_members.npz", **out)
