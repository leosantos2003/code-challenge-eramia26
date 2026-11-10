import json, sys, warnings
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
D = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/years")
sys.path.insert(0, str(D)); sys.path.insert(0, "scripts")
import bootstrap  # noqa: F401
from splits import splits
from src.blend_eval import logit_mean
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.models import make_model
from src.quiet import silenced
from src.tuning import BEST_PARAMS_PATH
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
b = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
def fp(tr, te):
    ps = []
    for m in ("lightgbm", "xgboost"):
        with warnings.catch_warnings(), silenced():
            warnings.simplefilter("ignore")
            mod = make_model(m, s, RANDOM_STATE, **b[m]["params"]); mod.fit(f.iloc[tr], t.iloc[tr]); ps.append(mod.predict_proba(f.iloc[te])[:, 1])
    return logit_mean(*ps)
out = {}
for name, (tr, te) in splits().items():
    out[name] = fp(tr, te)
    inner = np.zeros(len(tr))  # OOF no treino, como o pipeline escolhe o limiar
    for a, c in StratifiedKFold(5, shuffle=True, random_state=7).split(tr, y[tr]):
        inner[c] = fp(tr[a], tr[c])
    out[name + "_inner"] = inner; print("ours", name, flush=True)
np.savez(D / "ours.npz", **out)
