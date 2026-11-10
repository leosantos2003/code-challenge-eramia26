import sys
from pathlib import Path
import numpy as np
D = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/years")
sys.path.insert(0, str(D)); sys.path.insert(0, r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/eramia-II/src")
from splits import splits
from eramia import final
from eramia.data import TRAIN, load
X, y, _ = load(TRAIN); out = {}
for name, (tr, te) in splits().items():
    for i, tag in ((0, "hislgb"), (1, "hisxgb")):
        f, kw = final.MEMBERS[i]
        out[f"{tag}_{name}"] = np.mean([f(**kw, random_state=s)(X.iloc[tr], y[tr], X.iloc[te]) for s in final.SEEDS], axis=0)
    print("his members", name, flush=True)
np.savez(D / "his_members.npz", **out)
