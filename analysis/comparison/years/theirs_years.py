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
    out[name] = final.fit_predict(X.iloc[tr], y[tr], X.iloc[te]); print("theirs", name, len(tr), len(te), flush=True)
np.savez(D / "theirs.npz", **out)
