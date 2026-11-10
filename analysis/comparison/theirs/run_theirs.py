import sys, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
REPO = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/eramia-II")
OUT = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/theirs")
sys.path.insert(0, str(REPO / "src"))
from eramia import final
from eramia.data import TRAIN, load
import xgboost, lightgbm
print("versions", xgboost.__version__, lightgbm.__version__, "threshold", final.THRESHOLD, flush=True)
X, y, _ = load(TRAIN)
# Estado retido: igual ao teste anterior (mesmos grupos e controle)
uf = X["sociodemografico4"].to_numpy(); idx = np.arange(len(y))
ctrl, _ = train_test_split(idx, train_size=2122, stratify=y, random_state=11)
groups = {"controle": ctrl, "SP": idx[uf == 26], "PR": idx[uf == 18], "MG": idx[uf == 11], "GO": idx[uf == 9], "SC": idx[uf == 24], "RS": idx[uf == 23]}
for g, te in groups.items():
    p = OUT / f"state_{g}.npy"
    if p.exists(): continue
    tr = np.setdiff1d(idx, te); t0 = time.time()
    np.save(p, final.fit_predict(X.iloc[tr], y[tr], X.iloc[te])); print(f"state {g}: {time.time()-t0:.0f}s", flush=True)
# OOF nas mesmas dobras do nosso ensaio (5 x 10, semente 7)
p = OUT / "oof_theirs.npy"
if not p.exists():
    oof = np.zeros((10, len(y))); t0 = time.time()
    for step, (tr, va) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=7).split(X, y)):
        oof[step // 5, va] = final.fit_predict(X.iloc[tr], y[tr], X.iloc[va])
        if step % 5 == 4: print(f"repeat {step // 5 + 1}/10: {time.time()-t0:.0f}s", flush=True)
    np.save(p, oof)
print("done", flush=True)
