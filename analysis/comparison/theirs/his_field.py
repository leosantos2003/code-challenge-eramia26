"""Our entries inside his field (experiments/17_exact_k.py): same 72 opponents, same rules."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/eramia-II")
T = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/theirs")
sys.path.insert(0, str(REPO / "src")); sys.argv = ["x", "1"]
spec = importlib.util.spec_from_file_location("e17", REPO / "experiments" / "17_exact_k.py"); e17 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e17)
y = e17.y; his = e17.ours
A = np.load(T / "A7.npy"); Bour = np.load(T / "oof_theirs.npy")
E = 1 / (1 + np.exp(-(np.log(np.clip(A, 1e-6, 1 - 1e-6) / (1 - np.clip(A, 1e-6, 1 - 1e-6))) + np.log(np.clip(Bour, 1e-6, 1 - 1e-6) / (1 - np.clip(Bour, 1e-6, 1 - 1e-6)))) / 2))
C = {"his 0.168 (his folds)": (his, ("t", 0.168)), "his 0.168 (our folds)": (Bour, ("t", 0.168)), "his exactly 6": (his, ("k", 6)),
     "A ~8 (0.1448)": (A, ("t", 0.1448)), "A ~10 (0.1495)": (A, ("t", 0.1495)), "A ~12 (0.1527)": (A, ("t", 0.1527)), "A ~14": (A, ("t", float(np.median([np.quantile(A[r], 14 / 1605) for r in range(10)])))),
     "A+B ~12 (0.1649)": (E, ("t", 0.1649)), "A+B ~14 (0.1691)": (E, ("t", 0.1691))}
rng = np.random.default_rng(1); N = 3000; kinds = ["aggressive", "moderate", "conventional"]
res = {(c, k): [] for c in C for k in kinds}; mine = {c: [] for c in C}
for d in range(N):
    idx = rng.choice(len(y), 1605, replace=False); yy = y[idx]
    rh = d % his.shape[0]
    theirs = [(kd, e17.outcome(yy, o[rh, idx], rule)) for kd, rule, o in e17.opps]
    for c, (p, rule) in C.items():
        r = d % p.shape[0]; m = e17.outcome(yy, p[r, idx], rule); mine[c].append(m)
        for kd, th in theirs: res[(c, kd)].append(e17.beats(m, th))
rows = []
for c in C:
    m = np.array(mine[c]); row = {"entry": c, "cura": m[:, 2].mean(), "LR-=0": (m[:, 0] == 0).mean(), "inf": np.isinf(m[:, 0]).mean()}
    for kd in kinds: row[f"win_{kd[:4]}"] = (np.array(res[(c, kd)]) == 1).mean()
    row["win_all"] = np.mean([(np.array(res[(c, kd)]) == 1).mean() for kd in kinds])
    rows.append(row)
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
