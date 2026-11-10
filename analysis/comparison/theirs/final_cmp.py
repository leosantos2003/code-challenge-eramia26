import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, "scripts")
sys.path.insert(0, r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/years")
from rehearse_lr import oof_predictions
from splits import splits
from src.blend_eval import BAND, fast_auc, fixed_k_threshold, key_score, logit, logit_mean, ranking_key, test_draws
from src.data import read_training_data
from src.tuning import BEST_PARAMS_PATH
T = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison")
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
b = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")); a = SimpleNamespace(seed=7, repeats=10)
A7 = logit_mean(oof_predictions("lightgbm", "lightgbm", b["lightgbm"]["params"], f, t, s, a), oof_predictions("xgboost", "xgboost", b["xgboost"]["params"], f, t, s, a))
B7 = np.load(T / "theirs" / "oof_theirs.npy"); E7 = logit_mean(A7, B7)
thr = lambda p, k: float(np.median([fixed_k_threshold(p[r], k) for r in range(len(p))]))
ENT = {"A10": ("A", thr(A7, 10.3)), "A12": ("A", thr(A7, 12)), "E10": ("E", thr(E7, 10.3)), "E12": ("E", thr(E7, 12)), "E14": ("E", thr(E7, 14)), "B": ("B", 0.168)}
print("limiares", {k: round(v[1], 4) for k, v in ENT.items()})
FA = np.concatenate([logit_mean(np.load(T / "theirs" / f"fresh_lightgbm_{c}.npy"), np.load(T / "theirs" / f"fresh_xgboost_{c}.npy")) for c in (101, 202, 303)])
FB = np.concatenate([np.load(T / "theirs" / f"fresh_theirs_{c}.npy") for c in (101, 202, 303)])
M = {"A": FA, "B": FB, "E": logit_mean(FA, FB)}; R = len(FA)
dr = [test_draws(y, np.arange(len(y)), 500 + r, 150) for r in range(R)]
def rk(r): return {k: [ranking_key(y[te], M[m][r][te], th) for te in dr[r]] for k, (m, th) in ENT.items()}
K = Parallel(n_jobs=-1)(delayed(rk)(r) for r in range(R))
names = list(ENT)
print("\nDOBRAS NOVAS: vitória da linha contra a coluna (repetições ganhas/perdidas)")
tab = pd.DataFrame(index=names, columns=names, dtype=object)
for i in names:
    for j in names:
        if i == j: tab.loc[i, j] = "—"; continue
        v = np.array([100 * np.mean([key_score(p, q) for p, q in zip(K[r][i], K[r][j])]) for r in range(R)])
        tab.loc[i, j] = f"{v.mean():.0f} ({(v>50).sum()}/{(v<50).sum()})"
print(tab.to_string())
for k, (m, th) in ENT.items():
    ks = [x for r in range(R) for x in K[r][k]]
    print(f"  {k}: cura {np.mean([(M[m][r][te] < th).sum() for r in range(R) for te in dr[r]]):.1f}, LR-=0 {100*np.mean([x[1]==0 for x in ks]):.0f}%, inf {100*np.mean([np.isinf(x[1]) for x in ks]):.2f}%")
def field(keys):
    left = sorted(keys, key=lambda k: -keys[k][0]); band = {}; bn = 0
    while left:
        top = keys[left[0]][0]; g = [k for k in left if top - keys[k][0] <= BAND + 1e-9]
        for k in g: band[k] = bn
        left = [k for k in left if k not in g]; bn += 1
    key = {k: (band[k], keys[k][1], -keys[k][2]) for k in keys}
    return {k: 1 + sum(key[o] < key[k] for o in keys) + (sum(key[o] == key[k] for o in keys) - 1) / 2 for k in keys}
fr = [field({k: K[r][k][d] for k in names}) for r in range(R) for d in range(len(dr[r]))]
print("\nCAMPO (posição média entre as 6, dobras novas):", {k: round(np.mean([x[k] for x in fr]), 2) for k in names})
O, H = np.load(T / "years" / "ours.npz"), np.load(T / "years" / "theirs.npz")
print("\nANOS: cura/óbitos e posição média no campo das 6 (sorteios de 1.605)")
tot = {k: [] for k in names}
for name, (tr, te) in splits().items():
    yt = y[te]; MM = {"A": O[name], "B": H[name], "E": logit_mean(O[name], H[name])}
    rng = np.random.default_rng(0); n = len(te); idx = [rng.choice(n, 1605, replace=n < 3210) for _ in range(1000)]
    fk = [field({k: ranking_key(yt[i], MM[m][i], th) for k, (m, th) in ENT.items()}) for i in idx]
    pos = {k: np.mean([x[k] for x in fk]) for k in names}
    for k in names: tot[k].append(pos[k])
    print(f"  {name:9s} " + " | ".join(f"{k} {int((MM[m] < th).sum())}/{int(((MM[m] < th) & (yt == 1)).sum())} pos {pos[k]:.1f}" for k, (m, th) in ENT.items()))
print("  média das posições nos 7 cortes:", {k: round(np.mean(v), 2) for k, v in tot.items()})
print("  média só nos 3 cortes para frente:", {k: round(np.mean(v[:3]), 2) for k, v in tot.items()})
