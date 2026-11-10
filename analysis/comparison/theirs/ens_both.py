import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, "scripts")
sys.path.insert(0, r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/years")
from rehearse_lr import oof_predictions
from splits import splits
from src.blend_eval import fast_auc, fixed_k_threshold, key_score, logit_mean, ranking_key, test_draws
from src.data import read_training_data
from src.tuning import BEST_PARAMS_PATH
T = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison")
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
b = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")); a = SimpleNamespace(seed=7, repeats=10)
lg7 = oof_predictions("lightgbm", "lightgbm", b["lightgbm"]["params"], f, t, s, a)
x7 = oof_predictions("xgboost", "xgboost", b["xgboost"]["params"], f, t, s, a)
B7 = np.load(T / "theirs" / "oof_theirs.npy"); A7 = logit_mean(lg7, x7); E7 = logit_mean(A7, B7)
thr = lambda p, k: float(np.median([fixed_k_threshold(p[r], k) for r in range(len(p))]))
TH = {"A": 0.1489, "B": 0.168, "A+B ~10": thr(E7, 10.3), "A+B ~8": thr(E7, 8.3)}
print("limiares", {k: round(v, 4) for k, v in TH.items()})
FA = np.concatenate([logit_mean(np.load(T / "theirs" / f"fresh_lightgbm_{c}.npy"), np.load(T / "theirs" / f"fresh_xgboost_{c}.npy")) for c in (101, 202, 303)])
FB = np.concatenate([np.load(T / "theirs" / f"fresh_theirs_{c}.npy") for c in (101, 202, 303)])
FE = logit_mean(FA, FB); P = {"A": FA, "B": FB, "A+B ~10": FE, "A+B ~8": FE}
R = len(FA); dr = [test_draws(y, np.arange(len(y)), 500 + r, 150) for r in range(R)]
def rk(r): return {k: [ranking_key(y[te], P[k][r][te], TH[k]) for te in dr[r]] for k in P}
K = Parallel(n_jobs=-1)(delayed(rk)(r) for r in range(R))
rows = []
for k in P:
    ks = [x for r in range(R) for x in K[r][k]]
    rows.append(dict(entrada=k, auc=np.mean([fast_auc(y, P[k][r]) for r in range(R)]), lr0=100 * np.mean([x[1] == 0 for x in ks]),
                     inf=100 * np.mean([np.isinf(x[1]) for x in ks]), mortes_39=np.mean([y[np.argsort(P[k][r])[:39]].sum() for r in range(R)])))
print("\nDOBRAS NOVAS"); print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}" if v < 1 else f"{v:.2f}"))
for i, j in (("A+B ~10", "A"), ("A+B ~10", "B"), ("A+B ~8", "B"), ("A", "B")):
    v = np.array([100 * np.mean([key_score(p, q) for p, q in zip(K[r][i], K[r][j])]) for r in range(R)])
    print(f"  {i} x {j}: {v.mean():.1f}% ± {v.std(ddof=1)/np.sqrt(R):.1f}  {(v>50).sum()}/{(v<50).sum()}")
# Anos reais: limiares fixos escolhidos em todos os anos (como os das duas entradas)
O, H = np.load(T / "years" / "ours.npz"), np.load(T / "years" / "theirs.npz")
print("\nANOS (cura / óbitos entre cura; vitória do conjunto contra cada um em sorteios de 1.605)")
for name, (tr, te) in splits().items():
    yt = y[te]; E = {"A": (O[name], TH["A"]), "B": (H[name], TH["B"]), "A+B": (logit_mean(O[name], H[name]), TH["A+B ~10"])}
    rng = np.random.default_rng(0); n = len(te); idx = [rng.choice(n, 1605, replace=n < 3210) for _ in range(1000)]
    KK = {k: [ranking_key(yt[i], p[i], th) for i in idx] for k, (p, th) in E.items()}
    desc = " | ".join(f"{k}: {int((p < th).sum())}/{int(((p < th) & (yt == 1)).sum())}" for k, (p, th) in E.items())
    w = {j: 100 * np.mean([key_score(p, q) for p, q in zip(KK["A+B"], KK[j])]) for j in ("A", "B")}
    print(f"  {name:9s} {desc}   A+B x A {w['A']:.0f}%, A+B x B {w['B']:.0f}%")
