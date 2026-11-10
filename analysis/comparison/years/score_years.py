import sys
from pathlib import Path
import numpy as np, pandas as pd
D = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/years")
sys.path.insert(0, str(D)); sys.path.insert(0, "scripts")
import bootstrap  # noqa: F401
from splits import splits
from src.blend_eval import fast_auc, key_score, ranking_key
from src.data import read_training_data
_, t, _ = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
O, H = np.load(D / "ours.npz"), np.load(D / "theirs.npz")
rows, h2h = [], []
for name, (tr, te) in splits().items():
    yt = y[te]; n = len(te)
    q = lambda k: float(np.quantile(O[name + "_inner"], k / 1605))
    E = {"deles 0,168": (H[name], 0.168), "nosso ~10": (O[name], q(10)), "nosso ~12": (O[name], q(12)), "nosso 0,1489 fixo": (O[name], 0.1489)}
    rng = np.random.default_rng(0); B = 2000
    idx = [rng.choice(n, 1605, replace=n < 1605 * 2) for _ in range(B)]
    K = {}
    for k, (p, th) in E.items():
        cu = p < th
        tn, fn = int((cu & (yt == 0)).sum()), int((cu & (yt == 1)).sum())
        K[k] = [ranking_key(yt[i], p[i], th) for i in idx]
        rows.append(dict(divisao=name, n=n, entrada=k, limiar=th, auc=fast_auc(yt, p), cura_por_1605=1605 * cu.sum() / n,
                         obitos_entre_cura=fn, cura_total=int(cu.sum()), lr0=100 * np.mean([kk[1] == 0 for kk in K[k]]),
                         inf=100 * np.mean([np.isinf(kk[1]) for kk in K[k]])))
    for a in ("nosso ~10", "nosso ~12", "nosso 0,1489 fixo"):
        h2h.append(dict(divisao=name, confronto=f"{a} x deles", vitoria=100 * np.mean([key_score(x, z) for x, z in zip(K[a], K["deles 0,168"])])))
pd.set_option("display.width", 250)
r = pd.DataFrame(rows)
print(r.to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.1f}"))
print()
print(pd.DataFrame(h2h).pivot(index="divisao", columns="confronto", values="vitoria").round(1).to_string())
