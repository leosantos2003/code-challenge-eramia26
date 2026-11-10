import json, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, "scripts")
from rehearse_lr import oof_predictions
from src.blend_eval import BAND, fast_auc, fixed_k_threshold, key_score, logit, logit_mean, ranking_key, test_draws
from src.data import read_training_data
from src.tuning import BEST_PARAMS_PATH
T = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/theirs")
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy(); n = len(y)
b = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")); a = SimpleNamespace(seed=7, repeats=10)
o7 = lambda m, p=None: oof_predictions(m, m, p or b[m]["params"], f, t, s, a)
lg7, x7, tp7 = o7("lightgbm"), o7("xgboost"), o7("tabpfn_finetuned")
A7 = logit_mean(lg7, x7); B7 = np.load(T / "oof_theirs.npy")
# limiares fixos escolhidos nas dobras antigas (semente 7), como se faria antes do teste
thr = lambda p, k: float(np.median([fixed_k_threshold(p[r], k) for r in range(len(p))]))
TH = {"A": 0.1489, "A@8": thr(A7, 8.3), "A@6": thr(A7, 6), "A@12": thr(A7, 12), "B": 0.168, "B@10": thr(B7, 10.3), "B@6": thr(B7, 6), "B@12": thr(B7, 12)}
print("limiares:", {k: round(v, 4) for k, v in TH.items()}, flush=True)
# dobras novas: 3 sementes x 6 repetições = 18 repetições
FA = np.concatenate([logit_mean(np.load(T / f"fresh_lightgbm_{cs}.npy"), np.load(T / f"fresh_xgboost_{cs}.npy")) for cs in (101, 202, 303)])
FB = np.concatenate([np.load(T / f"fresh_theirs_{cs}.npy") for cs in (101, 202, 303)])
R = len(FA); full = np.arange(n)
draws = [test_draws(y, full, 500 + r, 150) for r in range(R)]
ENT = {k: (FA if k.startswith("A") else FB, v) for k, v in TH.items()}
def rep_keys(r):
    out = {}
    for k, (p, th) in ENT.items():
        out[k] = [ranking_key(y[te], p[r][te], th) for te in draws[r]]
    return out
KEYS = Parallel(n_jobs=-1)(delayed(rep_keys)(r) for r in range(R))
def pair(i, j):
    v = np.array([100 * np.mean([key_score(ka, kb) for ka, kb in zip(KEYS[r][i], KEYS[r][j])]) for r in range(R)])
    return v.mean(), v.std(ddof=1) / np.sqrt(R), int((v > 50).sum()), int((v < 50).sum())
rows = []
for k, (p, th) in ENT.items():
    ks = [kk for r in range(R) for kk in KEYS[r][k]]
    cura = np.mean([(p[r][te] < th).sum() for r in range(R) for te in draws[r]])
    rows.append(dict(entrada=k, limiar=th, auc=np.mean([fast_auc(y, p[r]) for r in range(R)]), cura=cura,
                     lr0=100 * np.mean([kk[1] == 0 for kk in ks]), inf=100 * np.mean([np.isinf(kk[1]) for kk in ks]),
                     mortes_39=np.mean([y[np.argsort(p[r])[:39]].sum() for r in range(R)])))
pd.set_option("display.width", 220)
print("\nDOBRAS NOVAS (18 repetições x 150 sorteios; A = nosso LGB+XGB t3657, B = deles)")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}" if v < 1 else f"{v:.2f}"))
print("\nconfrontos (vitória do primeiro; média ± erro padrão entre repetições; repetições ganhas/perdidas):")
for i, j in (("A", "B"), ("A@8", "B"), ("A", "B@10"), ("A@8", "B@10"), ("B@10", "B"), ("A", "A@8"), ("A", "A@12"), ("B@12", "B")):
    m, se, w, l = pair(i, j); print(f"  {i:5s} x {j:5s}: {m:5.1f}% ± {se:.1f}  {w}/{l}")
# Campo: todas as entradas juntas, faixas relativas à maior AUC
def field_rank(r):
    names = list(ENT); res = {k: [] for k in names}
    for d in range(len(draws[r])):
        ks = {k: KEYS[r][k][d] for k in names}
        left = sorted(names, key=lambda k: -ks[k][0]); band = {}; bnum = 0
        while left:
            top = ks[left[0]][0]; grp = [k for k in left if top - ks[k][0] <= BAND + 1e-9]
            for k in grp: band[k] = bnum
            left = [k for k in left if k not in grp]; bnum += 1
        order = sorted(names, key=lambda k: (band[k], ks[k][1], -ks[k][2]))
        for k in names:
            better = sum(1 for o in names if (band[o], ks[o][1], -ks[o][2]) < (band[k], ks[k][1], -ks[k][2]))
            ties = sum(1 for o in names if (band[o], ks[o][1], -ks[o][2]) == (band[k], ks[k][1], -ks[k][2])) - 1
            res[k].append(1 + better + ties / 2)
    return {k: np.mean(v) for k, v in res.items()}
FR = Parallel(n_jobs=-1)(delayed(field_rank)(r) for r in range(R))
print("\nCAMPO com as 8 entradas (posição média, 1 = melhor):")
print("  " + ", ".join(f"{k}: {np.mean([fr[k] for fr in FR]):.2f}" for k in ENT))
# Deslocamento de risco nas dobras novas
print("\nDESLOCAMENTO de risco (logit +d), dobras novas: cura, LR-=0 %, LR-=inf %")
for d in (0.12, 0.24):
    line = []
    for k in ("A", "A@12", "B", "B@10"):
        p, th = ENT[k]; c = z = i = m = 0
        for r in range(R):
            lp = logit(p[r]) + d
            for te in draws[r][:60]:
                cu = lp[te] < logit(np.array([th]))[0]; c += cu.sum(); m += 1
                z += int((cu & (y[te] == 1)).sum() == 0 and cu.sum() > 0); i += int((cu & (y[te] == 0)).sum() == 0)
        line.append(f"{k}: {c/m:.1f}, {100*z/m:.0f}%, {100*i/m:.1f}%")
    print(f"  d={d}: " + " | ".join(line))
# Seleção: o mesmo confronto nas dobras antigas, onde t3657 foi escolhido
d7 = [test_draws(y, full, r, 200) for r in range(10)]
def old(i):
    pa, ta, pb, tb = (A7, TH["A"], B7, TH["B"])
    return 100 * np.mean([key_score(ranking_key(y[te], pa[i][te], ta), ranking_key(y[te], pb[i][te], tb)) for te in d7[i]])
v = np.array(Parallel(n_jobs=-1)(delayed(old)(i) for i in range(10)))
print(f"\nA x B nas dobras antigas (onde t3657 foi escolhido): {v.mean():.1f}%  {(v>50).sum()}/{(v<50).sum()}")
