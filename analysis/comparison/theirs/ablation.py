import sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, "scripts")
import bootstrap  # noqa: F401
from src.blend_eval import _threshold_outside, fast_auc, key_score, logit_mean, ranking_key, test_draws
from src.data import read_training_data
T = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/theirs")
_, t, _ = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
L = lambda name: np.concatenate([np.load(T / f"fresh_{name}_{c}.npy") for c in (101, 202)])
oL, oX, hL, hX = L("lightgbm"), L("xgboost"), L("hislgb"), L("hisxgb")
hB = np.concatenate([np.load(T / f"fresh_theirs_{c}.npy") for c in (101, 202)])
pm = lambda *p: np.mean(p, axis=0)
C = {"nosso LGB só": oL, "nosso XGB só": oX, "LGB dele só": hL, "XGB dele só": hX,
     "nosso LGB + nosso XGB (logit)": logit_mean(oL, oX), "nosso LGB + nosso XGB (média prob)": pm(oL, oX),
     "nosso LGB + XGB dele": logit_mean(oL, hX), "LGB dele + nosso XGB": logit_mean(hL, oX),
     "dele (média prob, como entregue)": hB, "dele (logit)": logit_mean(hL, hX),
     "LGB dele COM peso balanced": L("hislgbbal"), "nosso LGB SEM peso": L("lgbnobal"), "nosso XGB com spw=1": L("xgbspw1"),
     "dele com LGB balanced (média prob)": pm(L("hislgbbal"), hX), "nosso sem pesos (logit)": logit_mean(L("lgbnobal"), L("xgbspw1"))}
R = len(oL); dr = [test_draws(y, np.arange(len(y)), 700 + r, 150) for r in range(R)]
ref = lambda r: [ranking_key(y[te], hB[r][te], _threshold_outside(hB[r], te, 10)) for te in dr[r]]
REF = Parallel(n_jobs=-1)(delayed(ref)(r) for r in range(R))
def ev(name):
    p = C[name]; win = []; z = 0; m = 0
    for r in range(R):
        s = 0
        for i, te in enumerate(dr[r]):
            k = ranking_key(y[te], p[r][te], _threshold_outside(p[r], te, 10)); s += key_score(k, REF[r][i]); z += k[1] == 0; m += 1
        win.append(100 * s / len(dr[r]))
    win = np.array(win)
    return dict(modelo=name, auc=np.mean([fast_auc(y, p[r]) for r in range(R)]), mortes_39=np.mean([y[np.argsort(p[r])[:39]].sum() for r in range(R)]),
                mortes_100=np.mean([y[np.argsort(p[r])[:100]].sum() for r in range(R)]), lr0_k10=100 * z / m, vence_dele_k10=win.mean(), rep=f"{(win>50).sum()}/{(win<50).sum()}")
pd.set_option("display.width", 220)
print("dobras novas (12 repetições), todos com ~10 cura; referência = entrada dele também com ~10")
print(pd.DataFrame(Parallel(n_jobs=-1)(delayed(ev)(n) for n in C)).to_string(index=False, float_format=lambda v: f"{v:.4f}" if v < 1 else f"{v:.2f}"))
