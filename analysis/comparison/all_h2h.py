import json, sys, subprocess
from types import SimpleNamespace
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, "scripts")
from rehearse_lr import oof_predictions
from src.blend_eval import fast_auc, logit_mean, patient_halves, test_draws, win_rates, fixed_k_threshold
from src.data import read_training_data
from src.tuning import BEST_PARAMS_PATH
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
head = json.loads(subprocess.check_output(["git", "show", "HEAD:artifacts/tuning/best_params.json"]))
a = SimpleNamespace(seed=7, repeats=10)
o = lambda m, p=None: oof_predictions(m, m, p or best[m]["params"], f, t, s, a)
lg, tp, x, cb, rf, eb = o("lightgbm"), o("tabpfn_finetuned"), o("xgboost"), o("catboost"), o("random_forest"), o("ebm")
x216 = o("xgboost", head["xgboost"]["params"])
cur = logit_mean(lg, tp, x)
C = {"ATUAL lgb+tabpfn+xgb3657 k10": (cur, 10),
     "ATUAL k8": (cur, 8), "ATUAL k6": (cur, 6),
     "lgb+tabpfn+xgb216 k10": (logit_mean(lg, tp, x216), 10),
     "lgb+tabpfn k10": (logit_mean(lg, tp), 10), "lgb+tabpfn k6": (logit_mean(lg, tp), 6),
     "proxy amigo lgb+xgb216 k8": (logit_mean(lg, x216), 8),
     "proxy amigo lgb+xgb3657 k8": (logit_mean(lg, x), 8),
     "proxy amigo lgb+xgb216 k6": (logit_mean(lg, x216), 6),
     "lgb só k10": (lg, 10), "xgb216 só k10": (x216, 10), "catboost só k10": (cb, 10),
     "tabpfn só k10": (tp, 10), "rf só k10": (rf, 10), "ebm só k10": (eb, 10)}
full = np.arange(len(y))
draws = [test_draws(y, full, r, 200) for r in range(10)]
A, B = patient_halves(y)
drawsA = [test_draws(y, A, r, 200) for r in range(10)]; drawsB = [test_draws(y, B, r, 200) for r in range(10)]
def stats(p, k):
    z = i = 0; n = 0; cura = []
    for r, d in enumerate(draws):
        for te in d:
            kp = np.ones(len(y), bool); kp[te] = False
            th = fixed_k_threshold(p[r][kp], k)
            c = p[r][te] < th; cura.append(c.sum())
            z += int((c & (y[te] == 1)).sum() == 0); i += int((c & (y[te] == 0)).sum() == 0); n += 1
    return 100*z/n, 100*i/n, float(np.mean(cura))
# cada linha com seu k contra a referência ATUAL k10: win_rates usa o mesmo k, então comparamos manualmente
from src.blend_eval import ranking_key, _threshold_outside
def h2h(pa, ka, pb, kb, ds):
    out = []
    for r, d in enumerate(ds):
        s = 0.
        for te in d:
            ma = ranking_key(y[te], pa[r][te], _threshold_outside(pa[r], te, ka))
            mb = ranking_key(y[te], pb[r][te], _threshold_outside(pb[r], te, kb))
            s += 1. if ma < mb else .5 if ma == mb else 0.
        out.append(100*s/len(d))
    return np.array(out)
refp, refk = C["ATUAL lgb+tabpfn+xgb3657 k10"]
def row(n):
    p, k = C[n]
    auc = np.mean([fast_auc(y, p[r]) for r in range(10)])
    z, i, c = stats(p, k)
    v = h2h(refp, refk, p, k, draws) if n != "ATUAL lgb+tabpfn+xgb3657 k10" else np.full(10, np.nan)
    vb = h2h(refp, refk, p, k, drawsB) if n != "ATUAL lgb+tabpfn+xgb3657 k10" else np.full(10, np.nan)
    va = h2h(refp, refk, p, k, drawsA) if n != "ATUAL lgb+tabpfn+xgb3657 k10" else np.full(10, np.nan)
    return dict(c=n, auc=auc, d39=np.mean([y[np.argsort(p[r])[:39]].sum() for r in range(10)]), lr0=z, inf=i, cura=c,
                atual_vence=np.nanmean(v), rep=f"{int((v>50).sum())}/{int((v<50).sum())}", A=np.nanmean(va), B=np.nanmean(vb))
print(pd.DataFrame(Parallel(n_jobs=-1)(delayed(row)(n) for n in C)).to_string(index=False, float_format=lambda v: f"{v:.4f}" if v < 1 else f"{v:.1f}"))
