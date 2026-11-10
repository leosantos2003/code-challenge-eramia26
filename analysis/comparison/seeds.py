import json, subprocess, sys, time, warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold
sys.path.insert(0, "scripts")
from rehearse_lr import oof_predictions
from src.blend_eval import _threshold_outside, fast_auc, fixed_k_threshold, logit_mean, patient_halves, ranking_key, test_draws
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.models import make_model
from src.quiet import silenced
from src.tuning import BEST_PARAMS_PATH

CACHE = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/seed_oof"); CACHE.mkdir(exist_ok=True)
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
head = json.loads(subprocess.check_output(["git", "show", "HEAD:artifacts/tuning/best_params.json"]))
a = SimpleNamespace(seed=7, repeats=10)
splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=7).split(f, t))
SEEDS = [RANDOM_STATE, 1, 2, 3, 4]
M = {"lgb": ("lightgbm", best["lightgbm"]["params"]), "x3657": ("xgboost", best["xgboost"]["params"]), "x216": ("xgboost", head["xgboost"]["params"])}
print("t3657?", best["xgboost"]["trial_number"], "t216?", head["xgboost"]["trial_number"], "RANDOM_STATE", RANDOM_STATE, flush=True)
def oof(key, seed):
    path = CACHE / f"{key}_{seed}.npy"
    if path.exists(): return np.load(path)
    name, params = M[key]; start = time.time()
    o = np.zeros((10, len(y)))
    for step, (tr, va) in enumerate(splits):
        with warnings.catch_warnings(), silenced():
            warnings.simplefilter("ignore")
            m = make_model(name, s, seed, **params); m.fit(f.iloc[tr], t.iloc[tr])
            o[step // 5, va] = m.predict_proba(f.iloc[va])[:, 1]
    np.save(path, o); print(f"  {key} seed {seed}: {time.time()-start:.0f}s", flush=True)
    return o
P = {k: {sd: oof(k, sd) for sd in SEEDS} for k in M}
cached = {"lgb": oof_predictions("lightgbm", "lightgbm", M["lgb"][1], f, t, s, a), "x3657": oof_predictions("xgboost", "xgboost", M["x3657"][1], f, t, s, a)}
for k, c in cached.items():
    print("reproduz cache", k, "dif. máx", float(np.abs(P[k][RANDOM_STATE] - c).max()), flush=True)
tp = oof_predictions("tabpfn_finetuned", "tabpfn_finetuned", best["tabpfn_finetuned"]["params"], f, t, s, a)
avg = {k: logit_mean(*P[k].values()) for k in M}
one = {k: P[k][RANDOM_STATE] for k in M}
full = np.arange(len(y)); A, B = patient_halves(y)
D = {"all": [test_draws(y, full, r, 200) for r in range(10)], "A": [test_draws(y, A, r, 200) for r in range(10)], "B": [test_draws(y, B, r, 200) for r in range(10)]}
d39 = lambda p: float(np.mean([y[np.argsort(p[r])[:39]].sum() for r in range(10)]))
auc = lambda p: float(np.mean([fast_auc(y, p[r]) for r in range(10)]))
def beats(ka, kb):
    """Regulamento: mesma faixa se as AUC (3 casas) diferem até 0,010; depois menor LR-, depois maior F1."""
    (a, la, fa), (b, lb, fb) = ka, kb
    if abs(a - b) > 0.010 + 1e-9: return 1. if a > b else 0.
    if la != lb: return 1. if la < lb else 0.
    if fa != fb: return 1. if fa < fb else 0.
    return .5
def rule_key(yy, p, th):
    fixed = ranking_key(yy, p, th)
    return (round(fast_auc(yy, p), 3), fixed[1], fixed[2])
def h2h(pa, ka, pb, kb, ds):
    out = []
    for r, d in enumerate(ds):
        sc = 0.
        for te in d:
            sc += beats(rule_key(y[te], pa[r][te], _threshold_outside(pa[r], te, ka)),
                        rule_key(y[te], pb[r][te], _threshold_outside(pb[r], te, kb)))
        out.append(100 * sc / len(d))
    return np.array(out)
def h2h_old(pa, ka, pb, kb, ds):
    out = []
    for r, d in enumerate(ds):
        sc = 0.
        for te in d:
            ma = ranking_key(y[te], pa[r][te], _threshold_outside(pa[r], te, ka))
            mb = ranking_key(y[te], pb[r][te], _threshold_outside(pb[r], te, kb))
            sc += 1. if ma < mb else .5 if ma == mb else 0.
        out.append(100 * sc / len(d))
    return np.array(out)
def split_share(pa, pb, ds):
    # fração dos sorteios em que a chave antiga decidiu pela AUC (faixas fixas diferentes)
    n = m = 0
    for r, d in enumerate(ds):
        for te in d:
            n += 1; m += int(np.floor(round(fast_auc(y[te], pa[r][te]), 3) / .01 + 1e-9) != np.floor(round(fast_auc(y[te], pb[r][te]), 3) / .01 + 1e-9))
    return 100 * m / n
def rates(p, k):
    z = i = n = 0; cu = []
    for r, d in enumerate(D["all"]):
        for te in d:
            kp = np.ones(len(y), bool); kp[te] = False
            c = p[r][te] < fixed_k_threshold(p[r][kp], k); cu.append(c.sum())
            z += int((c & (y[te] == 1)).sum() == 0); i += int((c & (y[te] == 0)).sum() == 0); n += 1
    return 100 * z / n, 100 * i / n, float(np.mean(cu))
cur1 = logit_mean(one["lgb"], tp, one["x3657"]); cur5 = logit_mean(avg["lgb"], tp, avg["x3657"])
C = {"atual 1 semente k10": (cur1, 10), "atual 5 sem. k10": (cur5, 10), "atual 5 sem. k8": (cur5, 8),
     "lgb+tabpfn+x216 5 sem. k10": (logit_mean(avg["lgb"], tp, avg["x216"]), 10),
     "lgb+tabpfn 5 sem. k10": (logit_mean(avg["lgb"], tp), 10),
     "receita lgb+x216 5 sem. k8": (logit_mean(avg["lgb"], avg["x216"]), 8),
     "receita lgb+x216 5 sem. k10": (logit_mean(avg["lgb"], avg["x216"]), 10),
     "receita lgb+x3657 5 sem. k8": (logit_mean(avg["lgb"], avg["x3657"]), 8),
     "receita lgb+x3657 5 sem. k10": (logit_mean(avg["lgb"], avg["x3657"]), 10)}
def row(n):
    p, k = C[n]; z, i, c = rates(p, k)
    r = dict(c=n, auc=auc(p), d39=d39(p), lr0=z, inf=i, cura=c)
    for tag, (rp, rk) in (("cur1", C["atual 1 semente k10"]), ("cur5", C["atual 5 sem. k10"])):
        v = h2h(rp, rk, p, k, D["all"]); r[tag] = v.mean(); r[tag + "_rep"] = f"{(v > 50).sum()}/{(v < 50).sum()}"
    for h in "AB":
        r["cur5_" + h] = h2h(C["atual 5 sem. k10"][0], 10, p, k, D[h]).mean()
    r["cur1_antiga"] = h2h_old(C["atual 1 semente k10"][0], 10, p, k, D["all"]).mean()
    return r
pd.set_option("display.width", 250)
print("\n(cur1/cur5 = % em que a atual com 1/5 sementes vence a linha)")
print(pd.DataFrame(Parallel(n_jobs=-1)(delayed(row)(n) for n in C)).to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.1f}"))
def sd_row(sd):
    n3 = logit_mean(P["lgb"][sd], tp, P["x3657"][sd]); o3 = logit_mean(P["lgb"][sd], tp, P["x216"][sd])
    v = h2h(n3, 10, o3, 10, D["all"]); vb = h2h(n3, 10, o3, 10, D["B"]); va = h2h(n3, 10, o3, 10, D["A"])
    return dict(semente=sd, auc_3657=auc(n3), auc_216=auc(o3), d39_3657=d39(n3), d39_216=d39(o3), lr0_3657=rates(n3, 10)[0], lr0_216=rates(o3, 10)[0],
                vence=v.mean(), rep=f"{(v > 50).sum()}/{(v < 50).sum()}", A=va.mean(), B=vb.mean(),
                vence_antiga=h2h_old(n3, 10, o3, 10, D["all"]).mean(), faixa_dif=split_share(n3, o3, D["all"]))
print("\nt3657 contra t216 em cada semente (blend com LGB e TabPFN-ft, ~10 cura):")
print(pd.DataFrame(Parallel(n_jobs=5)(delayed(sd_row)(sd) for sd in SEEDS)).to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.1f}"))

# Decisões anteriores, com a regra correta (1 semente, como foram tomadas)
lg1, x1, x2 = one["lgb"], one["x3657"], one["x216"]
E = {"atual k10 x lgb+tabpfn k10": (cur1, 10, logit_mean(lg1, tp), 10),
     "atual k10 x lgb+tabpfn+x216 k10": (cur1, 10, logit_mean(lg1, tp, x2), 10),
     "lgb+tabpfn+x216 k10 x lgb+tabpfn k10": (logit_mean(lg1, tp, x2), 10, logit_mean(lg1, tp), 10),
     "atual k10 x atual k8": (cur1, 10, cur1, 8), "atual k10 x atual k6": (cur1, 10, cur1, 6), "atual k10 x atual k12": (cur1, 10, cur1, 12),
     "atual k10 x lgb+x216 k8": (cur1, 10, logit_mean(lg1, x2), 8), "atual k10 x lgb+x216 k6": (cur1, 10, logit_mean(lg1, x2), 6),
     "atual k10 x lgb+x3657 k8": (cur1, 10, logit_mean(lg1, x1), 8),
     "atual k10 x lgb só k10": (cur1, 10, lg1, 10)}
def e_row(n):
    pa, ka, pb, kb = E[n]
    v = h2h(pa, ka, pb, kb, D["all"]); va = h2h(pa, ka, pb, kb, D["A"]); vb = h2h(pa, ka, pb, kb, D["B"])
    return dict(confronto=n, nova=v.mean(), rep=f"{(v > 50).sum()}/{(v < 50).sum()}", A=va.mean(), B=vb.mean(), antiga=h2h_old(pa, ka, pb, kb, D["all"]).mean())
print("Decisões anteriores (1 semente), vitória do primeiro:")
print(pd.DataFrame(Parallel(n_jobs=-1)(delayed(e_row)(n) for n in E)).to_string(index=False, float_format=lambda v: f"{v:.1f}"))
