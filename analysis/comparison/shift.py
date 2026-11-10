import json, subprocess, sys, time, warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
sys.path.insert(0, "scripts")
from rehearse_lr import oof_predictions
from src.blend_eval import fast_auc, logit, logit_mean
from src.config import RANDOM_STATE
from src.data import read_training_data
from src.models import make_model
from src.quiet import silenced
from src.tuning import BEST_PARAMS_PATH
OUT = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/shift"); OUT.mkdir(exist_ok=True)
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
head = json.loads(subprocess.check_output(["git", "show", "HEAD:artifacts/tuning/best_params.json"]))
M = {"lgb": ("lightgbm", best["lightgbm"]["params"]), "tp": ("tabpfn_finetuned", best["tabpfn_finetuned"]["params"]),
     "x3657": ("xgboost", best["xgboost"]["params"]), "x216": ("xgboost", head["xgboost"]["params"])}
def stats(p_te, y_te, thr, n=1605, B=2000, seed=0):
    rng = np.random.default_rng(seed); cura = z = inf = 0; lst = []
    for _ in range(B):
        i = rng.integers(0, len(y_te), n); c = p_te[i] < thr; yy = y_te[i]
        lst.append(c.sum()); z += int((c & (yy == 1)).sum() == 0 and c.sum() > 0); inf += int((c & (yy == 0)).sum() == 0)
    return float(np.mean(lst)), 100 * z / B, 100 * inf / B
CONFIGS = {"sua k6": (("lgb","tp","x3657"), 6), "sua k8": (("lgb","tp","x3657"), 8), "sua k10": (("lgb","tp","x3657"), 10), "sua k12": (("lgb","tp","x3657"), 12),
           "receita x216 k8": (("lgb","x216"), 8), "receita x3657 k8": (("lgb","x3657"), 8)}
y_all = y; rows = []
UF = f["sociodemografico4"].to_numpy()
idx = np.arange(len(y))
ctrl, _ = train_test_split(idx, train_size=2122, stratify=y, random_state=11)
GROUPS = {"controle aleatório": ctrl, "SP": idx[UF == 26], "PR": idx[UF == 18], "MG": idx[UF == 11], "GO": idx[UF == 9], "SC": idx[UF == 24], "RS": idx[UF == 23]}
def fit_pred(key, tr, te, seed=RANDOM_STATE):
    name, params = M[key]
    with warnings.catch_warnings(), silenced():
        warnings.simplefilter("ignore")
        m = make_model(name, s, seed, **params); m.fit(f.iloc[tr], t.iloc[tr])
        return m.predict_proba(f.iloc[te])[:, 1]
for g, te in GROUPS.items():
    path = OUT / f"{g}.npz"
    if path.exists():
        z_ = np.load(path); test, inner = {k: z_["te_"+k] for k in M}, {k: z_["in_"+k] for k in M}
    else:
        st = time.time(); tr = np.setdiff1d(idx, te); test, inner = {}, {}
        for k in M:
            test[k] = fit_pred(k, tr, te); o = np.zeros(len(tr))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(tr, y[tr]):
                o[b] = fit_pred(k, tr[a], tr[b])
            inner[k] = o
        np.savez(path, **{"te_"+k: v for k, v in test.items()}, **{"in_"+k: v for k, v in inner.items()})
        print(f"[{g}] n={len(te)} {time.time()-st:.0f}s", flush=True)
    for cname, (mem, k) in CONFIGS.items():
        pi = logit_mean(*(inner[m] for m in mem)); pt = logit_mean(*(test[m] for m in mem))
        thr = float(np.quantile(pi, k / 1605))
        c, z, inf = stats(pt, y[te], thr)
        rows.append(dict(grupo=g, n=len(te), mort=y[te].mean(), config=cname, auc=fast_auc(y[te], pt), limiar=thr, risco_medio_logit=float(np.mean(logit(pt)) - np.mean(logit(pi))), cura=c, lr0=z, inf=inf))
    print(pd.DataFrame(rows[-len(CONFIGS):]).drop(columns=["n","mort"]).to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}"), flush=True)
pd.DataFrame(rows).to_csv(OUT / "holdout.csv", index=False)
# Deslocamento uniforme de risco, calibrado na receita
a = SimpleNamespace(seed=7, repeats=10)
o = {k: oof_predictions({"lgb":"lightgbm","tp":"tabpfn_finetuned","x3657":"xgboost","x216":"xgboost"}[k], M[k][0], M[k][1], f, t, s, a) for k in M}
def shifted(mem, k, d, B=300):
    P = logit_mean(*(o[m] for m in mem)); cs = zs = infs = n = 0; lst = []
    for r in range(10):
        lp = logit(P[r]); thr = np.quantile(lp, k / 1605)
        rng = np.random.default_rng(r)
        for _ in range(B):
            i = rng.integers(0, len(y), 1605); c = lp[i] + d < thr; yy = y[i]
            lst.append(c.sum()); zs += int((c & (yy == 1)).sum() == 0 and c.sum() > 0); infs += int((c & (yy == 0)).sum() == 0); n += 1
    return float(np.mean(lst)), 100*zs/n, 100*infs/n
grid = np.arange(0, 1.51, .02)
print("\nDeslocamento que leva a receita de ~8 a ~1,7 cura:", flush=True)
for name, mem in (("receita x216", ("lgb","x216")), ("receita x3657", ("lgb","x3657"))):
    cs = [shifted(mem, 8, d, B=40)[0] for d in grid]; d = float(grid[int(np.argmin(np.abs(np.array(cs) - 1.7)))])
    print(f"  {name}: delta={d:.2f}, em logit, fica {shifted(mem, 8, d)}", flush=True)
    for cname, (m2, k) in CONFIGS.items():
        print(f"    {cname:18s} cura, LR-=0 %, LR-=inf %: {shifted(m2, k, d)}", flush=True)
for d in (0, .1, .2, .3, .4, .5, .7):
    print(f"delta {d}: " + " | ".join(f"{c}: {shifted(*CONFIGS[c], d)}" for c in ("sua k10", "sua k8", "receita x216 k8")), flush=True)
