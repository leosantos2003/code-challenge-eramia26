import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, "scripts")
from blend_search import member_candidates
from rehearse_lr import oof_predictions
from src.blend_eval import _threshold_outside, key_score, logit_mean, patient_halves, ranking_key, test_draws
from src.data import read_training_data
from src.tuning import BEST_PARAMS_PATH
T = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/theirs")
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
b = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")); a = SimpleNamespace(seed=7, repeats=10)
lg = oof_predictions("lightgbm", "lightgbm", b["lightgbm"]["params"], f, t, s, a)
B = np.load(T / "oof_theirs.npy")
cands = {}
for label, params in member_candidates("xgboost", b, 60):
    cands[label] = logit_mean(lg, oof_predictions(label, "xgboost", params, f, t, s, a))
import subprocess
head = json.loads(subprocess.check_output(["git", "show", "HEAD~1:artifacts/tuning/best_params.json"]))
print(len(cands), "candidatos; t3657 é", [k for k in cands if k == "xgboost"], "(rótulo dos parâmetros atuais)", flush=True)
HA, HB = patient_halves(y)
D = {"A": [test_draws(y, HA, r, 200) for r in range(10)], "B": [test_draws(y, HB, r, 200) for r in range(10)]}
def theirs_keys(h):
    return [[ranking_key(y[te], B[r][te], 0.168) for te in d] for r, d in enumerate(D[h])]
BK = {h: theirs_keys(h) for h in D}
def score(name, h):
    p = cands[name]
    return float(np.mean([100 * np.mean([key_score(ranking_key(y[te], p[r][te], _threshold_outside(p[r], te, 10)), BK[h][r][i])
                                          for i, te in enumerate(d)]) for r, d in enumerate(D[h])]))
jobs = [(n, h) for n in cands for h in "AB"]
res = dict(zip(jobs, Parallel(n_jobs=-1)(delayed(score)(n, h) for n, h in jobs)))
tab = pd.DataFrame([{"cand": n, "A": res[(n, "A")], "B": res[(n, "B")]} for n in cands])
for pick, judge in (("A", "B"), ("B", "A")):
    best = tab.sort_values(pick, ascending=False).iloc[0]
    top5 = tab.sort_values(pick, ascending=False).head(5)
    print(f"\nescolha na metade {pick} -> julgamento na metade {judge}:")
    print(f"  escolhido: {best.cand}  ({best[pick]:.1f}% na {pick}) -> {best[judge]:.1f}% na {judge}")
    print(f"  média dos 5 melhores em {pick}: {top5[judge].mean():.1f}% na {judge}")
    print(f"  mediana de todos os {len(tab)} candidatos na {judge}: {tab[judge].median():.1f}%  (acima de 50: {(tab[judge] > 50).sum()})")
print(f"\ncorrelação entre metades (postos) das vitórias: {tab[['A','B']].corr(method='spearman').iloc[0,1]:.2f}")
print("t3657 (atual):", tab[tab.cand == "xgboost"][["A", "B"]].round(1).to_dict("records"))
print("posição do t3657 em A:", int((tab.A > float(tab[tab.cand == 'xgboost'].A)).sum()) + 1, "e em B:", int((tab.B > float(tab[tab.cand == 'xgboost'].B)).sum()) + 1)
