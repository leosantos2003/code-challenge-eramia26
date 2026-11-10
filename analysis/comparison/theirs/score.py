import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, "scripts")
from rehearse_lr import oof_predictions
from src.blend_eval import fast_auc, fixed_k_threshold, key_score, logit_mean, patient_halves, ranking_key, test_draws
from src.data import read_training_data
from src.tuning import BEST_PARAMS_PATH
S = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison")
f, t, s = read_training_data("data/final_treino_val.csv"); y = t.to_numpy()
b = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")); a = SimpleNamespace(seed=7, repeats=10)
o = lambda m: oof_predictions(m, m, b[m]["params"], f, t, s, a)
lg, tp, x = o("lightgbm"), o("tabpfn_finetuned"), o("xgboost")
ours = logit_mean(lg, tp, x); cpu = logit_mean(lg, x); th = np.load(S / "theirs" / "oof_theirs.npy")
ens = json.load(open("artifacts/ensemble.json", encoding="utf-8"))
thr_cpu = float(np.median([fixed_k_threshold(cpu[r], 10) for r in range(10)]))
C = {"deles 0,168": (th, 0.168), "nosso 0,1530": (ours, ens["threshold"]), f"nosso sem TabPFN {thr_cpu:.4f}": (cpu, thr_cpu)}
full = np.arange(len(y)); A, B = patient_halves(y)
D = {"todos": [test_draws(y, full, r, 200) for r in range(10)], "B": [test_draws(y, B, r, 200) for r in range(10)]}
def keys(p, thr, ds):
    return [[ranking_key(y[te], p[r][te], thr) for te in d] for r, d in enumerate(ds)]
K = {h: {n: keys(p, thr, D[h]) for n, (p, thr) in C.items()} for h in D}
rows = []
for n, (p, thr) in C.items():
    z = inf = c = m = 0
    for r, d in enumerate(D["todos"]):
        for te in d:
            cu = p[r][te] < thr; c += cu.sum(); m += 1
            z += int((cu & (y[te] == 1)).sum() == 0 and cu.sum() > 0); inf += int((cu & (y[te] == 0)).sum() == 0)
    rows.append(dict(modelo=n, auc=np.mean([fast_auc(y, p[r]) for r in range(10)]), cura=c / m, lr0=100 * z / m, inf=100 * inf / m,
                     mortes_39=np.mean([y[np.argsort(p[r])[:39]].sum() for r in range(10)])))
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}" if v < 1 else f"{v:.2f}"))
names = list(C)
print("\nconfronto (vitória do primeiro, regra corrigida):")
for i, j in ((1, 0), (2, 0), (1, 2)):
    for h in D:
        v = np.array([100 * np.mean([key_score(ka, kb) for ka, kb in zip(K[h][names[i]][r], K[h][names[j]][r])]) for r in range(10)])
        print(f"  {names[i]} x {names[j]} [{h}]: {v.mean():.1f}%  {(v > 50).sum()}/{(v < 50).sum()}")
# Estados retidos com limiares absolutos
sh = S / "shift"; out = []
for g in ["controle", "SP", "PR", "MG", "GO", "SC", "RS"]:
    z = np.load(sh / f"{'controle aleatório' if g == 'controle' else g}.npz")
    te = {k: z["te_" + k] for k in ("lgb", "tp", "x3657")}
    pt = np.load(S / "theirs" / f"state_{g}.npy"); n = len(pt)
    yy = None
    for nm, p, thr in (("deles 0,168", pt, 0.168), ("nosso 0,1530", logit_mean(te["lgb"], te["tp"], te["x3657"]), ens["threshold"]),
                       ("nosso sem TabPFN", logit_mean(te["lgb"], te["x3657"]), thr_cpu)):
        cu = p < thr
        out.append(dict(estado=g, n=n, modelo=nm, cura_reais=int(cu.sum()), obitos_entre_cura=None, por_1605=1605 * cu.sum() / n))
st = pd.DataFrame(out)
print("\n'cura' por 1.605 em estados retidos (limiar fixo como entregue):")
print(st.pivot(index="estado", columns="modelo", values="por_1605").round(1).to_string())
w = st[st.estado != "controle"]
print("agregado 6 estados:", (w.groupby("modelo").cura_reais.sum() * 1605 / w.drop_duplicates("estado").n.sum()).round(2).to_dict())
print("cura reais:", w.groupby("modelo").cura_reais.sum().to_dict())
