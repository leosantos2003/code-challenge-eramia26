"""Pre-registered ensemble set, three tests, adoption rule fixed in advance."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/eramia-II")
SC = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison")
D, T = SC / "years", SC / "theirs"
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(D)); sys.argv = ["x", "1"]
spec = importlib.util.spec_from_file_location("e17", REPO / "experiments" / "17_exact_k.py"); e17 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e17)
from eramia import cv
from splits import splits
y = e17.y; n = len(y)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sg = lambda z: 1 / (1 + np.exp(-z))
def rk(p):
    r = np.empty(len(p)); r[np.argsort(p, kind="stable")] = np.arange(len(p)); return r / (len(p) - 1)
def build(m):
    return {"A mine": sg((lg(m["myL"]) + lg(m["myX"])) / 2), "B Bruno": m["B"],
            "my LGB alone": m["myL"], "my XGB alone": m["myX"], "his LGB alone": m["hisL"], "his XGB alone": m["hisX"]}
# fresh folds (12 repeats) for thresholds and test 1/2
FR = lambda tag: np.concatenate([np.load(T / f"fresh_{tag}_{c}.npy") for c in (101, 202)])
fm = {"myL": FR("lightgbm"), "myX": FR("xgboost"), "hisL": FR("hislgb"), "hisX": FR("hisxgb"), "B": FR("theirs")}
R = fm["myL"].shape[0]
F = {k: np.array([build({kk: v[r] for kk, v in fm.items()})[k] for r in range(R)]) for k in build({kk: v[0] for kk, v in fm.items()})}
thr = lambda p, k: float(np.median([np.quantile(p[r], k / 1605) for r in range(len(p))]))
CANDS = {}
for name in F:
    if not name.startswith("RK"):
        CANDS[f"{name} ~10"] = (name, ("t", thr(F[name], 10))); CANDS[f"{name} ~12"] = (name, ("t", thr(F[name], 12)))
    CANDS[f"{name} exactly 6"] = (name, ("k", 6))
REF = ["A mine ~10", "B Bruno ~12"]
def auc(yy, p):
    r = np.empty(len(p)); r[np.argsort(p, kind="stable")] = np.arange(1, len(p) + 1); n1 = yy.sum(); n0 = len(yy) - n1
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def key(yy, p, rule):
    lrm, f1, _ = e17.outcome(yy, p, rule); return (round(auc(yy, p), 3), lrm, f1)
def ks(a, b):
    if abs(a[0] - b[0]) > 0.010 + 1e-9: return 1. if a[0] > b[0] else 0.
    if a[1] != b[1]: return 1. if a[1] < b[1] else 0.
    if a[2] != b[2]: return 1. if a[2] > b[2] else 0.
    return .5
rng = np.random.default_rng(5); draws = [[rng.choice(n, 1605, replace=False) for _ in range(120)] for r in range(R)]
K1 = {c: [[key(y[i], F[m][r][i], rule) for i in draws[r]] for r in range(R)] for c, (m, rule) in CANDS.items()}
t1 = {c: {ref: np.mean([np.mean([ks(a, b) for a, b in zip(K1[c][r], K1[ref][r])]) for r in range(R)]) * 100 for ref in REF} for c in CANDS}
print("test 1 done", flush=True)
# test 2: Bruno's field on random rows
kinds = ["aggressive", "moderate", "conventional"]; rng = np.random.default_rng(1); his = e17.ours
res = {c: [] for c in CANDS}
for d in range(1500):
    idx = rng.choice(n, 1605, replace=False); yy = y[idx]
    theirs = [e17.outcome(yy, o[d % his.shape[0], idx], rule) for kd, rule, o in e17.opps]
    for c, (m, rule) in CANDS.items():
        mo = e17.outcome(yy, F[m][d % R][idx], rule); res[c].append(np.mean([e17.beats(mo, th) == 1 for th in theirs]))
t2 = {c: 100 * np.mean(v) for c, v in res.items()}
print("test 2 done", flush=True)
# test 3: Bruno's field on real years, fixed-threshold opponents (drift) and exact-count opponents
O = np.load(D / "my_members.npz"); Hm = np.load(D / "his_members.npz"); Hb = np.load(D / "theirs.npz")
OPP = ["lgbm_slow", "cat_tuned", "xgb_d3", "lr_C0.03", "ebm_default", "rf_raw"]
BY = {m: np.load(REPO / "results" / "by_year" / f"{m}.npz") for m in OPP}; OOFo = {m: cv.load_oof(m) for m in OPP}
def opp_rules(regime):
    out = []
    for m in OPP:
        q = lambda f: float(np.median([np.quantile(OOFo[m][r], f) for r in range(OOFo[m].shape[0])]))
        for k in [1, 2, 3, 5, 8, 12, 20, 40]: out.append((("k", k) if regime == "teste" else ("t", q(k / 1605)), m))
        for f in [0.05, 0.1]: out.append((("q", f) if regime == "teste" else ("t", q(f)), m))
        out.append((("t", 0.5), m)); out.append((("q", 0.2) if regime == "teste" else ("t", q(0.2)), m))
    return out
t3 = {c: {} for c in CANDS}
for regime in ("teste", "fixo"):
    rules = opp_rules(regime); per = {c: {} for c in CANDS}
    for name, (tr, te) in splits().items():
        pos = {i: j for j, i in enumerate(te)}; OP = {}
        for m in OPP:
            v = np.empty(len(te)); v[[pos[i] for i in BY[m][f"{name}_idx"]]] = BY[m][f"{name}_p"]; OP[m] = v
        P = build({"myL": O[f"mylgb_{name}"], "myX": O[f"myxgb_{name}"], "hisL": Hm[f"hislgb_{name}"], "hisX": Hm[f"hisxgb_{name}"], "B": Hb[name]})
        yt = y[te]; nn = len(te); rng = np.random.default_rng(3); acc = {c: [] for c in CANDS}
        for _ in range(700):
            i = rng.choice(nn, 1605, replace=nn < 3210); yy = yt[i]
            theirs = [e17.outcome(yy, OP[m][i], rule) for rule, m in rules]
            for c, (m, rule) in CANDS.items():
                mo = e17.outcome(yy, P[m][i], rule); acc[c].append(np.mean([e17.beats(mo, th) == 1 for th in theirs]))
        for c in CANDS: per[c][name] = 100 * np.mean(acc[c])
    for c in CANDS:
        t3[c][f"{regime}_fwd"] = np.mean([per[c][s] for s in ("fwd2022", "fwd2023", "fwd2024")])
        t3[c][f"{regime}_2024"] = per[c]["fwd2024"]; t3[c][f"{regime}_all"] = np.mean(list(per[c].values()))
    print("test 3 done", regime, flush=True)
rows = []
for c, (m, rule) in CANDS.items():
    rows.append({"candidate": c, "rule": rule[0] + str(round(rule[1], 4)), "vs_A10": t1[c]["A mine ~10"], "vs_B12": t1[c]["B Bruno ~12"], "field_rows": t2[c],
                 **{k: v for k, v in t3[c].items()}})
df = pd.DataFrame(rows)
ref = df.set_index("candidate").loc[REF]
def passes(r):
    if r.candidate in REF: return "ref"
    ok = r.vs_A10 > 50 and r.vs_B12 > 50 and r.field_rows > ref.field_rows.max() and r.fixo_fwd > ref.fixo_fwd.max() and r.teste_fwd > ref.teste_fwd.max()
    return "YES" if ok else ""
df["adopt"] = df.apply(passes, axis=1)
df.to_csv(D / "singles.csv", index=False)
pd.set_option("display.width", 250)
print(df.sort_values("fixo_fwd", ascending=False).to_string(index=False, float_format=lambda v: f"{v:.1f}"))
O2, H2 = np.load(D / "my_members.npz"), np.load(D / "his_members.npz")
rows = []; tot = {}
for name, (tr, te) in splits().items():
    yt = y[te]; P = {"my LGB alone": O2[f"mylgb_{name}"], "my XGB alone": O2[f"myxgb_{name}"], "his LGB alone": H2[f"hislgb_{name}"], "his XGB alone": H2[f"hisxgb_{name}"]}
    r = {"split": name}
    for mname, p in P.items():
        for k in (10, 12):
            th = CANDS[f"{mname} ~{k}"][1][1]; cu = p < th; c, dd = int(cu.sum()), int((cu & (yt == 1)).sum())
            r[f"{mname} ~{k}"] = f"{c}/{dd}"
            if name.startswith("fwd"): t0 = tot.setdefault(f"{mname} ~{k}", [0, 0]); t0[0] += c; t0[1] += dd
    rows.append(r)
print("cura / deaths per year (whole test year)")
print(pd.DataFrame(rows).set_index("split").T.to_string())
print("forward totals:", {k: f"{a}/{b}" for k, (a, b) in tot.items()})
