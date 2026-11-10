"""Bruno's 72-opponent field (17_exact_k) on real year splits."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/eramia-II")
D = Path(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/years")
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(D)); sys.argv = ["x", "1"]
spec = importlib.util.spec_from_file_location("e17", REPO / "experiments" / "17_exact_k.py"); e17 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e17)
from eramia import cv
from splits import splits
y = e17.y; S = splits()
O, H = np.load(D / "ours.npz"), np.load(D / "theirs.npz")
OPP = ["lgbm_slow", "cat_tuned", "xgb_d3", "lr_C0.03", "ebm_default", "rf_raw"]
BY = {m: np.load(REPO / "results" / "by_year" / f"{m}.npz") for m in OPP}
OOF = {m: cv.load_oof(m) for m in OPP}
def opp_rules(regime):
    """(kind, rule, model) as 17_exact_k; regime 'fixo' turns rank rules into fixed thresholds from all-years OOF."""
    out = []
    for m in OPP:
        q = lambda f: float(np.median([np.quantile(OOF[m][r], f) for r in range(OOF[m].shape[0])]))
        for k in [1, 2, 3, 5, 8, 12, 20, 40]:
            out.append(("aggressive", ("k", k) if regime == "teste" else ("t", q(k / 1605)), m))
        for f in [0.05, 0.1]:
            out.append(("moderate", ("q", f) if regime == "teste" else ("t", q(f)), m))
        out.append(("conventional", ("t", 0.5), m))
        out.append(("conventional", ("q", 0.2) if regime == "teste" else ("t", q(0.2)), m))
    return out
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sig = lambda z: 1 / (1 + np.exp(-z))
CANDS = {"mine ~10": ("A", ("t", 0.1491)), "mine ~12": ("A", ("t", 0.1528)), "mine ~14": ("A", ("t", 0.1563)),
         "Bruno 0.168": ("B", ("t", 0.168)), "Bruno ~10": ("B", ("t", 0.1716)), "Bruno ~12": ("B", ("t", 0.1762)), "Bruno ~14": ("B", ("t", 0.18)),
         "blend ~12": ("E", ("t", 0.1651)), "blend ~14": ("E", ("t", 0.1692)),
         "mine exactly 4": ("A", ("k", 4)), "mine exactly 6": ("A", ("k", 6)), "mine exactly 8": ("A", ("k", 8)), "mine exactly 10": ("A", ("k", 10)),
         "Bruno exactly 4": ("B", ("k", 4)), "Bruno exactly 6": ("B", ("k", 6)), "Bruno exactly 8": ("B", ("k", 8)), "Bruno exactly 10": ("B", ("k", 10)),
         "blend exactly 6": ("E", ("k", 6)), "blend exactly 8": ("E", ("k", 8))}
kinds = ["aggressive", "moderate", "conventional"]
rows = []
for regime in ("teste", "fixo"):
    rules = opp_rules(regime)
    for name, (tr, te) in S.items():
        pos = {i: j for j, i in enumerate(te)}
        P = {"A": O[name], "B": H[name], "E": sig((logit(O[name]) + logit(H[name])) / 2)}
        OP = {}
        for m in OPP:
            idx, p = BY[m][f"{name}_idx"], BY[m][f"{name}_p"]
            v = np.empty(len(te)); v[[pos[i] for i in idx]] = p; OP[m] = v
        yt = y[te]; n = len(te); rng = np.random.default_rng(3); Bn = 1000
        res = {(c, k): [] for c in CANDS for k in kinds}
        for _ in range(Bn):
            i = rng.choice(n, 1605, replace=n < 3210); yy = yt[i]
            theirs = [(kd, e17.outcome(yy, OP[m][i], rule)) for kd, rule, m in rules]
            for c, (src, rule) in CANDS.items():
                mo = e17.outcome(yy, P[src][i], rule)
                for kd, th in theirs: res[(c, kd)].append(e17.beats(mo, th) == 1)
        for c in CANDS:
            r = dict(regime=regime, split=name, entry=c)
            for kd in kinds: r[kd] = 100 * np.mean(res[(c, kd)])
            r["overall"] = np.mean([r[k] for k in kinds]); rows.append(r)
    print("done", regime, flush=True)
df = pd.DataFrame(rows); df.to_csv(D / "field_years_grid.csv", index=False)
pd.set_option("display.width", 220)
for regime, label in (("teste", "OPPONENTS CUT EXACT COUNTS ON THE TEST (Bruno's field, drift-free)"), ("fixo", "OPPONENTS USE FIXED THRESHOLDS FROM TRAINING (they drift too)")):
    d = df[df.regime == regime]
    print(f"\n{label}\nwin vs aggressive opponents, per split:")
    print(d.pivot(index="entry", columns="split", values="aggressive").round(0).to_string())
    fwd = d[d.split.str.startswith("fwd")].groupby("entry")[kinds + ["overall"]].mean().round(1)
    alls = d.groupby("entry")[kinds + ["overall"]].mean().round(1)
    print("\nmean over 3 forward splits:"); print(fwd.sort_values("overall", ascending=False).to_string())
    print("\nmean over all 7 splits:"); print(alls.sort_values("overall", ascending=False).to_string())
