"""Match the challenge's anonymized columns to SIVEP-Gripe fields by their statistical signatures.

Usage: python -I eda/sivep/sivep_match.py <INFLUD csv> data/final_treino_val.csv

INFLUD21: https://d26692udehoye.cloudfront.net/SRAG/2021/INFLUD21-01-05-2023.csv (~1 GB, fora do git).
Reads only the needed columns of the SIVEP file (untrusted data; nothing in it is executed).
"""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

sivep_path, ours_path = sys.argv[1:3]

COMORB = ["PUERPERA", "CARDIOPATI", "HEMATOLOGI", "SIND_DOWN", "HEPATICA", "ASMA", "DIABETES",
          "NEUROLOGIC", "PNEUMOPATI", "IMUNODEPRE", "RENAL", "OBESIDADE"]
SYMPT = ["FEBRE", "TOSSE", "GARGANTA", "DISPNEIA", "DESC_RESP", "SATURACAO", "DIARREIA", "VOMITO",
         "DOR_ABD", "FADIGA", "PERD_OLFT", "PERD_PALA", "OUTRO_SIN"]
OTHER = ["VACINA", "ANTIVIRAL", "UTI", "SUPORT_VEN", "RAIOX_RES", "HOSPITAL", "VACINA_COV"]
BASE = ["CS_SEXO", "CS_GESTANT", "NU_IDADE_N", "TP_IDADE", "SG_UF", "SG_UF_NOT", "CS_RACA", "EVOLUCAO", "CLASSI_FIN"]

import os
cache = sivep_path + ".parsed.pkl"
header = pd.read_csv(sivep_path, sep=";", nrows=0, encoding="latin-1").columns
use = [c for c in BASE + COMORB + SYMPT + OTHER if c in header]
print("missing SIVEP columns:", sorted(set(BASE + COMORB + SYMPT + OTHER) - set(use)))
if os.path.exists(cache):
    s = pd.read_pickle(cache)
else:
    s = pd.concat(pd.read_csv(sivep_path, sep=";", usecols=use, encoding="latin-1", dtype=str, chunksize=500_000), ignore_index=True)
    s.to_pickle(cache)
print("SIVEP rows:", len(s))

num = lambda c: pd.to_numeric(s[c], errors="coerce")
age = num("NU_IDADE_N").where(num("TP_IDADE") == 3, 0)  # TP_IDADE 1=days, 2=months -> age 0
ev = num("EVOLUCAO")
S = pd.DataFrame({
    "age": age, "male": (s["CS_SEXO"] == "M").astype(int), "uf": s["SG_UF_NOT"],
    "race": num("CS_RACA"), "death": (ev == 2).astype(int), "ev": ev, "classi": num("CLASSI_FIN"),
    "gest": num("CS_GESTANT").isin([1, 2, 3, 4]).astype(int),
})
for c in COMORB + SYMPT + [c for c in OTHER if c in s]:
    S[c] = (num(c) == 1).astype(int)
if "SUPORT_VEN" in s:
    S["VENT_INVASIVA"] = (num("SUPORT_VEN") == 1).astype(int)
    S["VENT_NAO_INV"] = (num("SUPORT_VEN") == 2).astype(int)

ours = pd.read_csv(ours_path)
O = pd.DataFrame({"age": ours.sociodemografico3, "male": ours.sociodemografico1, "death": ours.DESFECHO,
                  "gest": ours.sociodemografico2, "race": ours.sociodemografico5, "uf": ours.sociodemografico4})
cm = [f"comorbidade{i}" for i in range(1, 8)]
dc = [f"dadoclin{i}" for i in range(1, 15)]
for c in cm + dc:
    O[c] = ours[c]

# --- which subset reproduces the challenge's composition? ---
print("\nchallenge: death %.3f | median age %.0f | male %.3f | n %d" % (O.death.mean(), O.age.median(), O.male.mean(), len(O)))
known = S[S.ev.isin([1, 2, 3])]
cands = {
    "all with outcome": known,
    "outcome 1/2 only": S[S.ev.isin([1, 2])],
    "COVID (classi 5), outcome 1/2": S[S.ev.isin([1, 2]) & (S.classi == 5)],
    "ICU, outcome 1/2": S[S.ev.isin([1, 2]) & (S.UTI == 1)],
    "COVID + ICU, outcome 1/2": S[S.ev.isin([1, 2]) & (S.UTI == 1) & (S.classi == 5)],
}
for k, df in cands.items():
    print(f"  {k:32} n={len(df):8d} death={df.death.mean():.3f} age_med={df.age.median():.0f} male={df.male.mean():.3f}")

BANDS = [-1, 4, 17, 39, 59, 79, 200]


def signature(df, col):
    band = pd.cut(df.age, BANDS)
    prof = df.groupby([band, df.male, df.death], observed=False)[col].mean().to_numpy()
    m = df[col] == 1
    bands = pd.get_dummies(pd.cut(df.age, [-1, 17, 39, 59, 69, 79, 200]), drop_first=True).astype(float)
    Xm = np.column_stack([df[col].to_numpy(float), df.male.to_numpy(float), bands.to_numpy()])
    or_adj = np.exp(LogisticRegression(C=1e4, max_iter=5000).fit(Xm, df.death).coef_[0][0]) if df[col].nunique() > 1 else np.nan
    return {"prev": df[col].mean(), "age_med": df.age[m].median(), "male": df.male[m].mean(),
            "death": df.death[m].mean(), "or_adj": or_adj, "profile": np.nan_to_num(prof)}


def match(our_cols, sivep_cols, ref, title):
    ours_sig = {c: signature(O, c) for c in our_cols}
    siv_sig = {c: signature(ref, c) for c in sivep_cols}
    rows = []
    cost = np.zeros((len(our_cols), len(sivep_cols)))
    for i, a in enumerate(our_cols):
        for j, b in enumerate(sivep_cols):
            A, B = ours_sig[a], siv_sig[b]
            pa = A["profile"] / max(A["profile"].mean(), 1e-9); pb = B["profile"] / max(B["profile"].mean(), 1e-9)
            shape = np.corrcoef(pa, pb)[0, 1] if pa.std() > 0 and pb.std() > 0 else 0.0
            shape = 0.0 if np.isnan(shape) else shape
            or_gap = abs(np.log(A["or_adj"] / B["or_adj"])) if A["or_adj"] > 0 and B["or_adj"] > 0 else 2.0
            cost[i, j] = (1 - shape) + abs(np.log((A["prev"] + 1e-4) / (B["prev"] + 1e-4))) * 0.5 + abs(A["male"] - B["male"]) * 2 + or_gap
    r, c = linear_sum_assignment(cost)
    print(f"\n=== {title} (reference: {len(ref)} SIVEP rows) ===")
    print(f"{'ours':14} {'prev':>6} {'age':>4} {'male':>5} {'OR':>5} | {'best SIVEP':12} {'prev':>6} {'age':>4} {'male':>5} {'OR':>5} | cost  2nd best (cost)")
    for i, j in zip(r, c):
        a, b = our_cols[i], sivep_cols[j]
        A, B = ours_sig[a], siv_sig[b]
        order = np.argsort(cost[i])
        second = [k for k in order if k != j][0]
        print(f"{a:14} {A['prev']:6.3f} {A['age_med']:4.0f} {A['male']:5.2f} {A['or_adj']:5.2f} | {b:12} {B['prev']:6.3f} {B['age_med']:4.0f} {B['male']:5.2f} {B['or_adj']:5.2f} | "
              f"{cost[i, j]:.2f}  {sivep_cols[second]} ({cost[i, second]:.2f})")


for name in ["COVID + ICU, outcome 1/2", "outcome 1/2 only"]:
    ref = cands[name]
    match(cm, COMORB, ref, f"comorbidities vs SIVEP risk factors - {name}")
    sym_pool = SYMPT + [c for c in ["VACINA", "ANTIVIRAL", "UTI", "RAIOX_RES", "VACINA_COV", "VENT_INVASIVA", "VENT_NAO_INV"] if c in S]
    match(dc, sym_pool, ref, f"clinical flags vs SIVEP symptoms/clinical - {name}")

# --- state codes: race mix per code (ours) vs race mix per UF (SIVEP) ---
ref = cands["outcome 1/2 only"]
siv_mix = pd.crosstab(ref.uf, ref.race.where(ref.race.isin([1, 2, 3, 4, 5])), normalize="index")
our_mix = pd.crosstab(O.uf, O.race, normalize="index").reindex(columns=siv_mix.columns, fill_value=0)
ALPHA = ["AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA", "PB", "PE", "PI", "PR",
         "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO"]
siv_mix = siv_mix.reindex(ALPHA)
D = np.array([[np.abs(our_mix.loc[code].to_numpy() - siv_mix.loc[uf].to_numpy()).sum() for uf in ALPHA] for code in our_mix.index])
r, c = linear_sum_assignment(D)
agree = sum(ALPHA[j] == ALPHA[code - 1] for code, j in zip(our_mix.index[r], c))
nearest = [ALPHA[int(np.argmin(D[i]))] for i in range(len(our_mix))]
print("\n=== state codes: race-mix matching ===")
print("hypothesis (alphabetical) agrees with best one-to-one assignment for", agree, "of", len(our_mix), "codes")
print("code -> hypothesis / assignment / nearest  (n ours)")
for i, code in enumerate(our_mix.index):
    j = c[list(r).index(i)]
    print(f"  {code:2d} -> {ALPHA[code-1]} / {ALPHA[j]} / {nearest[i]}   (n={int((O.uf == code).sum())})")

# --- symptom co-occurrence (pairs that appear together far more often than chance) ---
def top_pairs(M, names, k=8):
    p = M.mean(0)
    lift = (M.T @ M / len(M)) / np.outer(p, p)
    pairs = [(lift[i, j], names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    return sorted(pairs, reverse=True)[:k]


ref = cands["COVID + ICU, outcome 1/2"]
print("\nSIVEP (COVID + ICU) symptom pairs with highest lift:")
for lift, a, b in top_pairs(ref[SYMPT].to_numpy(float), SYMPT):
    print(f"  {lift:5.2f}  {a} + {b}")
print("\nchallenge clinical-flag pairs with highest lift:")
for lift, a, b in top_pairs(O[dc].to_numpy(float), dc):
    print(f"  {lift:5.2f}  {a} + {b}")
