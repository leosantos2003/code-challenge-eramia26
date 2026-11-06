"""Is the challenge data SINAN dengue? Signature matching + row linkage (training rows only).

    python sinan_match.py <repo root> <folder with DENGBR23/24/25.csv.zip>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT, RAW = Path(sys.argv[1]), Path(sys.argv[2])
SYMPT = ["FEBRE", "MIALGIA", "CEFALEIA", "EXANTEMA", "VOMITO", "NAUSEA", "DOR_COSTAS", "CONJUNTVIT",
         "ARTRITE", "ARTRALGIA", "PETEQUIA_N", "LEUCOPENIA", "LACO", "DOR_RETRO"]
COMORB = ["DIABETES", "HEMATOLOG", "HEPATOPAT", "RENAL", "HIPERTENSA", "ACIDO_PEPT", "AUTO_IMUNE"]
BASE = ["NU_ANO", "SG_UF_NOT", "SG_UF", "NU_IDADE_N", "CS_SEXO", "CS_GESTANT", "CS_RACA", "CLASSI_FIN",
        "EVOLUCAO", "HOSPITALIZ"]
IBGE = {11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO", 21: "MA", 22: "PI", 23: "CE",
        24: "RN", 25: "PB", 26: "PE", 27: "AL", 28: "SE", 29: "BA", 31: "MG", 32: "ES", 33: "RJ", 35: "SP",
        41: "PR", 42: "SC", 43: "RS", 50: "MS", 51: "MT", 52: "GO", 53: "DF"}
ALPHA = sorted(IBGE.values())

cache = RAW / "sinan_outcome.pkl"
if cache.exists():
    S = pd.read_pickle(cache)
else:
    parts = []
    for y in (23, 24, 25):
        for chunk in pd.read_csv(RAW / f"DENGBR{y}.csv.zip", usecols=BASE + SYMPT + COMORB, dtype=str,
                                 chunksize=1_000_000):
            ev = pd.to_numeric(chunk.EVOLUCAO, errors="coerce")
            parts.append(chunk[ev.isin([1, 2, 3, 4])])
        print(f"read 20{y}", flush=True)
    s = pd.concat(parts, ignore_index=True)
    num = lambda c: pd.to_numeric(s[c], errors="coerce")  # noqa: E731
    code = num("NU_IDADE_N")
    S = pd.DataFrame({
        "year": num("NU_ANO"),
        "age": np.where(code // 1000 == 4, code % 1000, np.where(code // 1000 < 4, 0, np.nan)),
        "male": (s.CS_SEXO == "M").astype(int),
        "gest": num("CS_GESTANT").isin([1, 2, 3, 4]).astype(int),
        "race": num("CS_RACA"),
        "uf_res": num("SG_UF").map(IBGE), "uf_not": num("SG_UF_NOT").map(IBGE),
        "ev": num("EVOLUCAO"), "classi": num("CLASSI_FIN"), "hosp": (num("HOSPITALIZ") == 1).astype(int),
    })
    for c in SYMPT + COMORB:
        S[c] = (num(c) == 1).astype(int)
    S.to_pickle(cache)
print(f"SINAN 2023-25 with outcome: {len(S):,}")
print(S.ev.value_counts().sort_index().to_string())

o = pd.read_csv(ROOT / "data" / "final_treino_val.csv")
O = pd.DataFrame({"age": o.sociodemografico3, "male": o.sociodemografico1, "gest": o.sociodemografico2,
                  "race": o.sociodemografico5, "uf": o.sociodemografico4.map(lambda k: ALPHA[k - 1]),
                  "death": o.DESFECHO})
dc = [f"dadoclin{i}" for i in range(1, 15)]
cm = [f"comorbidade{i}" for i in range(1, 8)]
for c in dc + cm:
    O[c] = o[c]

for label, death_codes in {"death = EVOLUCAO 2 (dengue)": [2], "death = EVOLUCAO 2/3/4": [2, 3, 4]}.items():
    D = S.assign(death=S.ev.isin(death_codes).astype(int))
    print(f"\n{label}: deaths {D.death.sum():,}; by year {D.groupby('year').death.sum().to_dict()}")
    for name, df in {"challenge": O, "SINAN deaths": D[D.death == 1], "SINAN cures": D[D.death == 0],
                     "SINAN hospitalised cures": D[(D.death == 0) & (D.hosp == 1)]}.items():
        print(f"  {name:25s} n={len(df):9,}  age med {df.age.median():4.0f}  male {df.male.mean():.3f}  "
              f"gest {df.gest.mean():.3f}")

D = S.assign(death=S.ev.isin([2]).astype(int))
D = D[D.ev.isin([1, 2])]
BANDS = [-1, 4, 17, 39, 59, 79, 200]


def profile(df, col):
    return df.groupby([pd.cut(df.age, BANDS), df.male, df.death], observed=False)[col].mean().to_numpy()


def assign(ours, theirs):
    P = {c: np.nan_to_num(profile(O, c)) for c in ours}
    Q = {c: np.nan_to_num(profile(D, c)) for c in theirs}
    cost = np.array([[np.abs(P[a] - Q[b]).mean() for b in theirs] for a in ours])
    r, c = linear_sum_assignment(cost)
    print(f"\n{'ours':13s} {'prev':>6s} -> {'SINAN':11s} {'prev':>6s}  dist   (2nd best)")
    mapping = {}
    for i, j in zip(r, c):
        a, b = ours[i], theirs[j]
        second = [k for k in np.argsort(cost[i]) if k != j][0]
        print(f"{a:13s} {O[a].mean():6.3f} -> {b:11s} {D[b].mean():6.3f}  {cost[i, j]:.3f}  "
              f"({theirs[second]} {cost[i, second]:.3f})")
        mapping[a] = b
    return mapping


# Prevalences compared within deaths and within cures (robust to the case-control sampling).
mapping = {**assign(dc, SYMPT), **assign(cm, COMORB)}

# Row linkage on every column. Exact twins with the same outcome would mean the rows are in SINAN.
K = ["age", "male", "gest", "race", "uf"] + list(mapping.values())
O2 = O.rename(columns=mapping)
rng = np.random.default_rng(0)
null = O2.copy()
for c in K + ["death"]:
    null[c] = rng.permutation(null[c].to_numpy())
for uf_col in ("uf_res", "uf_not"):
    pool = D.rename(columns={uf_col: "uf"})
    counts = pool.groupby(K + ["death"]).size().rename("n").reset_index()
    cell = pool.groupby(K)["death"].agg(["mean", "size"]).reset_index()
    print(f"\nlinkage on {len(K)} columns, state = {uf_col}:")
    for name, frame in {"our rows": O2, "shuffled control": null}.items():
        m = frame.merge(counts, on=K + ["death"], how="left")["n"].fillna(0)
        print(f"  {name:17s} with >=1 twin {np.mean(m > 0):6.1%}   median twins {m.median():.0f}")
    m = O2.merge(cell, on=K, how="left")
    one = m["size"] == 1
    print(f"  our profiles unique in SINAN: {one.mean():.1%}; outcome agrees in "
          f"{np.mean(m.loc[one, 'mean'] == m.loc[one, 'death']):.1%} of them")
