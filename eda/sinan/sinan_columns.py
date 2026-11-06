"""Leave-one-column-out linkage: identify each challenge column's SINAN field from linked patients.

    python sinan_columns.py <repo root> <folder with DENGBR*.csv.zip>   (run sinan_match.py first: it writes the cache)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, RAW = Path(sys.argv[1]), Path(sys.argv[2])
S = pd.read_pickle(RAW / "sinan_outcome.pkl")
S = S[S.ev.isin([1, 2])].assign(death=lambda d: (d.ev == 2).astype(int))
raw = pd.read_csv(RAW / "DENGBR24.csv.zip", usecols=["CS_GESTANT"], nrows=1)  # noqa: F841

SYMPT = ["FEBRE", "MIALGIA", "CEFALEIA", "EXANTEMA", "VOMITO", "NAUSEA", "DOR_COSTAS", "CONJUNTVIT",
         "ARTRITE", "ARTRALGIA", "PETEQUIA_N", "LEUCOPENIA", "LACO", "DOR_RETRO"]
COMORB = ["DIABETES", "HEMATOLOG", "HEPATOPAT", "RENAL", "HIPERTENSA", "ACIDO_PEPT", "AUTO_IMUNE"]
ALPHA = sorted(["RO", "AC", "AM", "RR", "PA", "AP", "TO", "MA", "PI", "CE", "RN", "PB", "PE", "AL", "SE",
                "BA", "MG", "ES", "RJ", "SP", "PR", "SC", "RS", "MS", "MT", "GO", "DF"])
MAP = {"dadoclin1": "CEFALEIA", "dadoclin2": "ARTRITE", "dadoclin3": "LEUCOPENIA", "dadoclin4": "LACO",
       "dadoclin5": "CONJUNTVIT", "dadoclin6": "MIALGIA", "dadoclin7": "DOR_RETRO", "dadoclin8": "NAUSEA",
       "dadoclin9": "PETEQUIA_N", "dadoclin10": "ARTRALGIA", "dadoclin11": "VOMITO", "dadoclin12": "DOR_COSTAS",
       "dadoclin13": "FEBRE", "dadoclin14": "EXANTEMA", "comorbidade1": "HEMATOLOG", "comorbidade2": "AUTO_IMUNE",
       "comorbidade3": "ACIDO_PEPT", "comorbidade4": "HEPATOPAT", "comorbidade5": "HIPERTENSA",
       "comorbidade6": "DIABETES", "comorbidade7": "RENAL"}

o = pd.read_csv(ROOT / "data" / "final_treino_val.csv")
O = pd.DataFrame({"age": o.sociodemografico3, "male": o.sociodemografico1, "gest": o.sociodemografico2,
                  "race": o.sociodemografico5, "uf_res": o.sociodemografico4.map(lambda k: ALPHA[k - 1]),
                  "death": o.DESFECHO, "_row": np.arange(len(o))})
for ours, theirs in MAP.items():
    O[theirs] = o[ours]
S = S.rename(columns={})
KEY_ALL = ["age", "male", "gest", "race", "uf_res", "death"] + SYMPT + COMORB


def linked(drop):
    key = [c for c in KEY_ALL if c not in drop]
    sizes = S.groupby(key).size().rename("n")
    m = O.drop(columns=drop).merge(sizes.reset_index(), on=key)
    m = m[m.n == 1].drop(columns="n")  # our profile matches exactly one SINAN patient
    twins = S.drop_duplicates(key, keep=False)
    twins = twins.assign(**{f"{c}_sinan": twins[c] for c in twins.columns})
    return m.merge(twins[key + [c for c in twins.columns if c.endswith("_sinan")]], on=key)


print("binary columns: agreement of our column with candidate SINAN fields (linked without it)")
for ours, theirs in MAP.items():
    L = linked([theirs])
    pool = SYMPT if theirs in SYMPT else COMORB
    agree = {f: np.mean(o[ours].to_numpy()[L._row] == L[f + "_sinan"].to_numpy()) for f in pool}
    best = sorted(agree, key=agree.get, reverse=True)[:2]
    print(f"  {ours:13s} -> {best[0]:11s} {agree[best[0]]:6.1%}   next {best[1]:11s} {agree[best[1]]:6.1%}   "
          f"(n={len(L)})")

print("\nsociodemografico (linked without the column itself):")
L = linked(["male"])
print("  sociodemografico1 = 1  vs SINAN CS_SEXO=M:", f"{np.mean(o.sociodemografico1.to_numpy()[L._row] == L.male_sinan):.1%}")
L = linked(["age"])
print("  sociodemografico3 vs SINAN age (years): exact in", f"{np.mean(o.sociodemografico3.to_numpy()[L._row] == L.age_sinan):.1%}")
L = linked(["gest"])
print("  sociodemografico2 vs SINAN gest (CS_GESTANT 1-4):", f"{np.mean(o.sociodemografico2.to_numpy()[L._row] == L.gest_sinan):.1%}")
L = linked(["race"])
print("  sociodemografico5 code x SINAN CS_RACA (rows: ours, cols: SINAN):")
print(pd.crosstab(o.sociodemografico5.to_numpy()[L._row], L.race_sinan.fillna(-1).astype(int)).to_string())
L = linked(["uf_res"])
ct = pd.crosstab(o.sociodemografico4.to_numpy()[L._row], L.uf_res_sinan)
print("  sociodemografico4 code -> most common SINAN residence state (share):")
for code in ct.index:
    print(f"    {code:2d} -> {ct.loc[code].idxmax()} ({ct.loc[code].max() / ct.loc[code].sum():.0%}, n={ct.loc[code].sum()})"
          f"   alphabetical hypothesis {ALPHA[code - 1]}")
L = linked([])
print(f"\nfully linked (unique twin on all 26 columns): {len(L)} of {len(o)} rows; year: "
      f"{S.loc[S.index.isin([]), 'year'].size or ''}")
yrs = O.merge(S.drop_duplicates(KEY_ALL, keep=False), on=KEY_ALL)["year"].value_counts().sort_index()
print("  year of linked patients:", yrs.to_dict())
