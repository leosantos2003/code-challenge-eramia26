"""Why do the models miss? Training rows only: link each training patient to its SINAN record and compare
the fields the competition removed across LightGBM OOF error groups. Descriptive; nothing feeds a model.

    python sinan_errors.py <repo root> <sinan_raw dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, RAW = Path(sys.argv[1]), Path(sys.argv[2])
SYMPT = {"dadoclin1": "CEFALEIA", "dadoclin2": "ARTRITE", "dadoclin3": "LEUCOPENIA", "dadoclin4": "LACO",
         "dadoclin5": "CONJUNTVIT", "dadoclin6": "MIALGIA", "dadoclin7": "DOR_RETRO", "dadoclin8": "NAUSEA",
         "dadoclin9": "PETEQUIA_N", "dadoclin10": "ARTRALGIA", "dadoclin11": "VOMITO", "dadoclin12": "DOR_COSTAS",
         "dadoclin13": "FEBRE", "dadoclin14": "EXANTEMA", "comorbidade1": "HEMATOLOG", "comorbidade2": "AUTO_IMUNE",
         "comorbidade3": "ACIDO_PEPT", "comorbidade4": "HEPATOPAT", "comorbidade5": "HIPERTENSA",
         "comorbidade6": "DIABETES", "comorbidade7": "RENAL"}
ALRM = ["ALRM_HIPOT", "ALRM_PLAQ", "ALRM_VOM", "ALRM_SANG", "ALRM_HEMAT", "ALRM_ABDOM", "ALRM_LETAR",
        "ALRM_HEPAT", "ALRM_LIQ"]
GRAV = ["GRAV_PULSO", "GRAV_CONV", "GRAV_ENCH", "GRAV_INSUF", "GRAV_TAQUI", "GRAV_EXTRE", "GRAV_HIPOT",
        "GRAV_HEMAT", "GRAV_MELEN", "GRAV_METRO", "GRAV_SANG", "GRAV_AST", "GRAV_MIOC", "GRAV_CONSC", "GRAV_ORGAO"]
DATES = ["DT_SIN_PRI", "DT_NOTIFIC", "DT_INTERNA", "DT_OBITO"]
OTHER = ["NU_IDADE_N", "CS_SEXO", "CS_GESTANT", "CS_RACA", "SG_UF", "EVOLUCAO", "HOSPITALIZ", "CLASSI_FIN",
         "CRITERIO", "SOROTIPO", "NU_ANO"]
IBGE = {11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO", 21: "MA", 22: "PI", 23: "CE",
        24: "RN", 25: "PB", 26: "PE", 27: "AL", 28: "SE", 29: "BA", 31: "MG", 32: "ES", 33: "RJ", 35: "SP",
        41: "PR", 42: "SC", 43: "RS", 50: "MS", 51: "MT", 52: "GO", 53: "DF"}
ALPHA = sorted(IBGE.values())
cache = RAW / "sinan_extra.pkl"

if cache.exists():
    S = pd.read_pickle(cache)
else:
    parts = []
    for y in (23, 24, 25):
        cols = OTHER + list(SYMPT.values()) + ALRM + GRAV + DATES
        for c in pd.read_csv(RAW / f"DENGBR{y}.csv.zip", usecols=cols, dtype=str, chunksize=1_000_000):
            num = lambda k: pd.to_numeric(c[k], errors="coerce")  # noqa: E731
            keep = num("EVOLUCAO").isin([1, 2])
            c = c[keep]
            num = lambda k: pd.to_numeric(c[k], errors="coerce")  # noqa: E731
            code = num("NU_IDADE_N")
            out = pd.DataFrame({
                "age": np.where(code // 1000 == 4, code % 1000, np.where(code // 1000 < 4, 0, np.nan)),
                "male": (c.CS_SEXO == "M").astype("int8"), "gest": num("CS_GESTANT").isin([1, 2, 3, 4]).astype("int8"),
                "race": num("CS_RACA"), "uf": num("SG_UF").map(IBGE), "death": (num("EVOLUCAO") == 2).astype("int8"),
                "hosp": (num("HOSPITALIZ") == 1).astype("int8"), "classi": num("CLASSI_FIN"),
                "criterio": num("CRITERIO"), "sorotipo": num("SOROTIPO"), "year": num("NU_ANO"),
            })
            for k in list(SYMPT.values()):
                out[k] = (num(k) == 1).astype("int8")
            out["n_alarm"] = sum((num(k) == 1).astype("int8") for k in ALRM)
            out["n_grave"] = sum((num(k) == 1).astype("int8") for k in GRAV)
            for k in ALRM + GRAV:
                out[k] = (num(k) == 1).astype("int8")
            for k in DATES:
                out[k] = pd.to_datetime(c[k], errors="coerce")
            parts.append(out)
        print(f"read 20{y}", flush=True)
    S = pd.concat(parts, ignore_index=True)
    S.to_pickle(cache)

o = pd.read_csv(ROOT / "data/final_treino_val.csv")
oof = pd.read_csv(ROOT / "artifacts/oof_lightgbm.csv").prob_oof.to_numpy()
O = pd.DataFrame({"row": np.arange(len(o)), "age": o.sociodemografico3, "male": o.sociodemografico1,
                  "gest": o.sociodemografico2, "race": o.sociodemografico5,
                  "uf": o.sociodemografico4.map(lambda k: ALPHA[k - 1]), "death": o.DESFECHO, "p": oof})
for ours, theirs in SYMPT.items():
    O[theirs] = o[ours]
K = ["age", "male", "gest", "race", "uf"] + list(SYMPT.values())

# Link: profile + outcome must point to exactly one SINAN record.
S["key_n"] = S.groupby(K + ["death"])["death"].transform("size")
linked = O.merge(S[S.key_n == 1], on=K + ["death"], how="inner")
print(f"training rows linked to a unique SINAN record: {len(linked)} of {len(O)} ({len(linked) / len(O):.0%})")

q = linked.p.rank(pct=True)
groups = {
    "missed deaths (lowest 20% risk)": (linked.death == 1) & (q <= .2),
    "caught deaths (top 50%)": (linked.death == 1) & (q > .5),
    "false alarms (survivors, top 20%)": (linked.death == 0) & (q >= .8),
    "correct survivors (lowest 50%)": (linked.death == 0) & (q < .5),
}
L = linked
L["days_sympt_to_hosp"] = (L.DT_INTERNA - L.DT_SIN_PRI).dt.days.where(lambda d: d.between(0, 60))
L["days_sympt_to_death"] = (L.DT_OBITO - L.DT_SIN_PRI).dt.days.where(lambda d: d.between(0, 90))
L["days_sympt_to_notif"] = (L.DT_NOTIFIC - L.DT_SIN_PRI).dt.days.where(lambda d: d.between(0, 60))
rows = {
    "N": lambda g: len(g),
    "age (mean)": lambda g: g.age.mean(),
    "hospitalised (HOSPITALIZ=1)": lambda g: g.hosp.mean(),
    "final class: dengue": lambda g: (g.classi == 10).mean(),
    "final class: with warning signs": lambda g: (g.classi == 11).mean(),
    "final class: severe dengue": lambda g: (g.classi == 12).mean(),
    "any warning sign recorded": lambda g: (g.n_alarm > 0).mean(),
    "any severity sign recorded": lambda g: (g.n_grave > 0).mean(),
    "lab-confirmed (CRITERIO=1)": lambda g: (g.criterio == 1).mean(),
    "days symptoms -> notification (median)": lambda g: g.days_sympt_to_notif.median(),
    "days symptoms -> hospitalisation (median)": lambda g: g.days_sympt_to_hosp.median(),
    "days symptoms -> death (median)": lambda g: g.days_sympt_to_death.median(),
}
for k in ALRM + GRAV:
    rows[k] = (lambda k: lambda g: g[k].mean())(k)
tab = pd.DataFrame({name: {r: f(L[m]) for r, f in rows.items()} for name, m in groups.items()})
pd.set_option("display.width", 220)
print(tab.round(2).to_string())

low = L.nsmallest(40, "p")
print(f"\nlowest-risk linked patients (~cura zone), deaths: {int(low.death.sum())} of {len(low)}")
print(low[low.death == 1][["age", "male", "p", "classi", "n_alarm", "n_grave", "days_sympt_to_hosp",
                           "days_sympt_to_death"]].round(3).to_string())
