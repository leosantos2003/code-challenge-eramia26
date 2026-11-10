import numpy as np
YEARS = np.load(r"C:/Users/augus/OneDrive/Desktop/code-challenge-eramia26/analysis/comparison/years/years.npy")
def splits():
    known = YEARS > 0; out = {}
    for Y in (2022, 2023, 2024):
        out[f"fwd{Y}"] = (np.flatnonzero(known & (YEARS < Y)), np.flatnonzero(YEARS == Y))
    for Y in (2020, 2021, 2022, 2023):
        out[f"loyo{Y}"] = (np.flatnonzero(known & (YEARS != Y)), np.flatnonzero(YEARS == Y))
    return out
