---
notes_version: 1
dataset: "final-treino-val"
locations: ["C:\\Users\\augus\\OneDrive\\Desktop\\code-challenge-eramia26\\data\\final_treino_val.csv"]
schema_fingerprint: "b824c9b4afd94305"
last_run: "2026-10-24"
sensitive_mode: null
hide_personal_values: false
raw_pii_output: false
---

# final-treino-val — dataset notes

## What a row is

**Row** — one hospitalised patient; `ID` is unique per row. [inferred]

## Columns

- `DESFECHO` — outcome: 1 = death (positive class), 0 = cure, per the challenge rules. [inferred]
- `sociodemografico3` — read as age in years; the challenge calls it quantitative discrete. [inferred]
- `sociodemografico1` — binary; 0 read as female, because `sociodemografico2` only occurs when it is 0. [inferred]
- `sociodemografico2` — pregnancy-like flag nested within `sociodemografico1 = 0`, young adults. [inferred]
- `sociodemografico4` — nominal code with 27 levels, region/state-like; many rare levels. [inferred]
- `sociodemografico5` — nominal code with 5 levels, demographic group. [inferred]
- `dadoclin1`–`dadoclin14` — binary clinical signs; 0 may mean absent or not recorded. [inferred]
- `comorbidade1`–`comorbidade7` — binary comorbidities. [inferred]

## How to read the file

Comma-delimited UTF-8 with header; all predictors are integers. [inferred]

## Relationships

- **Nesting rule** — `sociodemografico2 = 1` only when `sociodemografico1 = 0` (stated rule, rechecked each run). [inferred]
- **Age confounding** — `sociodemografico3` is tied to comorbidities and to `sociodemografico4`/`sociodemografico5`; adjust for age before reading their effects. [inferred]

## Quirks and things to ignore

- **Inverse clinical flags** — more `dadoclin` flags set goes with lower death rate, within every age group. [inferred]

## Open questions

- Does `dadoclin = 0` mean "absent" or "absent or not recorded"?
- What do `sociodemografico4` and `sociodemografico5` codes stand for?

## History

- 2026-10-24 — first run; 28 columns, 6,332 rows
