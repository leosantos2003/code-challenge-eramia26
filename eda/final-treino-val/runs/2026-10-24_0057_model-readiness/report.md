# Age dominates death risk; comorbidities add to it, clinical flags point the other way, and region adds little once age is known

<!-- script:about -->
> **Confidential** · About this data: 6,332 rows · 28 columns · final_treino_val.csv · exact (no sampling) · 6 assumptions · personal data masked
<!-- /script:about -->

## Summary

The data is ready for modeling as delivered: 6,332 patients, one row each, no missing cells, no duplicate rows, no leaking column, and only 22 predictor profiles that occur with both outcomes. Death (`DESFECHO = 1`) is the **majority** class at 57.2% (3,624 deaths vs. 2,708 recoveries), which matters for threshold choice under LR−. `sociodemografico3` (read as age) is by far the strongest single signal (η = 0.37): the death rate rises from 28.2% at 10–19 to 88.7% at 90+, and the median age is 67.5 among deaths vs. 41 among recoveries. Comorbidities raise risk, but much of their crude effect is age: `comorbidade5` goes from +25.4 to +7.9 percentage points after age adjustment, while `comorbidade1` *grows* to +18.7. The 14 clinical flags behave the opposite way — patients with more flags set die *less* often, in every age group — and `sociodemografico4` / `sociodemografico5` differences almost vanish once age is accounted for.

<!-- script:changes -->

<!-- /script:changes -->

## Key findings

### Age is the dominant predictor, and its effect is flat in the young and steep after ~30

Death rate by 10-year band of `sociodemografico3`: 30.25% at 0–9, 28.2% at 10–19 [24.3–32.4], 33.2% at 20–29, then a steady climb — 46.6% at 30–39, 56.2% at 50–59, 73.3% at 70–79 and 88.7% at 90+ [84.2–92.1]. Age is the top-ranked column against the outcome (η = 0.37, q < 0.05) and is also tied to most other predictors (η = 0.53 with `comorbidade5`, 0.33 with `sociodemografico4`). Patients span 0 to 102; 58 recovered and 39 died at age 0, and 3 patients are over 100 — plausible values, not errors.

![Death rate rises steadily with age. Death rate (%) per 10-year band of sociodemografico3 with 95% Wilson intervals, all 6,332 patients. Data in tables/q01.csv.](charts\c01.png)

![Patients span every age from 0 to 102, skewed toward older adults. Distribution of sociodemografico3 (read as age in years), all 6,332 patients. Data in tables/c05.csv.](charts\c05.png)

*Evidence:* all 6,332 patients · clearly · Wilson intervals of the youngest and oldest bands are far apart; monotone from 20–29 upward

**What it means:** keep age as a continuous feature. Tree/boosting models will capture the shape; for logistic regression, LDA, SVM and MLP add a non-linear term (spline or a hinge near 30) — a single linear coefficient will under-fit the flat young segment.

### Comorbidities raise risk, but most of their crude effect is age

Crude, `comorbidade5` (39.4% prevalence) goes with +25.4 points of death rate [23.0, 27.7], `comorbidade7` +22.2 and `comorbidade6` +18.5. Adjusted for age (Mantel–Haenszel over 10-year bands) these shrink to +7.9, +10.9 and +5.7 points. `comorbidade1` moves the other way — +10.8 crude, +18.7 adjusted — because it is common among younger patients, where the baseline risk is low. By count: 43.8% of patients with no comorbidity died (median age 37) vs. 68.3% with one (median age 68), 73.6% with two and 75.3% with three or more.

![Age-adjusted: comorbidities up, clinical flags down. Age-adjusted (Mantel-Haenszel over 10-year bands) difference in death rate, flag = 1 minus flag = 0, in percentage points, for all 23 binary predictors. Data in tables/q02.csv.](charts\c02.png)

*Evidence:* all 6,332 patients · clearly for `comorbidade5`, `comorbidade7`, `comorbidade6`; likely for `comorbidade1` (207 patients) · age adjustment changes the size, not the direction; residual confounding within 10-year bands is possible

**What it means:** comorbidity × age interactions carry signal (`comorbidade1` matters most in the young). Boosting captures this; for linear models try `age × comorbidade1` / `age × comorbidity_count` terms. Feature importance or SHAP on age-correlated comorbidities will look inflated unless read jointly with age.

### More clinical flags go with fewer deaths — in every age group

All 14 `dadoclin` flags have a negative crude difference (flag = 1 dies less often). By number of flags set: 71.8% of the 149 patients with none died vs. 43.8% of the 304 with nine or more. Within age groups the gradient holds: under 40, 40.4% (0–2 flags) vs. 31.0% (6+); 40–64, 63.3% vs. 47.0%; 65+, 77.8% vs. 72.4%. After age adjustment the strongest are `dadoclin5` (−17.1 points, 172 patients), `dadoclin4` (−8.0), `dadoclin7` (−7.9) and `dadoclin3` (−7.2); `dadoclin11` and `dadoclin12` drop to about zero.

![Fewer clinical flags, more deaths, at every age. Death rate (%) by number of dadoclin flags set (0-2, 3-5, 6+) within three age groups of sociodemografico3, all 6,332 patients. Data in tables/q11.csv.](charts\c03.png)

*Evidence:* all 6,332 patients · clearly · holds within each of three age groups (smallest gap in 65+); not a few-row effect

**What it means:** this is a strong, counter-intuitive signal — two plausible readings. (a) The flags are presenting symptoms of a milder, more "typical" illness; (b) 0 also means "not recorded", and sicker patients (fast deterioration, ICU, death) had less complete symptom records. Either way, a **count of flags set** is a cheap, useful engineered feature. Under reading (b), the test set should behave the same only if it comes from the same recording process — worth asking the organizers what 0 means.

### Region and `sociodemografico5` differences are mostly age mix

Crude death rates by `sociodemografico4` code range from 18.75% (code 16) to 70% (code 27), but median ages range from 13 (code 20) to 70 (code 23). Age-standardised, almost every code sits at its expected rate: of the 27 codes only code 13 has an interval entirely below 1 (observed/expected 0.64 [0.47, 0.87], 134 patients), and none is entirely above. `sociodemografico5` likewise: code 1 at 61.6% and code 4 at 49.9% crude, but median ages 65 vs. 44, and observed/expected 1.01 and 0.98 with intervals spanning 1.

![Region codes add little once age is known. Age-standardised mortality ratio (observed / expected deaths) with 95% interval for the 22 sociodemografico4 codes with at least 20 patients; 1.0 means the code's deaths match its age mix. Data in tables/q14.csv.](charts\c04.png)

*Evidence:* all 6,332 patients · clearly for the age-mix explanation · 13 of the 27 codes have under 50 patients (331 patients in all), so per-code estimates are noisy

**What it means:** the 27-level one-hot of `sociodemografico4` mostly re-encodes age and adds 26 sparse columns (5 codes under 20 patients, the smallest with 4). Test dropping it, collapsing rare codes into "other", or fold-internal target encoding — expect a small or zero AUC change. `sociodemografico5` is cheap (5 levels) but similarly weak.

### `sociodemografico2` marks a small, young, female-only subgroup — likely pregnancy

All 80 patients with `sociodemografico2 = 1` have `sociodemografico1 = 0` (the rule holds on 100% of rows), aged 15 to 80 with median 27. Their crude death rate is 33.75% (−23.8 points), but only −5.9 points after age adjustment.

*Evidence:* 80 patients · likely (age-adjusted effect, wide interval) · structural rule checked on every row

**What it means:** treat `sociodemografico1 = 0` as the female code and `sociodemografico2` as a pregnancy-like flag nested within it; most of its protective look is youth. Too rare (1.3%) to matter much for AUC.

### The data is clean and nearly free of irreducible label noise

No missing cells, no duplicate rows, `ID` unique on every row. Across all 26 predictors there are 6,272 distinct profiles; 57 profiles are shared by 117 patients, and only 22 profiles (45 patients) occur with both outcomes — at least 22 errors no model can avoid. No column was flagged as possible leakage, and no pair is redundant (strongest predictor pairs: age–`comorbidade5` η 0.53, `dadoclin8`–`dadoclin11` V 0.47, `comorbidade5`–`comorbidade6` V 0.41).

*Evidence:* all 6,332 patients · clearly · exact counts on all rows

**What it means:** imputation in the current pipelines is a no-op on this file (keep it only as a guard for the test set). The label-noise floor is negligible, so AUC differences between models reflect real modeling choices, not noise in duplicate rows.

## Readiness for modeling

| Check | Status | Detail |
|---|---|---|
| Outcome balance | ✅ fine | 57.2% deaths — the positive class is the majority; no resampling needed. For LR−, a low threshold (high sensitivity) is favoured. |
| Leakage | ✅ none found | No column near-determines the outcome; no missingness pattern (no missing cells). |
| Redundant features | ✅ none | No twins or clusters; strongest pair η 0.53 (age–`comorbidade5`). |
| Missingness | ✅ none in train | 0% missing; possible hidden "not recorded" coded as 0 in `dadoclin` (see finding 3). |
| Time split | — not applicable | No date column; drift cannot be checked. Stratified K-fold is appropriate. |
| Entity split | ✅ fine | One row per `ID`; no repeated patients, so no grouping needed. |
| Label delay | — not applicable | Outcome is final (cure/death); no time dimension. |
| High-cardinality category | ⚠️ watch | `sociodemografico4`: 27 codes, 13 under 50 patients; mostly an age proxy. |
| Non-linearity | ⚠️ watch | Age effect is flat to ~30 then steep; linear models need a spline/hinge. |

## Data quality

<!-- script:quality -->
| Dimension | Status | Issues | Top issue |
|---|---|---|---|
| Completeness | ✅ No problems found | 0 | — |
| Validity | ✅ No problems found | 0 | — |
| Consistency | ✅ No problems found | 0 | — |
| Uniqueness | ✅ No problems found | 0 | — |
| Integrity | — Not checked (one source) | 0 | — |
| Freshness | — Not checked (no date column) | 0 | — |

All 1 issues: [issues.csv](issues.csv).
<!-- /script:quality -->

## The data at a glance

<!-- script:glance -->
6,332 rows × 28 columns · 0% of cells empty · one row per `ID`

Column types: 24 yes/no, 2 coded category, 1 identifier, 1 measurement.

| Column | Type | Missing | Distinct | Range or top values |
|---|---|---|---|---|
| `ID` | identifier, personal | 0% | 6,332 | masked (other personal) |
| `dadoclin1` | yes/no | 0% | 2 | 0 to 1 (median 1) |
| `dadoclin2` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin3` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin4` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin5` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin6` | yes/no | 0% | 2 | 0 to 1 (median 1) |
| `dadoclin7` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin8` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin9` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin10` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin11` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin12` | yes/no | 0% | 2 | 0 to 1 (median 0) |
| `dadoclin13` | yes/no | 0% | 2 | 0 to 1 (median 1) |
| `dadoclin14` | yes/no | 0% | 2 | 0 to 1 (median 0) |

13 more columns in [data-dictionary.csv](data-dictionary.csv).
<!-- /script:glance -->

## Worth checking

- **`sociodemografico4` code 13** dies less than its age mix predicts (observed/expected 0.64 [0.47, 0.87], 134 patients). One code out of 27 tested, not FDR-corrected — could be chance or a real site/region effect.
- **Codes 27 and 25** sit highest (observed/expected 1.41 and 1.35) but on 20 and 34 patients with intervals spanning 1 — too few to tell.
- **`dadoclin5`** has the largest age-adjusted protective difference (−17.1 points) on only 172 patients; worth checking whether it marks a distinct (milder) clinical presentation.
- **`sociodemografico1`** shows +2.5 points crude [0.07, 4.9] but +1.2 after age adjustment — likely negligible.

## Next steps

Feature engineering to test in the existing CV (`scripts/run_all.py`), one change at a time:

- **Age shape for linear models:** add a spline or hinge term on `sociodemografico3` to logistic, LDA, SVM and MLP pipelines.
- **Counts:** add `n_clinical_flags` (sum of `dadoclin1`–`dadoclin14`) and `n_comorbidities` (sum of `comorbidade1`–`comorbidade7`).
- **Interactions:** `age × comorbidade1` and `age × n_comorbidities` for linear models.
- **`sociodemografico4`:** compare one-hot (current) vs. dropped vs. rare codes collapsed vs. fold-internal target encoding.
- **Threshold:** with deaths as the majority and LR− as the tie-breaker, check how stable the OOF-chosen threshold is across folds/seeds before trusting it on the test set.
- **Model comparison:** AUC differences inside the challenge's tie band are noise at this size; use repeated stratified CV (several seeds) before picking a model.

Leads not pursued:

- Ask the organizers whether `dadoclin = 0` means "absent" or "absent or not recorded".
- When `teste.csv` arrives, compare its predictor distributions (age, `sociodemografico4` codes, flag counts) against this file before predicting.
- Pairwise interactions among clinical flags (e.g. `dadoclin8`–`dadoclin11`, V 0.47) were screened but not modelled.

## Follow-up questions

### Do all clinical signs and comorbidities occur for both sexes and in every region?

**By `sociodemografico1` (read as sex):** yes — all 21 flags occur in both groups; the rarest, `comorbidade3`, still has 26 cases where `sociodemografico1 = 0` and 38 where it is 1. Differences in prevalence are small: the largest is `dadoclin8` (51.3% vs. 43.8%, −7.5 points [−10.0, −5.1]), then `dadoclin1` (−6.0) and `dadoclin11` (−4.6). Among comorbidities, `comorbidade7` (4.6% vs. 8.0%) and `comorbidade4` (1.6% vs. 3.4%) are more common where `sociodemografico1 = 1`.

**By `sociodemografico4` (read as region):** 9 of the 21 flags occur in every code. The other 12 are missing from at least one code, but almost always in codes too small to expect a case — e.g. `comorbidade3` (1.0% overall) has no case in 12 codes covering 483 patients. Only one gap is unlikely by chance (probability of zero cases under 1% given the overall rate): `dadoclin4` (4.6% overall) never occurs among the 126 patients of code 8.

*Evidence:* all 6,332 patients · clearly for the sex comparison · possibly for the `dadoclin4` / code 8 gap — 21 flags × 27 codes were screened, so one sub-1% gap can be chance

**What it means:** no flag looks structurally unrecorded for a sex or region, so the features mean the same thing across groups. The code 8 gap is the one place where a region may not record `dadoclin4`; a tree model could learn "code 8 ⇒ no `dadoclin4`", which only matters if the test set shows the same gap.

### Can the `sociodemografico4` codes be matched to Brazilian states (UFs)?

Partly. Read against general knowledge of Brazil's demography (no external data was loaded), the race mix per code fits one hypothesis well: **the 27 codes are the UF abbreviations in alphabetical order** (1 = AC, 2 = AL, … 18 = PR, 19 = RJ, … 23 = RS, 24 = SC, 25 = SE, 26 = SP, 27 = TO).

- **Strong anchors (large and distinctive):** the four codes with the highest share of `sociodemografico5 = 1` (read as *branca*) are 23 (92%, 306 patients), 24 (90%, 456), 18 (77%, 764) and 26 (74%, 2,122) — RS, SC, PR and SP under the hypothesis, Brazil's four whitest states, with SP the largest group. Code 11 (MG) is evenly split, 49% *branca* and 43% *parda*; code 19 (RJ) has the highest *preta* share among the larger codes, 11.6%.
- **Supporting signals:** the *indígena* code is most frequent in code 3 (6 of 43 patients; AM) and code 12 (6 of 100; MS), the two states known for large indigenous populations. Code 5 (BA) has 8.6% *preta*.
- **Not identifiable on their own:** most other codes are predominantly *parda*, a profile shared by most North and Northeast states, and several are tiny (code 22 has 4 patients, code 4 has 6, code 15 has 8). The data only shows they are *consistent* with the hypothesis; their names come from the ordering, not from evidence of their own.
- **Alternative ruled out:** ordering by full state name would put SP at 25 and RS at 21; codes 25 and 21 have only 15% and 40% *branca*.

The age profile also differs sharply by region: median age is 62 to 70 in codes 18, 23, 24 and 26 but 13 to 15 in codes 20, 25 and 16 — the sample is not population-proportional across states.

*Evidence:* all 6,332 patients · likely for the ordering hypothesis (several independent anchors agree) · possibly for any single small code

**What it means:** knowing the names does not change the models — the codes already work as categories. It would only matter for joining external state-level data, which works against the challenge's deliberate anonymization.

## Appendix

### How the data was read

<!-- script:read -->
- Source: C:\\Users\\augus\\OneDrive\\Desktop\\code-challenge-eramia26\\data\\final_treino_val.csv
- Format: text, encoding utf-8
- Separator: comma; first row is the header.
<!-- /script:read -->

### Data scope

<!-- script:scope -->
- Every number comes from all rows (no sampling).
<!-- /script:scope -->

### Assumptions

- `sociodemografico3` is age in years (quantitative, 0–102) — affects the wording of every age finding, not the numbers.
- `sociodemografico1 = 0` is female and `sociodemografico2` a pregnancy-like flag, inferred from the nesting rule and age range — affects wording only.
- `sociodemografico4` is a region/state-like code and `sociodemografico5` a coded demographic group — affects interpretation only.
- `dadoclin` = 1 means the clinical sign was recorded present; 0 may mean absent **or** not recorded — affects how the inverse flag finding should be read.
- Age adjustment uses 10-year bands (90+ pooled); some confounding within bands can remain — affects the size of age-adjusted differences.
- `DESFECHO`: 1 = death, 0 = cure, as defined in the challenge rules.

### Masked fields

<!-- script:masked -->
- Values in these columns are hidden; only formats and counts are shown.
- `ID`: other personal
- What Claude saw: sample rows, with high-risk IDs masked.
<!-- /script:masked -->

### Methods and robustness checks

<!-- script:methods -->
- Counts, percentages and statistics computed exactly with DuckDB on the full data.
- Outliers: values beyond 3× the interquartile range from the quartiles.
- Spelling variants: values equal after ignoring case, spaces and accents.
- Placeholders: known sentinel values (-1, 999, …) flagged only when unusually frequent.
- Personal data: found by value patterns (with checksums for card numbers) and by a review of the column names.
- Relationships: Spearman for number pairs, bias-corrected Cramér's V for categories, η for number–category; p-values adjusted for many tests (Benjamini–Hochberg).
- Rules: patterns that hold in at least 98% of rows, checked on every row.
<!-- /script:methods -->

### Column details

<!-- script:columns -->
| Column | Type | Storage | Missing | Distinct | Unique | Range or top values |
|---|---|---|---|---|---|---|
| `ID` | identifier (confirmed) | VARCHAR | 0% | 6,332 | 100.0% | masked (other personal) |
| `dadoclin1` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 1) |
| `dadoclin2` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin3` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin4` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin5` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin6` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 1) |
| `dadoclin7` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin8` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin9` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin10` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin11` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin12` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `dadoclin13` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 1) |
| `dadoclin14` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `sociodemografico1` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `sociodemografico2` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `sociodemografico3` | measurement (confirmed) | BIGINT | 0% | 103 | 1.6% | 0 to 102 (median 58) |
| `sociodemografico4` | coded category (confirmed) | BIGINT | 0% | 27 | 0.4% | 1 to 27 (median 19) |
| `sociodemografico5` | coded category (confirmed) | BIGINT | 0% | 5 | <0.1% | 1 to 5 (median 1) |
| `comorbidade1` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `comorbidade2` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `comorbidade3` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `comorbidade4` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `comorbidade5` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `comorbidade6` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `comorbidade7` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 0) |
| `DESFECHO` | yes/no (confirmed) | BIGINT | 0% | 2 | <0.1% | 0 to 1 (median 1) |
<!-- /script:columns -->
