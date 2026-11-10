# Winner's presentation script: ERAMIA-RS 2026 Code Challenge

About 7 minutes, two speakers (Augusto and Leonardo; Bruno isn't attending, so he's credited by name). Lines in *italics* are stage notes. Fill the `[brackets]` once the organisers publish the scores.

Before going on stage, check two things:

- **Threshold.** This script assumes the default entry: Bruno's LightGBM + XGBoost blend at a fixed 0.168. If we submitted with `--cura 6`, use the alternative lines marked **[cura 6]**.
- **The reveal.** The organisers announce the data source at the event. If they confirm SINAN dengue, keep section 4 as written. If they don't, cut the "we had inferred it" line and keep only the year-shift point.

---

## 1. Opening (Augusto, ~30 s)

Thank you to the organisers, to SBC and to every team that took part.

We're Augusto, Leonardo and Bruno. Bruno couldn't be here today, and the final model is mostly his work, so this result is very much his too.

We'll take you through three things: how we read the rules, what the model is, and why it ended up so simple.

## 2. The ranking rule shaped the strategy (Augusto, ~1 min)

The first thing we noticed was how the ranking works. AUC comes first, but teams within 0.010 of the leader share a band. With a 1,605-patient test set, the AUC standard error is about 0.012. So among good teams, AUC mostly produces ties.

Inside the band, the first tie-breaker is the negative likelihood ratio, LR−. It equals zero when no patient we call "cura" actually died, and it becomes infinite if we call nobody "cura".

So we treated this as two separate problems. The probabilities had to rank patients as well as possible, which takes care of AUC. The threshold had to protect LR−, so we only call "cura" the few patients we're most confident about.

*Pause.*

In practice, we expected the competition to be decided by about 8 patients out of 1,605.

## 3. Searching for signal (Leonardo, ~1 min 15 s)

The training set has 6,332 hospitalised patients, 26 predictors and 57% deaths.

We started wide. Our shared repository compares 38 models: logistic regression, SVM, KNN, naive Bayes, trees, forests, every major boosting library, MLPs, anomaly detectors, symbolic regression and stacking. Bruno's repository added about 100 more experiments: tabular foundation models such as TabPFN (including a fine-tuned version), TabICL and TabFM, deep tabular models such as TabM and RealMLP, AutoGluon, Bayesian trees, integer clinical scorecards, KANs, Tsetlin machines, and even large language models reading each patient as text.

The result was consistent: **every reasonable model lands between 0.73 and 0.74 AUC.** Age alone already gives 0.718. The features have a ceiling, and every family hits it.

The LLMs are a good example. Zero-shot, the best one reached 0.731, the same as logistic regression, but none of them added anything when blended with the boosters.

The lesson we took from this: past a certain point, model complexity doesn't help. What helps is careful validation and a good threshold.

## 4. The final model (Leonardo, ~1 min 15 s)

The submitted model is deliberately simple. It averages the probabilities of two gradient-boosted tree models:

- a **LightGBM** with small trees (9 leaves), a slow learning rate and strong regularisation, using the state as a categorical feature;
- an **XGBoost** with depth-6 trees, each tree seeing about a third of the columns.

Each model is trained with 5 random seeds on all 6,332 patients. It uses the 26 original columns with no engineered features, because none of the dozens of derived features we tested improved the results.

**Validation.** We used 5-fold stratified cross-validation repeated 5 times, with the same splits for every model, and tuned hyperparameters on separate splits so we wouldn't report the best result of a search. Cross-validated AUC is 0.740 (0.738 with fully nested tuning). We treated any difference below 0.002 as noise.

**Calibration.** The probabilities are well calibrated: slope 1.08 and intercept −0.02, where ideal is 1 and 0.

**Practicality.** It runs on a laptop CPU in about 6 seconds, with no GPU, no licence key and no downloads.

Adding TabPFN, CatBoost, logistic regression or EBM to this blend changed AUC by −0.001 to 0.000. Two models plus five seeds turned out to be the best we could do.

## 5. The threshold, and the evidence behind it (Augusto, ~1 min 30 s)

Our threshold is a fixed probability of 0.168. Only patients below it are classified as "cura", which is about half a percent of the training-like population.

We chose it using only the training data, in three ways:

1. **Simulated competitions.** We built a field of 72 simulated opponents (six models, each with aggressive, moderate or conventional thresholds) and checked which threshold wins most often under the real ranking rule. Keeping about 6 to 8 patients as "cura" won most often.
2. **200 complete refits.** We retrained the entire pipeline on 200 random splits with a 1,605-patient holdout. At 0.168, LR− was exactly zero in 60% of them, at most 0.2 in 93%, and never infinite.
3. **Rejected alternatives.** A slightly lower 0.162 produced infinite LR− in about 1% of refits, and the usual choices (0.5, Youden, the F1 optimum) give LR− between 0.28 and 0.49.

*[cura 6] Replace the paragraph above with:* With the organisers' permission, we classified exactly the 6 lowest-risk patients as "cura". The number 6 was chosen on training data only. In 200 complete refits this gave LR− = 0 in 76% of cases and never infinite, and it can't be affected by a shift in the test population.

Then we had to deal with the test being from a different year. While exploring the columns, we found that the dataset matches public SINAN dengue notifications from 2020 to 2024 *[if confirmed: "which you just confirmed"]*. That suggested the test set was probably a later year. So we validated forward in time: we trained on earlier years and scored the next one. That cost about 0.01 AUC, and it showed that a fixed threshold labels fewer patients as "cura" on a later year. We used the public data only to measure our model, with the organisers' agreement by email. Nothing from it went into the submission, and no test labels were ever seen.

On the test, our model scored **AUC [x.xxx]**, with **[n] patients classified as "cura"** and **LR− = [value]**.

## 6. What the model learned, and what it can't see (Leonardo, ~1 min)

The model's reasoning is easy to interpret. SHAP values and an explainable boosting machine agree on the main drivers:

- **Age** dominates. Risk is lowest from about 5 to 25, slightly higher in infants, and rises steadily after that.
- **Hypertension** (comorbidade5) increases risk: 73% mortality with it, 47% without.
- **State of residence** matters, mostly through its interaction with age.
- Most **clinical signs reduce risk when recorded.** Mortality goes from 72% when no sign is marked to 0 out of 11 when 13 are marked. Our reading is that a "1" often means "documented" more than "symptom present". Patients well enough to describe their symptoms probably had better odds.

The deaths the model misses are mostly young patients without comorbidities. When we looked them up in the public records, they had signs of **shock** far more often: weak pulse in 43% versus 7%, cold extremities in 61% versus 16%. Shock can't be predicted from the 26 columns (AUC 0.57), but knowing it would add about 0.09 AUC. Our remaining errors come from information the dataset doesn't contain, not from the model.

*Pause.*

So if this were built for clinical use, our recommendation would be to collect the warning signs, not to build a bigger model.

## 7. Closing (Augusto, ~30 s)

To sum up:

- In a competition decided by a handful of patients, the threshold mattered as much as the model.
- Simple models, rigorous validation and honest error bars beat complexity.
- We never used test labels or external data in the submission. The threshold was fixed before we saw the test file.

All the code, experiments and the record of everything we tried are in our submission. Thank you.

---

## Likely questions

**Why not use a more complex model, like TabPFN or a large ensemble?**
We tested them. The fine-tuned TabPFN v3.5 scored 0.737 and AutoGluon's strongest preset 0.736. Blending either into our pair changed AUC by 0.0001 or less, so the extra GPU and licence requirements weren't worth it.

**Isn't such a low threshold clinically unrealistic?**
For a real triage tool, yes. We chose it because the ranking rule rewards ruling out death with high confidence. As a clinical tool, the same probabilities could be used with whatever threshold the clinical team prefers, since they're calibrated.

**Did you use the SINAN data to train the model?**
No. We used it only to understand the columns, check the years and explain errors, with the organisers' agreement. The submitted model trains only on `final_treino_val.csv`.

**Why 0.168 and not a threshold set from the test predictions?**
Section 3 of the rules says the threshold is chosen on the training and validation set. A fixed number is the safest reading. *[cura 6: "We asked the organisers first, and they confirmed a count chosen on training data was acceptable."]*

**What would you do with more time?**
Two leads from the year-split tests: grouping the state into regions held up slightly better on later years (+0.005 AUC on 2024), and adding records from earlier years helped when training data was small. Neither was used, because the gain was within noise on random folds, and the second would require external data.

**How did three people split the work?**
We built two independent pipelines and let the evidence choose between them. Leonardo and Augusto built the 38-model comparison, tuning, ensembles and error analysis. Bruno built the repeated-validation framework, the simulated competitions and the year-shift tests. When we compared the two entries head to head, Bruno's held up best on later years, so it became the submission.
