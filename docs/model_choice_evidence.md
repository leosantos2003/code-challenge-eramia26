# ERAMIA-RS 2026: model choice and evidence

Nov 9, 2026 · Augusto. Written for Bruno. Scripts and raw results: [`analysis/comparison/`](../analysis/comparison/README.md).

## Summary

I now suggest we submit your model with the threshold raised from 0.168 to about 0.177 (~12 cura on training-like rows). On real later years it was the best entry I tested, and in your repo it is a one-number change to `THRESHOLD` in `src/eramia/final.py`.

This reverses my earlier pick. On random folds my LightGBM + XGBoost 3657 beat your model, but trained on earlier years and scored on later ones, your model kept its lowest-risk patients clean: 15 cura and 0 deaths across the 3 forward splits, against 19 cura and 3 deaths for mine. The test is most likely 2025, so I weight the later-year evidence more.

The two kinds of evidence disagree, and the later-year result rests on 3 splits and a few patients, so this is a lean, not a certainty. Your 0.168 itself ranked last on later years because it often leaves no cura at all.

| If the test looks like | Best pick | Evidence |
| --- | --- | --- |
| **A later year (most likely)** | **Your model, fixed ≈ 0.177** | About 91% in your field on forward splits, clean cura in every forward year |
| The training rows | My LightGBM + XGBoost at ~10, or your LightGBM + my XGBoost at ~10 | Win on fresh folds and in your random-row field; your model at 0.177 drops to 71.5% there |
| Exact counts allowed | Your model, `--cura 6` | 81–83% on forward splits, 80.7% on random rows |
| Avoid | Your model at 0.168; any fixed ~8 | Last on later years; runs out of cura |

No ensemble of our models beat both your model at ~12 and mine at ~10 across all tests (see "Models alone and ensembles on later years" below). The fine-tuned TabPFN adds nothing and is not needed.

## The ranking rule and a bug it exposed

AUC bands are relative to the top team, so among close teams LR− usually decides. Section 8 of the rulebook puts the top team and everyone within 0.010 of it in the first band, using AUC rounded to 3 decimals. The next band starts from the best remaining team.

Within a band, lower LR− wins, then higher F1. Specificity of zero makes LR− infinite.

My head-to-head code wrongly used fixed bands such as 0.740–0.749. Blends differing by 0.001 could therefore get decided by AUC. This changed the band outcome in about 9% of draws and moved most win rates by 1–4 points.

The code is fixed (`src/blend_eval.py`), and every win rate below uses the correct rule. In a two-team comparison, AUC now decides only when the gap exceeds 0.010. A multi-team field can still push you down if another team scores far higher.

## Against your actual model

I ran your `final.fit_predict` in your pinned environment (XGBoost 3.4.1, 5 seeds, 0.168) on my folds: 10 repeats of 5-fold CV, then 200 simulated test sets of 1,605 rows per repeat. Each entry keeps its real fixed threshold.

| Entry | AUC | Average cura | LR− = 0 | Deaths in lowest 39 | Beats yours |
| --- | --- | --- | --- | --- | --- |
| Yours, 0.168 | 0.7399 | 8.3 | 61% | 2.7 | — |
| Mine with TabPFN, 0.1530 | 0.7399 | 10.4 | 58% | 1.8 | 67% (9/1 repeats) |
| **Mine without TabPFN, 0.1489** | 0.7398 | 10.3 | 60% | 1.8 | **69% (7/3)** |

Those folds flatter mine, because I picked XGBoost trial 3657 on them. On 3 fresh sets of folds (18 repeats), with thresholds fixed beforehand, mine still beats yours 64.5% ± 5.4 (12/6). It has 2.4 deaths among its 39 lowest-risk patients, against 3.4 for yours.

The gap is mostly the model, not the cura count. With both at ~8 cura mine wins 60% (10/8), and with both at ~10 it wins 63% (12/6). At ~8 cura, mine reaches LR− = 0 in 72% of draws and yours in 58%.

The fine-tuned TabPFN adds nothing measurable: my blend with and without it tie at 50% (7/3). Averaging 5 seeds did not help my blend either.

## Why mine wins on random folds: the shallow XGBoost

My XGBoost explains most of the gap. I scored each member alone and swapped members between our blends, on fresh folds, with everything at ~10 cura and compared with your blend also at ~10.

| Combination | AUC | Deaths in lowest 39 | LR− = 0 | Beats your blend |
| --- | --- | --- | --- | --- |
| My XGBoost alone | 0.7381 | 1.83 | 61% | 65% (10/2) |
| Your LightGBM + my XGBoost | 0.7394 | 2.00 | 62% | 64% (9/3) |
| My LightGBM + my XGBoost | 0.7394 | 2.42 | 56% | 61% (9/3) |
| My LightGBM alone | 0.7384 | 2.67 | 49% | 57% (7/5) |
| My LightGBM + your XGBoost | 0.7393 | 3.33 | 41% | 52% (7/5) |
| Your XGBoost alone | 0.7381 | 3.67 | 35% | 45% (6/6) |
| Your LightGBM alone | 0.7389 | 4.33 | 34% | 39% (3/9) |

Swapping my XGBoost into your blend makes it as good as mine, and swapping yours into mine brings it down to a tie. Your LightGBM has the highest AUC alone but the most deaths at the bottom, so AUC says little about the low-risk end.

| Setting | My LightGBM | Your LightGBM | My XGBoost | Your XGBoost |
| --- | --- | --- | --- | --- |
| Tree size | 23 leaves | 9 leaves | depth 2 | depth 6 |
| Trees × learning rate | 603 × 0.017 | 1,167 × 0.006 | 505 × 0.064 | 366 × 0.013 |
| Boosting | dart | standard | standard | standard |
| Class weighting | balanced | none | 0.80 on deaths | none |
| Other | 5 rows per leaf, 42% of features per split, region | L2 penalty 13.5 | 52% of features per split, life expectancy | 36% of features per tree, gamma 1.2 |

My guess at the mechanism: at depth 2 each tree uses at most two variables, so the model is close to a sum of simple effects. The lowest-risk patients are exactly that kind of sum (young, no comorbidities, many symptoms recorded). Deeper trees carve small pockets, and some pockets that look very safe contain deaths. I have not proven this.

Class weighting is a small part of it. Removing it from my LightGBM costs some (3.17 deaths, 49% win), but adding it to yours changes nothing (4.42), and unweighting my XGBoost barely moves it (2.08). Averaging logits or probabilities makes no difference.

**Correction from the later-year test:** this advantage does not survive a year shift. Trained on earlier years, my XGBoost alone put 5 deaths among its 28 cura in the 3 forward splits, the worst of the four members. Trial 3657 was picked on these same patients, and fresh folds only remove luck in how they were split, not which patients there are. The year splits are the first check on genuinely different patients, so I no longer trust this section for the real test.

## How robust it is

The advantage does not depend on how I picked trial 3657. I reran the XGBoost choice using only half of the patients and scored it on the other half. Paired with my LightGBM at ~10 cura, all 60 XGBoost candidates beat your 0.168 entry on half B (median 65%), and 48 of 60 did on half A (median 56%). That comparison also includes the gap between ~10 and ~8 cura.

Picking one XGBoost over another is mostly noise: a candidate's win rate on one half barely predicts the other (rank correlation 0.27). Trial 3657 is good on both halves (62% and 67%), but not provably the best.

On real later years the result is mixed. I rebuilt each row's year from your `results/by_year/final.npz`, then trained both entries on earlier years and scored a later one. Both use fixed thresholds chosen on all years, and each year has only a handful of cura, so each split is close to a coin flip.

| Train → score | Yours: cura / deaths | Mine: cura / deaths | Mine beats yours |
| --- | --- | --- | --- |
| 2020–23 → 2024 | 3 / 0 | 12 / 2 | 46% |
| 2020–22 → 2023 | 2 / 0 | 4 / 0 | 99% |
| 2020–21 → 2022 | 0 (LR− = ∞) | 3 / 1 | 95% |
| Without 2020 | 6 / 0 | 5 / 0 | 1.5% |
| Without 2021 | 7 / 1 | 7 / 1 | 55% |
| Without 2022 | 8 / 1 | 6 / 0 | 88% |
| Without 2023 | 4 / 0 | 7 / 0 | 99.8% |

Across the splits, both entries include a death among their cura about equally often (yours 2 in 30, mine 4 in 62). The real difference is risk type. Yours can run out of cura entirely, which happened on 2022 and in 20% of the 2024 draws. Mine never did, but it is likelier to include a death.

The other two checks point the same way:

- **Held-out states:** trained without each of 6 states, your 0.168 gives 3.3 cura per 1,605 in those states and mine 3.9.
- **Uniform risk shift:** raising every logit by 0.12 leaves you 3.4 cura with 2.8% infinite LR−, and mine 4.8 cura with 0.5%. At +0.24 it is 1.4 cura and 22.8% for you, against 2.2 and 9.4% for mine.

## What I tried and rejected

None of these beat my LightGBM + XGBoost 3657. The rule for my own searches was to pick on one half of the patients and require wins in at least 7 of 10 repeats on the other half.

| Attempt | Size | AUC | Result |
| --- | --- | --- | --- |
| Our two entries blended (logit mean) | — | 0.7400 | Ties mine (49.9%, 8/10); beats yours 75%; on years never loses to yours but trails mine in 3 of 7 splits |
| Adding the fine-tuned TabPFN to mine | — | 0.7399 | Ties (50%, 7/3), and needs a GPU on the day |
| Joint tune of my 3 members, on blend AUC | 509 trials | 0.7401–0.7406 | Trios win 23–44%, with about 4 deaths in the 39 lowest-risk patients vs 1.8* |
| Wide search of existing trials | 46,199 blends | 0.7397–0.7400 among the leaders | Half-A leaders fell from 56–59% to 37–47% on half B; none passed* |
| CatBoost as a 4th member | 10 candidates | 0.7399–0.7401 | 44–51% on half A, 36–40% on half B; none passed* |
| Only cura when all members agree | 6 rules | 0.7377–0.7398 | Fewer LR− = 0 and more low-risk deaths in every rule* |
| Averaging 5 seeds | 4 extra seeds | 0.7398 | 54% LR− = 0, the same as a typical single seed |

\*Run with my old scoring code, which used fixed AUC bands (see the ranking rule above). It favoured higher AUC, so the joint tune's loss should stand. I did not rerun the wide search or the CatBoost check.

Higher AUC did not help. The joint trios gained about 0.0007 AUC across roughly 9.8 million death–survivor pairs, while LR− depends on about 10 patients.

Tuning directly for LR− also failed, because the tuner memorised the few low-risk patients. In held-out rows, its top quarter of trials reached LR− = 0 at 36%, against 75% for the reference.

## Threshold: ~10 cura

I would keep about 10 cura for my model. Your 72-opponent field slightly prefers 8, while my tests and the year shift prefer 10–12, and 10 gives up little on either side.

I added my entries to your field from `experiments/17_exact_k.py`: the same 72 opponents and the same scoring, over 3,000 draws.

| Entry | Cura | LR− = 0 | Beats aggressive | Beats moderate | Beats conventional | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| Mine at ~8 (0.1448) | 8.6 | 70% | 79% | 96% | 99% | 91.2% |
| **Mine at ~10 (0.1495)** | 10.5 | 58% | 76% | 97% | 99% | 90.5% |
| Yours, 0.168 | 8.0–8.2 | 62–64% | 74% | 94–96% | 98–99% | 89.0–89.7% |
| Yours, exactly 6 | 6.0 | 70% | 75% | 93% | 96% | 88.1% |
| Mine at ~12 | 12.0 | 44% | 69% | 96% | 99% | 87.9% |

Against your aggressive opponents, fewer cura is better, because you also need LR− = 0 and every extra cura lowers that chance. My narrower field (only our two models) and the year splits favoured ~12 instead, because more cura win on F1 when both sides are clean.

Your field assumes the test looks like the training rows. On a later year every count drops, as your 0.168 did to 1.7–4.6 cura, and the bigger danger becomes having none at all, where ~8 is most exposed. So ~10 costs about 0.7 points in your field and keeps a margin against the shift.

In your field my model also wins at the same count: at ~8 it scores 91.2% overall against 89–90% for yours at 0.168. The right count still depends on what the other teams do, which we cannot know.

## Opponents we can see, and 8 vs 10

I lean towards 10 cura over 8. The two public competitor repos I found sit on either side of us, and both point the same way. I only read their code and committed results; nothing was run except scoring the predictions one of them committed, and nothing from either went into our work.

| Repo | Model | Threshold | What it means for us |
| --- | --- | --- | --- |
| `pedroohaubert/hospital-mortality-prediction` | Logistic regression with an age spline + default CatBoost, mean of probabilities, AUC 0.737 | 0.276, about 128 cura per 1,605; LR− ≈ 0.21, never 0 | Conventional. Both our entries beat it about 96–98% of the time, scored on its committed out-of-fold predictions |
| `Zetsu1227/hospital-mortality-prediction` | Six scikit-learn models (submission unclear), nested CV AUC 0.737–0.744, 0.706–0.714 on its own hold-out | Minimise LR− then maximise F1, so about 1–3 cura | Aggressive. On its own hold-out, 2 of its 6 models already had zero cura (LR− = ∞) |

So both styles exist in the real field. Against conventional teams, any small clean set of cura wins. Against aggressive teams, we lose when our cura include a death and theirs don't. We win when both are clean (F1) or when theirs run out.

|  | ~8 | ~10 |
| --- | --- | --- |
| Your 72-opponent field | 91.2% | 90.5% |
| Clean cura (LR− = 0), training-like data | 70% | 58% |
| Against Pedro's entry | 95.7% | 97.8% |
| Likely real cura on a later year | ~3 | ~4–5 |
| Risk of zero cura (last in the band) | higher | lower |

On training-like data, 8 has a small edge. But the test is probably a later year, and every fixed threshold then gives fewer cura: your 0.168 fell from ~8 to 1.7–4.6, and Zetsu's hold-out shows how a tiny count becomes zero. A target of 10 should land near 4–5, close to the exactly-5–6 range that did best in your simulations.

The risks are lopsided. If 10 is the wrong call we lose a fraction of a point; if 8 is wrong we can lose the whole band. If the organisers allow a threshold set as an exact count on the test, I would switch to exactly 6, which removes the drift.

Search only covered public GitHub repository names, descriptions and topics, so many teams are invisible. Two visible competitors are a small sample.

## Your field on real later years

On real year splits, a fixed 0.168 ranks last, and 8 cura is the weakest of my counts. If a threshold set as an exact count is allowed, your model at exactly 6 is the strongest entry; if not, mine at 10–12.

I ran your 72-opponent field from `17_exact_k.py` on the year splits, using your opponents' saved predictions in `results/by_year/` and our entries' predictions for the same splits. I scored two versions of the opponents: cutting an exact count on the test (as in your simulation, immune to drift) and using fixed thresholds from training (they drift too, like Zetsu's). Scoring is yours: LR−, then F1, without AUC bands.

| Entry | Forward splits, exact-count opponents | Forward splits, fixed-threshold opponents | All 7 splits, exact-count | All 7 splits, fixed-threshold |
| --- | --- | --- | --- | --- |
| Your model, exactly 6 | **84.5%** | **85.6%** | **87.8%** | **87.9%** |
| Mine, ~12 | 78.2% | 81.5% | 83.6% | 87.6% |
| Blend of both, ~12 | 77.3% | 80.3% | 83.4% | 87.1% |
| Mine, exactly 6 | 74.9% | 77.3% | 84.8% | 85.4% |
| Blend of both, ~10 | 74.0% | 76.9% | 81.6% | 85.2% |
| **Mine, ~10** | 72.0% | 75.3% | 83.4% | 86.5% |
| Mine, ~8 | 68.5% | 71.6% | 80.8% | 84.0% |
| Your model, 0.168 | 55.6% | 55.4% | 72.9% | 75.0% |

Your 0.168 loses mainly because it runs out of cura: it had none on 2022 and in many 2024 draws, which ranks last in the band. Exactly 6 avoids that by construction.

Among fixed thresholds, more cura did better on later years: 12 ≥ 10 > 8. On training-like rows your field preferred 8 > 10 > 12, so the order flips once the year shifts. On 2024, the split with the most training data, 10 and 12 tie (42% vs 42% and 55% vs 55% against aggressive opponents). Most of 12's lead comes from 2022 and 2023, which trained on only 690 and 1,538 rows.

So 8 is ruled out for any fixed threshold. Between 10 and 12, the year splits tie on 2024 and lean to 12 elsewhere, while training-like rows lean to 10; either is defensible. Each split rests on a handful of cura, and fwd2022 trained on few rows, so these numbers are noisy.

Your model at a higher fixed threshold beat all of these on later years; see the next section. With a yes from the organisers, `predict.py --cura 6` is the fallback; without it, avoid 0.168.

## Models alone and ensembles on later years

Your model alone at ~12 (0.177) was the best entry on later years, and no ensemble or single member came close. I fixed the candidate set and the adoption rule before scoring: a candidate had to beat both your model at ~12 and mine at ~10 on fresh folds, in your random-row field and in your field on later years. Nothing passed.

| Entry | Later years, forward | 2024 | Random-row field | Fresh folds vs mine ~10 | Fresh folds vs yours ~12 |
| --- | --- | --- | --- | --- | --- |
| **Your model, ~12 (0.177)** | **91%** | **89–91%** | 71.5% | 41.5% | — |
| Your model, exactly 6 | 81–83% | 89–90% | 80.7% | 33.0% | 47.3% |
| Your LightGBM alone, ~12 | 77–82% | 86–88% | 64.9% | 30.1% | 38.0% |
| Your LightGBM + my XGBoost, ~10 | 75–82% | 71–76% | 81.3% | 54.9% | 59.0% |
| Both blends together, ~12 | 77–80% | 85–87% | — | — | — |
| Rank average of both blends, exactly 6 | 74–79% | 76–79% | 86.7% | 36.7% | 58.0% |
| Four members, ~10 | 68–75% | 67–73% | 81.0% | 45.9% | 53.3% |
| My blend, ~10 | 66–74% | 56–64% | 80.7% | — | 58.5% |
| My XGBoost alone, ~10 | 60–69% | 63–69% | 84.0% | 56.0% | 63.5% |
| Your XGBoost alone, ~10 | 52–53% | 54–61% | 69.0% | 32.5% | 38.7% |
| My LightGBM alone, ~10 | 40–41% | 49–55% | 79.2% | 44.1% | 52.6% |

Ranges cover both versions of your opponents (exact counts on the test, or fixed thresholds that drift). "Both blends together" was scored only on later years.

The cause is a handful of patients. Cura and deaths among them, summed over the 3 forward splits:

| Entry | Cura / deaths |
| --- | --- |
| Your model, ~12 | 15 / 0 |
| Your LightGBM alone, ~12 | 18 / 2 |
| Your XGBoost alone, ~12 | 13 / 2 |
| Both blends together, ~10 | 15 / 2 |
| My blend, ~10 | 19 / 3 |
| My XGBoost alone, ~10 | 28 / 5 |
| My LightGBM alone, ~10 | 6 / 1, and none at all in 2022 |

- **Averaging fixes nothing at the bottom.** Our models make nearly the same mistakes, so every ensemble lands between the two references.
- **Adding my models to yours hurts on later years** (91% down to 68–83%). Your blend is also much better than either of its members alone.
- **What wins on training-like rows loses on later years, and the reverse.** Your model at ~12 is weakest in the random-row field (71.5%); mine is weakest on later years.

All of this rests on 3 forward splits and roughly 15 clean patients, so it is the stronger evidence for a 2025 test but still a small sample.

## Limits and open items

Everything reuses the same 6,332 patients. Fresh folds remove luck in how they were split, not luck in which patients there are, and every result depends on about 5–10 patients at the bottom. The fields are built from our own models, and the real teams are unknown.

The year splits use labels rebuilt from your `results/by_year/final.npz`, which come from your SINAN linkage. They were used only to compare the two entries, and nothing went into either model, the same way your repo uses them. My documentation promises nothing from SINAN in the threshold, so we should describe this the same way in the write-up.

- [ ] Agree which entry the team submits: your model at ≈ 0.177 is my lean, with mine at ~10 as the alternative if we think the test looks like the training rows
- [ ] If yours: set `THRESHOLD` to about 0.177, check how many 2025 records fall below it with your features-only check, and dry-run `predict.py`
- [ ] Ask the organisers whether a threshold set as an exact cura count is allowed; with a yes, use `--cura 6`
- [ ] Update `docs/solucao.md` with the new threshold and how the year-split check informed it
- [ ] Build the zip with the source code and the description document the rules ask for

Either recommended entry runs on a CPU with no extra files. Neither needs the fine-tuned TabPFN, a GPU or a licence key.
