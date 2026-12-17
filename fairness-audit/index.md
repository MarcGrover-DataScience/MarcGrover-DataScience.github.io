---

layout: default

title: Does the Model Treat Groups Differently? (Fairness Audit)

permalink: /fairness-audit/

---

## Goals and objectives:

The [MLP project](https://marcgrover-datascience.github.io/feedforward-neural-network/) produced a feedforward neural network that predicts whether an individual earns more than $50,000 a year, with a test ROC-AUC of 0.9141. The [LIME project](https://marcgrover-datascience.github.io/lime/) showed what drives its individual predictions, and the [Counterfactual Explanations project](https://marcgrover-datascience.github.io/counterfactual-explanations/) showed how far its reliance on `capital_gain` and `capital_loss` goes. None of the three asked the question a reviewer would raise before such a model informed a decision about real people: **does it treat groups of people differently, and what would it cost to correct that?**

That question sits at the heart of the commitments on fairness and disparate impact made on the [Ethics in Applied Data Science](https://marcgrover-datascience.github.io/data-science-ethics/) page. Until now, no project in the portfolio has measured either. This project supplies the evidence.

**A framing note, stated plainly.** The model predicts *income*, not creditworthiness. As in the Counterfactual Explanations project, a credit or marketing pre-screening decision is used as an illustrative analogy: a reviewer is asked to sign off an income-classification model before it informs an eligibility decision. The UCI Adult Income dataset is widely used in fairness work because its structure — a binary outcome, mixed feature types, and recorded sex and race — resembles such a decision. The audit demonstrates a method; it makes no claim about how any real lender or marketer behaves.

The analytical question is therefore: for the existing MLP at its recommended operating point, how do selection rates and error rates differ by sex and by race, how confident can we be given the size of each group, and what does mitigation do to both the disparities and the model's overall accuracy? A decision-maker would use the answer to decide whether the model can proceed, proceed with conditions, or be withheld; which fairness criterion matters most for the decision in question; and what price in accuracy they would be accepting to correct a disparity.

The objectives were to:

- **Audit the existing MLP as an artefact, rather than training a new model**, first proving that the artefacts loaded are the ones the MLP page describes.
- **Measure disaggregated performance by sex and by all five published race categories**, with uncertainty on every group-level figure, leading with the equalised odds difference and showing demographic parity alongside to illustrate that the two can conflict.
- **Decide in advance how to treat groups too small to measure reliably**, using a pre-specified minimum-support rule, and test — rather than assume — whether collapsing all non-White groups into a single category would mask what the data shows.
- **Apply a post-processing mitigation (Fairlearn's `ThresholdOptimizer`) that needs no retraining**, fitted on validation data and judged on the held-out test set, and quantify the before-and-after change in both fairness and accuracy.
- **Report honestly where results are noisy, unproven or dependent on a design choice**, including where the audit cannot say whether the model is fair to a group at all.

## Application:  

A fairness audit asks whether a model's behaviour differs systematically between groups of people, and by how much. Its foundation is *disaggregated evaluation*: instead of reporting a single accuracy figure for the whole test set, every metric is broken down by group, so that an overall result that looks strong cannot hide a group for whom the model performs very differently. On top of that sit group fairness metrics, each encoding a different idea of what "equal treatment" means. This project uses two.

**Demographic parity** asks whether each group is selected at the same rate. A group's *selection rate* is the share of that group the model predicts as positive (here, predicted to earn more than $50,000), whether or not the prediction is right. Parity is reported as a difference (highest group selection rate minus lowest) and as a ratio (lowest divided by highest). The ratio is the basis of the familiar "four-fifths rule", a US employment-selection benchmark under which a ratio below 0.8 is treated as evidence of adverse impact. Demographic parity is most relevant when equal access to an outcome is a goal in itself, or when the recorded outcome is suspected of reflecting past bias. Its weakness is that it ignores who actually meets the bar: it can be satisfied by selecting more people from one group whether or not they are genuine positives.

**Equalised odds** asks whether the model makes the same kinds of mistakes for each group, comparing only people who share the same true outcome. It rests on two rates:

- the *true positive rate (TPR)*: of the people who genuinely earn more than $50,000, the share the model correctly identifies;
- the *false positive rate (FPR)*: of the people who do not, the share the model wrongly flags as high earners.

Equalised odds holds when both rates are equal across groups. A genuine high earner then has the same chance of being recognised, and someone who is not a high earner the same chance of being wrongly flagged, whichever group they belong to. It is summarised as the *equalised odds difference*: the larger of the TPR gap and the FPR gap. *Equal opportunity* is a less strict version that requires only equal true positive rates. Because equalised odds compares like with like, a difference in how common high earners are in each group is not, by itself, counted as unfair. Its weakness mirrors that of demographic parity: it treats the recorded outcome as the truth, so if that outcome reflects historical bias, equalised odds will preserve it.

**Why both cannot usually be met at once.** Suppose 30% of one group and 12% of another are genuine high earners. A model that is equally good at finding high earners in both groups will select more people from the first group, and so fails demographic parity. Forcing equal selection rates instead means selecting more people from the second group who are not high earners, or fewer from the first who are. That makes the error rates unequal and breaks equalised odds. Only a perfect model, or groups with identical underlying rates, avoids this trade-off, so choosing between the criteria is a judgement about the decision at hand, not a technical default.

**Mitigation** means adjusting a model, or the way its outputs are used, to reduce a measured disparity. It can be applied at three stages:

- before training, by reweighting or resampling the data;
- during training, by building a fairness constraint into how the model learns;
- after training, by changing how its scores are turned into decisions.

This project uses the third approach, *post-processing*, implemented by Fairlearn's `ThresholdOptimizer` and following Hardt, Price and Srebro (2016). The MLP gives each person a score between 0 and 1, and a *threshold* turns that score into a yes or no. `ThresholdOptimizer` leaves the model untouched and instead sets a separate threshold for each group so that the chosen fairness criterion is met. Two settings drive the result:

- the *constraint*: the fairness criterion that must be satisfied;
- the *objective*: the performance measure it maximises while meeting that constraint.

Where no single threshold per group meets the constraint exactly, it chooses at random between two thresholds for some people, so the decision is partly randomised. The approach works with any model and is cheap, because no retraining is needed. The price is that it needs the protected attribute at decision time, a significant legal and ethical consideration discussed in the Conclusions.

This approach is applicable across many sectors and scenarios. Practical examples showing where fairness auditing provides clear business value include:

🏦 **Finance**:

**Credit approval audits**: A lender compares approval rates and false-decline rates across sex and ethnic groups before launching a new scorecard, producing the evidence needed to show that a neutral-looking model is not creating indirect discrimination (a concept covered in the UK by the Equality Act 2010, and by fair-lending rules elsewhere).

**Insurance pricing review**: An insurer checks whether a pricing model's premiums differ systematically by protected characteristic once legitimate risk factors are accounted for, and tests whether apparently neutral inputs are acting as proxies.

**Fraud-flag error rates**: A bank measures whether its transaction-monitoring model wrongly flags legitimate customers from some groups more often than others, since a false positive means a frozen card and a wasted phone call.

🏥 **Healthcare**:

**Risk stratification**: A hospital checks that a model flagging patients for an intensive care-management programme identifies genuinely high-need patients at similar rates across ethnic groups. Obermeyer et al. (2019) found precisely this kind of gap in a deployed US algorithm that used healthcare cost as a stand-in for health need.

**Diagnostic support**: A clinical team compares a diagnostic model's true positive rate between women and men, because a model trained mostly on one group's presentation of a condition may systematically miss it in the other.

**Triage and referral**: Planners audit whether waiting-list prioritisation scores give comparable outcomes for comparable clinical need across age, sex and ethnicity.

👥 **Human Resources**:

**Résumé screening audits**: An HR team applies the four-fifths rule to the shortlisting rates of an automated screening model, and goes further by checking whether qualified candidates (true positives) are advanced at equal rates across groups.

**Promotion and attrition models**: People-analytics teams check that a promotion-readiness or flight-risk model does not systematically over- or under-flag particular groups before the output reaches line managers.

**Pay-band recommendations**: Reward teams test whether a model recommending starting salaries produces systematic gaps between otherwise comparable candidates, supporting equal pay obligations.

🛍️ **Retail & Marketing**:

**Offer and eligibility targeting**: A retailer checks whether a model deciding who receives a premium offer or loyalty-tier invitation selects customer groups at very different rates, and whether that difference is explained by legitimate behaviour or by proxies.

**Dynamic pricing accountability**: Pricing teams test whether individual price recommendations differ systematically across customer groups defined by protected or closely correlated attributes.

**Returns and fraud flagging**: Operations teams measure whether returns-abuse or fraud models wrongly flag some customer groups more often, protecting both customers and the brand.

### Key terms

The terms below are used throughout the page. Demographic parity, equalised odds and mitigation are explained in full above.

| Term | Meaning on this page |
| --- | --- |
| Positive / positive class | A person who genuinely earns more than $50,000: the outcome the model is trying to identify. |
| Threshold and operating point | The MLP outputs a score between 0 and 1; a threshold turns it into a yes or no. The *operating point* is the threshold in use and the balance of correct and incorrect decisions it produces. The audit's primary operating point is 0.626, the threshold the MLP page recommends. |
| Selection rate | The share of a group the model predicts as positive, whether correctly or not. |
| True positive rate (TPR) | Of the genuine positives in a group, the share the model correctly identifies. |
| False positive rate (FPR) | Of the genuine negatives in a group, the share the model wrongly flags as positive. |
| Accuracy | The share of all decisions that are correct. It can look high for a group that is rarely positive even when most of that group's genuine positives are missed. |
| Balanced accuracy | The average of the true positive rate and the true negative rate, so the larger class (76% of people here) cannot dominate it. |
| F1 | A single score balancing *precision* (how many of those selected are genuine positives) against the true positive rate. |
| ROC-AUC and PR-AUC | Summaries, across all possible thresholds, of how well the model's scores separate positives from negatives. Higher is better; a ROC-AUC of 0.5 is no better than chance. |
| ROC curve | A plot of true positive rate against false positive rate for every possible threshold, showing what trade-offs the model can reach (Figure 5). |
| Sensitive (protected) attribute | A characteristic on which unequal treatment is a legal or ethical concern; here, sex and race. |
| Proxy | A feature that is not a sensitive attribute itself but closely tracks one, such as `relationship`, which records "husband" or "wife". |
| Objective and constraint | In mitigation, the constraint is the fairness rule that must be met; the objective is the performance measure maximised while meeting it. |
| 95% Wilson interval | A range that plausibly contains a group's true rate, reliable even for small groups and rates close to 0 or 1. Wider intervals mean less certainty. |
| Paired bootstrap | Resampling the test set 1,000 times and applying every variant to the same resample, so the difference between variants reflects the decision rules rather than which people happened to be drawn. |
| Clear, borderline, unproven | Labels used for changes: *clear* if the change's interval excludes zero, *borderline* if it only just does, *unproven* otherwise. |

## Methodology:  

The methodology builds directly on the artefacts and splits established by the [MLP project](https://marcgrover-datascience.github.io/feedforward-neural-network/), extending them with a disaggregated audit, a pre-specified small-group rule, a post-processing mitigation, and a bootstrap that separates real changes from noise. It is implemented in Python, using Fairlearn (0.15.0) for group metrics and mitigation, scikit-learn (1.8.0) for the model pipeline, statsmodels (0.14.5) for Wilson confidence intervals, and Seaborn and Matplotlib for visualisation. It fits the evaluation and pre-deployment review stages described on the [Data Science Workflow](https://marcgrover-datascience.github.io/data-science-workflow/) page.

**Dataset.** The UCI Adult Income (Census Income) dataset is an extract from the 1994 US Census database, available from the UCI Machine Learning Repository at [https://archive.ics.uci.edu/dataset/2/adult](https://archive.ics.uci.edu/dataset/2/adult). It is the same dataset used throughout the portfolio's UCI Adult Income series — the [EDA](https://marcgrover-datascience.github.io/exploratory-data-analysis/), MLP, LIME and Counterfactual Explanations projects — which is appropriate here because this project explicitly extends that series. The analysis uses the 48,813-record cleaned extract produced by the EDA project. The target is whether annual income exceeds $50,000, which is true for 23.9% of the held-out test set. The sensitive attributes are `sex` (recorded as Female or Male) and `race` (five categories: White, Black, Asian-Pac-Islander, Amer-Indian-Eskimo and Other).

**Known issues with the data, stated up front.** The data is more than thirty years old, and UCI Adult Income is widely criticised as a fairness benchmark: its categories are coarse by modern standards (sex is recorded as binary, and "Other" is a catch-all), and its population and variables are a poor stand-in for any current decision process. The results below therefore illustrate the *method*; they are not findings about the world today.

**The audited model uses the sensitive attributes as inputs.** `sex` and `race` are two of the 14 raw features the MLP was trained on. This matters in two ways. First, "fairness through unawareness" — leaving protected attributes out of the model — is not the situation being audited, so the audit examines outcomes, not inputs. Second, in a UK decision context, a model that used sex or race directly as inputs would itself raise discrimination concerns, independently of anything done to mitigate its behaviour. This is returned to in the Conclusions and Next Steps.

**Auditing an existing artefact, and proving it is the same one.** The trained MLP and fitted preprocessor exported by the MLP project are loaded unchanged and wrapped in a single scikit-learn `Pipeline`, so that one object accepts raw columns — including the sensitive attribute — and returns probabilities, exactly as a scoring service would. No part of the model is retrained. The MLP project exported its test set but not its validation set, and `ThresholdOptimizer` needs data to fit on that it is not evaluated against. The validation set was therefore re-derived by repeating the MLP project's feature engineering and its two seeded, stratified splits (80/20, then 85/15, seed 42), giving 33,192 training, 5,858 validation and 9,763 test rows. Because the splits are seeded, this should reproduce the original sets exactly, and the script verifies that rather than assuming it, stopping if any check fails:

- the re-derived test set must be identical to the exported `X_test_raw.csv` and `y_test.csv`;
- test ROC-AUC and PR-AUC must match the values published on the MLP page;
- the F1-optimal threshold, recomputed from the test-set precision-recall curve exactly as the MLP project did, must be 0.626.

All checks passed. The validation set was used in the MLP project only for early stopping, never for weight updates, so fitting thresholds on it and judging them on the test set is a legitimate out-of-sample comparison.

**Operating points.** The audit's primary operating point is the tuned 0.626 threshold, the model as the MLP page recommends using it. The default 0.5 threshold is shown as a comparison, because the choice of threshold is itself a fairness-relevant decision; accuracy, balanced accuracy and F1 at both thresholds are given in the Results (the MLP page reports F1 but not accuracy at 0.626). One caveat applies throughout: the 0.626 threshold was tuned on the same test set it is evaluated on, which slightly flatters the baseline relative to the mitigated variants, whose thresholds are fitted on validation data. This marginally *overstates* the cost of mitigation.

**Group metrics, with uncertainty on every one.** Fairlearn's `MetricFrame` breaks accuracy, selection rate, true positive rate (TPR) and false positive rate (FPR) down by group. 95% Wilson confidence intervals are added to every group rate, because they behave sensibly for small groups and for rates near 0 or 1, where the simple normal approximation can stray outside the range [0, 1]. Each hand-built rate is cross-checked against `MetricFrame`. The headline metrics are the **equalised odds difference** and the **demographic parity difference and ratio**, shown alongside. Equalised odds is the lead criterion because of the decision being illustrated. In an eligibility pre-screen, the central concern is that people who genuinely meet the bar are recognised equally often, and people who do not are wrongly let through equally often, whichever group they belong to; differences in how many people in each group meet the bar are not, in themselves, an error by the model. Demographic parity is reported alongside it because, if the income label itself reflects historical pay inequality, as a 1994 census label plausibly does, equal selection rates become the more relevant test. The four-fifths rule is reported as a familiar yardstick only; it is a US employment-selection benchmark, not a legal test for a model of this kind.

**A rule for small groups, fixed before looking at any group-level result.** True positive rates depend on how many genuine positives a group contains, so a group's usefulness for fairness measurement depends on those counts, not its total size. A group is treated as reliably measurable only if it has at least 30 true positives *and* 30 true negatives in both the validation set (where mitigation is fitted) and the test set (where it is judged). Thirty is a conventional minimum, not a power calculation: even at 30 a TPR interval is roughly ±16 percentage points. Applying the rule, White, Black and Asian-Pac-Islander qualify, while Amer-Indian-Eskimo (16 test positives, 5 in validation) and Other (9 and 9) do not. Groups below the minimum are still reported, with their wide intervals, but are excluded from the headline gaps, and are left at the original 0.626 decision in the mitigation, flagged as unprotected.

**Why not collapse to "Non-White"?** Pooling all non-White groups into one is a common shortcut because it makes every group large. It was deliberately not used as the analysis frame, because pooling heterogeneous groups can average offsetting effects into a figure that describes none of them, and because it treats very different communities as interchangeable. Instead, the pooled Non-White category appears once, as a labelled diagnostic: each group's gap to White is computed alongside the pooled gap, so any masking is shown rather than asserted.

**Mitigation design.** `ThresholdOptimizer` is fitted on the 5,858-row validation set and evaluated on the test set, using balanced accuracy as its objective. That choice needs explaining: `ThresholdOptimizer` cannot optimise F1, which is the criterion used to tune the 0.626 threshold, and balanced accuracy is the supported objective least dominated by the 76% majority class. It does, however, pull decisions towards selecting more people than the F1-tuned threshold does, which affects how the "cost" of mitigation should be read, and is tested by a sensitivity check. Two fairness constraints are applied through the same method — equalised odds and demographic parity — so that the conflict between them is shown empirically rather than asserted. Sex is the primary mitigation, being two large, well-powered groups. Race is a secondary demonstration, applied to the three supported groups only. Where no single threshold for a group meets the constraint, `ThresholdOptimizer` produces a randomised classifier that mixes two thresholds at random, so two people with identical features can receive different decisions. That is a further fairness-relevant caveat in its own right. The equalised odds variants make use of this randomisation, and the stability of their results across 20 random seeds is reported.

**Separating real changes from noise.** A paired bootstrap of 1,000 resamples of the test set applies every variant to the same resample, so the interval on the change from the baseline reflects the difference between decision rules and not the luck of the draw. A change is reported as *clear* only if its interval excludes zero, as *borderline* if it only just does, and otherwise as *unproven*. Three limits apply. The intervals capture test-set sampling noise only, not the uncertainty in fitting thresholds on the validation set, so they are optimistic for the mitigated variants. Many comparisons are made without correction, so "clear" means indicative rather than conclusive. And max-minus-min statistics are biased upward when groups are small, which is a further reason the five-way race figures are treated with low confidence.

## Results:

**The audit is of the same artefact the MLP page describes.** The re-derived test set matched the exported one exactly (9,763 rows), the re-derived validation set holds 5,858 rows, and the model reproduced the published test ROC-AUC of 0.9141 and PR-AUC of 0.7920, with the recomputed F1-optimal threshold of 0.626. At that threshold the model's accuracy is 0.8490 (balanced accuracy 0.8103, F1 0.7000, selecting 26.4% of the test set); at the default 0.5 it is 0.8221 (0.8232, 0.6895, 33.4%).

**Group sizes decide what can be measured.** Two of the five race groups fall below the minimum-support rule on both the validation and test sets.

| Group | Test rows | Test positives | Validation positives | Test positive rate | Minimum support |
| --- | --- | --- | --- | --- | --- |
| Female | 3,280 | 383 | 203 | 11.7% | Met |
| Male | 6,483 | 1,954 | 1,199 | 30.1% | Met |
| White | 8,369 | 2,118 | 1,273 | 25.3% | Met |
| Black | 907 | 115 | 64 | 12.7% | Met |
| Asian-Pac-Islander | 304 | 79 | 51 | 26.0% | Met |
| Amer-Indian-Eskimo | 102 | 16 | 5 | 15.7% | **Below minimum** |
| Other | 81 | 9 | 9 | 11.1% | **Below minimum** |

The underlying positive rates differ sharply between groups (11.7% for women against 30.1% for men), which is why the two fairness criteria are expected to pull apart later.

### Baseline disparities at the 0.626 threshold

The table gives each group's rates at the tuned threshold; the 95% Wilson intervals for each rate are shown in Figures 1 and 2.

| Group | Test rows | Selection rate | TPR | FPR | Accuracy |
| --- | --- | --- | --- | --- | --- |
| All | 9,763 | 0.264 | 0.736 | 0.115 | 0.849 |
| Female | 3,280 | 0.096 | 0.590 | 0.031 | 0.925 |
| Male | 6,483 | 0.349 | 0.765 | 0.169 | 0.811 |
| White | 8,369 | 0.282 | 0.748 | 0.124 | 0.843 |
| Black | 907 | 0.095 | 0.522 | 0.033 | 0.911 |
| Asian-Pac-Islander | 304 | 0.349 | 0.772 | 0.200 | 0.793 |
| *Amer-Indian-Eskimo (below minimum)* | *102* | *0.157* | *0.625* | *0.070* | *0.882* |
| *Other (below minimum)* | *81* | *0.086* | *0.556* | *0.028* | *0.926* |

**By sex, the model finds genuine high earners far less often among women, and wrongly flags men far more often.** Among people who genuinely earn more than $50,000, the model identifies 59.0% of women (95% interval 54.0% to 63.8%) against 76.5% of men (74.5% to 78.3%); among those who do not, it wrongly flags 3.1% of women against 16.9% of men. Women are selected at 9.6%, against 34.9% for men. The equalised odds difference is 0.175 (bootstrap 95% interval 0.135 to 0.229), the demographic parity difference 0.252 (0.237 to 0.268), and the demographic parity ratio 0.276, far below the four-fifths benchmark of 0.8. Accuracy is nonetheless *higher* for women (0.925) than for men (0.811). Women are rarely positive, so a model that under-selects them still makes few errors overall, which is exactly why a single accuracy figure hides the disparity.

![Selection rate by group](https://marcgrover-datascience.github.io/fairness-audit/plot_01_selection_rate_by_group.png)

_Figure 1. Selection rate by group for the test set with 95% Wilson intervals, and the overall selection rate._

![True positive and false positive rates by group](https://marcgrover-datascience.github.io/fairness-audit/plot_02_tpr_fpr_by_group.png)

_Figure 2. Error rates by group for the test set with 95% Wilson intervals, showing true positive rates and false positive rates._

**By race, the three groups that can be measured reliably differ in both directions.** The model identifies 52.2% of genuine high earners among Black individuals (95% interval 43.1% to 61.1%), against 74.8% among White and 77.2% among Asian-Pac-Islander individuals, and selects Black individuals at roughly a third of the White rate (9.5% against 28.2%). Asian-Pac-Islander individuals, by contrast, are selected *more* often than White individuals (34.9%) and have the highest false positive rate (20.0%, interval 15.3% to 25.7%). Across these three groups the equalised odds difference is 0.250 (0.166 to 0.378), the demographic parity difference 0.254 (0.196 to 0.315) and the ratio 0.272, again failing the four-fifths benchmark. The two groups below minimum support are plotted faded in Figures 1 and 2, and their intervals show why: Amer-Indian-Eskimo's true positive rate of 0.625 has an interval of 0.386 to 0.815, and Other's 0.556 runs from 0.267 to 0.811. Including them leaves the equalised odds difference at 0.250, because the same groups happen to sit at the extremes, but widens its interval to 0.201 to 0.586, which is why the three-group figure is the headline.

**Collapsing to "Non-White" would have misdescribed every group it covers.** The diagnostic compares each group's gap to White with the pooled gap.

| Group (versus White) | Selection-rate gap | TPR gap | FPR gap |
| --- | --- | --- | --- |
| Black | −0.187 | −0.226 | −0.092 |
| Asian-Pac-Islander | **+0.066** | +0.024 | +0.076 |
| Amer-Indian-Eskimo | −0.125 | −0.123 | −0.055 |
| Other | −0.196 | −0.192 | −0.097 |
| Non-White (pooled, n = 1,394) | −0.128 | −0.127 | −0.057 |

The supported groups' selection-rate gaps point in opposite directions: Black individuals are selected 18.7 percentage points less often than White individuals, while Asian-Pac-Islander individuals are selected 6.6 points *more* often. The pooled gap of −12.8 points describes neither, understating the Black gap by about six points on selection and ten on true positive rate, and erasing the Asian-Pac-Islander result entirely. The pooled category appears as a hatched bar in Figure 1 and Figure 2 for contrast.

**The tuned threshold did not create these gaps; if anything it narrows them slightly.** At the default 0.5 threshold, the sex equalised odds difference is 0.216 and the demographic parity difference 0.322, against 0.175 and 0.252 at 0.626. The demographic parity change is clear (the 0.5 gap is 0.070 larger, interval 0.061 to 0.079), while the equalised odds change is only borderline (+0.041, interval 0.000 to 0.081). For race the changes are unproven, with intervals that include zero. Moving from 0.5 to 0.626 was a choice made for F1, not for fairness, but it is a reminder that threshold selection is itself a fairness-relevant decision.

### Mitigation

Four mitigated variants were fitted on the validation set and judged on the test set: equalised odds and demographic parity, each for sex and for the three supported race groups. Figure 3 shows the before-and-after headline metrics with bootstrap intervals.

![Fairness metrics before and after mitigation](https://marcgrover-datascience.github.io/fairness-audit/plot_03_before_after_fairness_metrics.png)

_Figure 3. Fairness metrics before and after mitigation._

**Sex: the two criteria conflict, and the conflict is asymmetric.**

| Variant | Accuracy | Balanced accuracy | F1 | Selection rate | Equalised odds difference | Demographic parity difference | Parity ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (0.626) | 0.8490 | 0.8103 | 0.7000 | 0.2640 | 0.175 (0.135 to 0.229) | 0.252 (0.237 to 0.268) | 0.276 |
| Baseline (0.5) | 0.8221 | 0.8232 | 0.6895 | 0.3337 | 0.216 (0.202 to 0.239) | 0.322 (0.306 to 0.340) | 0.271 |
| Equalised odds on sex | 0.7614 | 0.7935 | 0.6318 | 0.4085 | **0.029** (0.006 to 0.073) | 0.119 (0.100 to 0.140) | 0.734 |
| Demographic parity on sex | 0.7768 | 0.7889 | 0.6353 | 0.3726 | 0.159 (0.129 to 0.187) | **0.005** (0.000 to 0.025) | 0.986 |

Optimising for equalised odds cuts that gap from 0.175 to 0.029, a clear change (−0.145, interval −0.199 to −0.093), and as a by-product roughly halves the demographic parity gap (0.252 to 0.119, a clear change), though the parity ratio of 0.734 still fails the four-fifths benchmark. Optimising for demographic parity does the opposite job: it brings that gap to 0.005 and the ratio to 0.986, but leaves the equalised odds difference at 0.159, a change from the baseline (−0.015, interval −0.086 to +0.043) that cannot be distinguished from zero. Each criterion can be met, but not both at once, and meeting the lead criterion also does much of the work of the other, whereas the reverse is not true.

**The cost of equalised odds on sex is substantial, and it falls on both groups.**

| Group | TPR before | TPR after | FPR before | FPR after | Selection rate before | Selection rate after | Accuracy before | Accuracy after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Female | 0.590 | 0.830 | 0.031 | 0.263 | 0.096 | 0.329 | 0.925 | 0.748 |
| Male | 0.765 | 0.860 | 0.169 | 0.271 | 0.349 | 0.449 | 0.811 | 0.768 |

The mitigation lifts women's true positive rate by 24 percentage points, but their false positive rate rises more than eightfold, from 0.031 to 0.263. Men's rates rise too, so the model now selects 40.9% of the test set, against a genuine positive rate of 23.9%. Overall accuracy falls from 0.8490 to 0.7614 (8.8 percentage points) and F1 from 0.7000 to 0.6318. Balanced accuracy falls by 0.0168 against the 0.626 baseline and 0.0297 against the 0.5 baseline; the second comparison is the fairer yardstick for the cost of the fairness constraint itself, since the 0.5 threshold sits closer to the balanced-accuracy optimum that `ThresholdOptimizer` was targeting. Figure 4 places every variant on a balanced-accuracy-versus-disparity plot.

![Balanced accuracy versus equalised odds difference](https://marcgrover-datascience.github.io/fairness-audit/plot_04_accuracy_disparity_tradeoff.png)

_Figure 4. Balanced accuracy versus equalised odds difference._

**Equalisation can only reach points both groups can reach.** Figure 5 shows each group's ROC curve, its baseline operating point and its post-mitigation point. The model discriminates better for women than for men across the low and middle false-positive range, yet after equalised odds the female point lands close to the Male curve and well below the Female curve. Equalised odds asks every group to sit at the same point, so that point must lie within what each group's curve can reach, and the weaker curve therefore sets the limit. The mitigation levels towards the group the model serves less well, rather than lifting each group to the best the model could do for it.

![Group ROC curves and operating points](https://marcgrover-datascience.github.io/fairness-audit/plot_05_group_operating_points.png)

_Figure 5. Group ROC curves and operating points._

**The direction of equalisation depends on the objective, not just the constraint.** Repeating the sex equalised odds mitigation with plain accuracy as the objective, instead of balanced accuracy, meets the same constraint at a very different place.

| Objective | Accuracy | Balanced accuracy | Selection rate | Female TPR | Male TPR | Female FPR | Male FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (0.626) | 0.8490 | 0.8103 | 0.2640 | 0.590 | 0.765 | 0.031 | 0.169 |
| Balanced accuracy (used above) | 0.7614 | 0.7935 | 0.4085 | 0.830 | 0.860 | 0.263 | 0.271 |
| Accuracy | 0.8450 | 0.7415 | 0.1756 | 0.525 | 0.547 | 0.067 | 0.055 |

Under the accuracy objective, overall accuracy barely moves (0.8450), which looks like a free fix. It is not: the groups are equalised *downwards*, with men's true positive rate falling from 0.765 to 0.547 and the model selecting only 17.6% of the test set, below the 23.9% who genuinely earn more than $50,000. Balanced accuracy has dropped to 0.7415. The same fairness constraint can therefore level groups up, at the price of many more false positives, or down, at the price of many more missed positives. Which is acceptable is a decision about who should bear the cost.

**Race: a clear improvement on the lead criterion, but noisier and less trustworthy than sex.**

| Variant (three supported groups) | Accuracy | Balanced accuracy | F1 | Selection rate | Equalised odds difference | Demographic parity difference | Parity ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (0.626) | 0.8490 | 0.8103 | 0.7000 | 0.2640 | 0.250 (0.166 to 0.378) | 0.254 (0.196 to 0.315) | 0.272 |
| Equalised odds on race | 0.8017 | 0.8205 | 0.6741 | 0.3690 | **0.101** (0.052 to 0.169) | 0.159 (0.096 to 0.218) | 0.643 |
| Demographic parity on race | 0.7964 | 0.8195 | 0.6701 | 0.3779 | 0.126 (0.093 to 0.215) | **0.037** (0.008 to 0.098) | 0.911 |

Equalised odds on race reduces that gap from 0.250 to 0.101, a clear change (−0.150, interval −0.272 to −0.046), and demographic parity on race reduces its own gap from 0.254 to 0.037 (clear). But the equalised odds change under the demographic parity variant (−0.125, interval −0.263 to +0.017) is unproven. The cost is again borne by groups that were doing well: under equalised odds, Black individuals' true positive rate rises from 0.522 to 0.835 but their false positive rate rises from 0.033 to 0.206 and their accuracy falls from 0.911 to 0.799, while White accuracy falls from 0.843 to 0.802 and Asian-Pac-Islander accuracy from 0.793 to 0.730. Overall accuracy falls by 4.7 points (0.8490 to 0.8017), though balanced accuracy is 0.0027 lower than the 0.5 baseline, a much smaller cost than for sex.

Three things limit how far this result can be trusted. First, randomisation matters: across 20 random seeds the race equalised odds difference ranged from 0.053 to 0.126, against 0.101 in the headline run, while for sex it ranged only from 0.005 to 0.037. Second, even a group that met the minimum-support rule did not transfer cleanly: in Figure 5 the Asian-Pac-Islander point lands visibly apart from the other two groups (a false positive rate of 0.307 against 0.206 and 0.218), despite 51 validation positives. The minimum-support rule is therefore necessary, not sufficient. Third, Amer-Indian-Eskimo and Other were left at the original 0.626 threshold, so their outcomes are unchanged and, as measured, the audit cannot say whether the model is fair to them, before or after.

**Correcting one attribute did not help the other, and usually widened it.** Each mitigated variant selects many more people overall (between 36.9% and 40.9% against 26.4%), and the demographic parity gap on the attribute that was *not* corrected widened in all four cases. Equalising odds on sex raised the race parity gap by 0.051 (clear, interval 0.006 to 0.098), and equalising odds on race raised the sex parity gap by 0.076 (clear, interval 0.064 to 0.087); the corresponding demographic parity variants also widened the other attribute's gap (+0.074, clear, and +0.039, borderline). The equalised odds changes on the other attribute were all unproven or borderline. A model corrected for one group dimension at a time therefore says nothing about the intersection, or about the groups that were not the target.

## Conclusions:

**The audit informs the decision; it does not make it.** The goal was to give a decision-maker the evidence to decide whether the model should proceed, proceed with conditions, or be withheld. The evidence supports more than one of these conclusions. Which is right depends on the decision the model would inform, which fairness criterion matters for it, and who should bear the cost of correction. Those are judgements for the people accountable for the decision, not for the analysis.

**What the evidence establishes.**

- **The disparities are real, not noise.** At its recommended threshold the model identifies 59% of genuine high earners among women against 77% among men, and 52% among Black individuals against 75% among White individuals. The equalised odds differences (0.175 for sex, 0.250 for race) have intervals well clear of zero, and both demographic parity ratios are around 0.27.
- **Headline accuracy hides them.** Overall accuracy of 0.8490 gave no hint of any of this, and accuracy is higher for the group the model under-selects.
- **Correction is possible without retraining, but it moves errors rather than removing them.** Mitigation cut the sex equalised odds gap to 0.029 at a cost of 8.8 points of accuracy, largely by raising women's false positive rate about eightfold. The race gap fell to 0.101 at a cost of 4.7 points, but less stably.
- **The two criteria cannot both be met.** Meeting equalised odds did much of the work of demographic parity, but not the reverse, and correcting one attribute widened the other's parity gap.
- **Two groups cannot be assessed at all.** Amer-Indian-Eskimo and Other are too small to say whether the model is fair to them, before or after mitigation.

**The options this evidence supports.**

| Option | Evidence in its favour | What a decision-maker would be accepting |
| --- | --- | --- |
| **Proceed unchanged** | Highest accuracy and F1; the tuned threshold did not create the gaps and slightly narrows them; if the income label is accepted as sound, differences in selection rates are not in themselves an error. | Statistically clear error-rate gaps on the lead criterion for both attributes, which remain even if the label is accepted; no evidence for two groups; a model that uses sex and race as inputs. The evidence gives this option the least support. |
| **Proceed with conditions** (for example, post-processing mitigation, human review of borderline cases, and group-level monitoring) | The sex equalised odds gap is almost closed with no retraining; the race gap is clearly reduced; the cost of correction is quantified, so it can be chosen deliberately. | An accuracy loss of 4.7 to 8.8 points and many more false positives (or, under an accuracy objective, many more missed positives); a protected attribute used at decision time; a race result that varies with the random seed; wider parity gaps on the attribute not corrected; two groups left unprotected. |
| **Withhold and retrain or replace** | Avoids using sex and race as inputs and at decision time; the Next steps set out a route (retraining without the sensitive attributes, proxy testing, in-processing mitigation, larger data). | Delay and cost, with no evidence yet that a retrained model would be fairer, since proxies may reproduce the disparity. |

**Any adjustment that relies on group-specific thresholds uses a protected attribute at decision time.** In a UK context this could raise direct-discrimination concerns under the Equality Act 2010, depending on the setting, and the model itself already takes sex and race as inputs. The mitigation here is a technical demonstration, not a deployable fix, and this is not legal advice.

**Small groups are where this kind of analysis is weakest.** Collapsing the small groups, with everyone else, into a single Non-White category would have produced an answer, but a misleading one: the pooled selection gap of −12.8 points describes neither the Black gap (−18.7) nor the Asian-Pac-Islander gap (+6.6). On data of this size, the groups that most need protecting from a biased model are the ones the tooling is least able to measure.

**What the audit demonstrates about the technique.**

- **Disaggregation is where the findings come from.** None of the disparities is visible in the overall figures.
- **Uncertainty belongs on every group metric.** The Wilson intervals show where groups are too small to read, and the paired bootstrap separates clear changes from borderline and unproven ones.
- **Post-processing is cheap and transparent but not free**, and its result depends on the objective, the constraint, the random seed and the fitting data. All four matter.
- **The value lies in the method, not the figures.** UCI Adult Income's income label reflects the pay patterns of 1994, and equal treatment *relative to that label* is not the same as fairness, so none of these figures describe any real decision system.

The design limits set out in the Methodology apply to every result above: the intervals capture test-set sampling noise only, many comparisons are made without correction, and the baseline threshold was tuned on the test set.

This project completes the question left open by the rest of the UCI Adult Income series: the [MLP](https://marcgrover-datascience.github.io/feedforward-neural-network/) showed the model is accurate, [LIME](https://marcgrover-datascience.github.io/lime/) and [Counterfactual Explanations](https://marcgrover-datascience.github.io/counterfactual-explanations/) showed how it reaches and could change a decision, and this audit asks whether it does so evenly. It also supplies the evidence behind the Fairness pillar of the [Ethics in Applied Data Science](https://marcgrover-datascience.github.io/data-science-ethics/) page.

## Next steps:  

This is a portfolio script operating on a public dataset with a pre-built model. It cannot replicate the legal review, stakeholder consultation, domain expertise or production constraints that a real fairness review would involve, and it makes no claim to. The extensions below are scoped accordingly.

- **Test whether removing the sensitive attributes helps.** Retraining the MLP without `sex` and `race` would test whether proxies reproduce the disparity. The obvious candidates are `relationship` (which encodes husband and wife), `marital_status`, `occupation` and the `capital_gain` and `capital_loss` features that dominated the LIME explanations. A proxy analysis measuring each feature's association with the sensitive attributes was scoped but deliberately left out to keep this project light, and is the natural first extension.
- **Use data large enough to support the groups that matter.** UCI Adult Income is old, small for several groups and coarse in its categories. A more recent, larger dataset such as the American Community Survey-based benchmarks proposed as replacements for UCI Adult Income (Ding et al., 2021) would allow reliable measurement for more groups, and finer categories than "Other".
- **Add intersectional analysis.** Sex and race were audited separately, and correcting one widened the other's demographic parity gap. Examining combinations such as Black women or Asian-Pacific men is more informative but needs far more positives per cell than this sample offers.
- **Compare mitigation approaches.** Pre-processing and in-processing methods, such as Fairlearn's `ExponentiatedGradient`, do not need the protected attribute at decision time, and so avoid the Equality Act concern about group-specific thresholds. Comparing them with post-processing on the same split is a clean next experiment.
- **Examine calibration.** The MLP was trained on rebalanced data, so its probabilities are not calibrated to the real positive rate. Whether a score of 0.7 means the same thing for each group (the third common fairness criterion) is not examined here.
- **Quantify the uncertainty in the fit itself.** Re-running the threshold fitting inside every bootstrap resample, or cross-fitting thresholds across several splits, would capture uncertainty this project's intervals exclude, and a multiple-comparison correction would make the "clear" verdicts more conservative.
- **Monitor fairness in production.** A real deployment would track group-level selection and error rates over time, alongside the drift monitoring suited to the MLOps & Deployment category, since a model that passes an audit at launch can fail it later as the population shifts.
- **Take the decision to the people accountable for it.** The most important next step is outside any script: deciding with legal, compliance and domain colleagues which criterion applies, which disparities are tolerable, and who reviews the model when it is wrong.

## Python code:
You can view the full Python script used for the analysis here: 
[View the Python Script](/fairness_audit_v3.py)

To run it, place the following files from the earlier UCI Adult Income projects in the same folder: `adult_income_cleaned.csv` (from the EDA project), and `mlp_model.joblib`, `preprocessor.joblib`, `X_test_raw.csv` and `y_test.csv` (from the MLP project). The script was developed against scikit-learn 1.8.0, Fairlearn 0.15.0 and statsmodels 0.14.5; the model and preprocessor were pickled under scikit-learn 1.8.0, so unpickling them needs a compatible version. It stops with a clear message if the re-derived splits, the published ROC-AUC and PR-AUC, or the recomputed 0.626 threshold do not match the MLP page. It is organised into nine commented sections — loading the artefacts, reproduction and verification, group support, the baseline audit, the Non-White diagnostic, mitigation, the before-and-after comparison with a paired bootstrap, visualisations, and export — and writes five charts and a summary CSV (`fairness_audit_summary.csv`) to the same folder.
