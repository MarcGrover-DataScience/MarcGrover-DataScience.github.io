---

layout: default

title: Does the Model Treat Groups Differently? (Fairness Audit)

permalink: /fairness-audit/

---

# This project is in development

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

A fairness audit asks whether a model's behaviour differs systematically between groups of people, and by how much. Its foundation is *disaggregated evaluation*: instead of reporting a single accuracy figure for the whole test set, every metric is broken down by group, so that an overall result that looks strong cannot hide a group for whom the model performs very differently. On top of that sit group fairness metrics, each encoding a different idea of what "equal treatment" means:

- **Demographic parity** asks whether groups are selected at equal rates, regardless of the true outcome. It is reported as a difference (the gap between the highest and lowest group selection rates) and as a ratio, the latter being the basis of the familiar "four-fifths rule", a US employment-selection benchmark under which a group's selection rate below 80% of the highest group's is treated as evidence of adverse impact.
- **Equalised odds** asks whether people who genuinely belong to the positive class (and, separately, those who do not) are treated alike across groups: equal true positive rates *and* equal false positive rates. Equal opportunity is its weaker, true-positive-only cousin.

These criteria cannot generally all be satisfied at once when the groups' underlying positive rates differ, as they do in almost every real dataset, so choosing between them is a judgement about the decision at hand, not a technical default. Where a disparity is found, mitigation can be applied before training (reweighting or resampling the data), during training (constraining the model), or after it. This project uses the third: **post-processing**, implemented by Fairlearn's `ThresholdOptimizer`, following the approach of Hardt, Price and Srebro (2016). It leaves the trained model untouched and learns group-specific decision rules on top of its scores. That makes it model-agnostic and cheap — no retraining is needed — at the price of using the protected attribute at decision time, a significant legal and ethical consideration discussed below.

This approach is applicable across many sectors and scenarios. Practical examples showing where fairness auditing provides clear business value include:

🏦 **Finance**:

**Credit approval audits**: A lender compares approval rates and false-decline rates across sex and ethnic groups before launching a new scorecard, producing the evidence needed to show that a neutral-looking model is not creating indirect discrimination (a concept covered in the UK by the Equality Act 2010, and by fair-lending rules elsewhere).

**Insurance pricing review**: An insurer checks whether a pricing model's premiums differ systematically by protected characteristic once legitimate risk factors are accounted for, and tests whether apparently neutral inputs are acting as proxies.

**Fraud-flag error rates**: A bank measures whether its transaction-monitoring model wrongly flags legitimate customers from some groups more often than others, since a false positive means a frozen card and a wasted phone call.

🏥 **Healthcare**:

**Risk stratification**: A hospital checks that a model flagging patients for an intensive care-management programme identifies genuinely high-need patients at similar rates across ethnic groups. A widely cited 2019 US study found precisely this kind of gap in a deployed algorithm that used healthcare cost as a stand-in for health need.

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

## Methodology:  

The methodology builds directly on the artefacts and splits established by the [MLP project](https://marcgrover-datascience.github.io/feedforward-neural-network/), extending them with a disaggregated audit, a pre-specified small-group rule, a post-processing mitigation, and a bootstrap that separates real changes from noise. It is implemented in Python, using Fairlearn (0.15.0) for group metrics and mitigation, scikit-learn (1.8.0) for the model pipeline, statsmodels (0.14.5) for Wilson confidence intervals, and Seaborn and Matplotlib for visualisation. It fits the evaluation and pre-deployment review stages described on the [Data Science Workflow](https://marcgrover-datascience.github.io/data-science-workflow/) page.

**Dataset.** The UCI Adult Income (Census Income) dataset is an extract from the 1994 US Census database, available from the UCI Machine Learning Repository at [https://archive.ics.uci.edu/dataset/2/adult](https://archive.ics.uci.edu/dataset/2/adult). It is the same dataset used throughout the portfolio's Adult series — the [EDA](https://marcgrover-datascience.github.io/exploratory-data-analysis/), MLP, LIME and Counterfactual Explanations projects — which is appropriate here because this project explicitly extends that series. The analysis uses the 48,813-record cleaned extract produced by the EDA project. The target is whether annual income exceeds $50,000, which is true for 23.9% of the held-out test set. The sensitive attributes are `sex` (recorded as Female or Male) and `race` (five categories: White, Black, Asian-Pac-Islander, Amer-Indian-Eskimo and Other).

**Known issues with the data, stated up front.** The data is more than thirty years old, and Adult is widely criticised as a fairness benchmark: its categories are coarse by modern standards (sex is recorded as binary, and "Other" is a catch-all), and its population and variables are a poor stand-in for any current decision process. The results below therefore illustrate the *method*; they are not findings about the world today.

**The audited model uses the sensitive attributes as inputs.** `sex` and `race` are two of the 14 raw features the MLP was trained on. This matters in two ways. First, "fairness through unawareness" — leaving protected attributes out of the model — is not the situation being audited, so the audit examines outcomes, not inputs. Second, in a UK decision context, a model that used sex or race directly as inputs would itself raise discrimination concerns, independently of anything done to mitigate its behaviour. This is returned to in the Conclusions and Next Steps.

**Auditing an existing artefact, and proving it is the same one.** The trained MLP and fitted preprocessor exported by the MLP project are loaded unchanged and wrapped in a single scikit-learn `Pipeline`, so that one object accepts raw columns — including the sensitive attribute — and returns probabilities, exactly as a scoring service would. No part of the model is retrained. The MLP project exported its test set but not its validation set, and `ThresholdOptimizer` needs data to fit on that it is not evaluated against. The validation set was therefore re-derived by repeating the MLP project's feature engineering and its two seeded, stratified splits (80/20, then 85/15, seed 42), giving 33,192 training, 5,858 validation and 9,763 test rows. Because the splits are seeded, this should reproduce the original sets exactly, and the script verifies that rather than assuming it, stopping if any check fails:

- the re-derived test set must be identical to the exported `X_test_raw.csv` and `y_test.csv`;
- test ROC-AUC must be 0.9141 and PR-AUC 0.7920, as on the MLP page;
- the F1-optimal threshold, recomputed from the test-set precision-recall curve exactly as the MLP project did, must be 0.626.

All checks passed. The validation set was used in the MLP project only for early stopping, never for weight updates, so fitting thresholds on it and judging them on the test set is a legitimate out-of-sample comparison.

**Operating points.** The audit's primary operating point is the tuned 0.626 threshold, the model as the MLP page recommends using it. The default 0.5 threshold is shown as a comparison, because the choice of threshold is itself a fairness-relevant decision. At 0.626 the model achieves accuracy of 0.8490, balanced accuracy of 0.8103 and F1 of 0.7000 on the 9,763-row test set (the MLP page reports F1 but not accuracy at this threshold); at 0.5 the corresponding figures are 0.8221, 0.8232 and 0.6895. One caveat applies throughout: the 0.626 threshold was tuned on the same test set it is evaluated on, which slightly flatters the baseline relative to the mitigated variants, whose thresholds are fitted on validation data. This marginally *overstates* the cost of mitigation.

**Group metrics, with uncertainty on every one.** Fairlearn's `MetricFrame` breaks accuracy, selection rate, true positive rate (TPR) and false positive rate (FPR) down by group. 95% Wilson confidence intervals are added to every group rate, because they behave sensibly for small groups and for rates near 0 or 1, where the simple normal approximation can stray outside the range [0, 1]. Each hand-built rate is cross-checked against `MetricFrame`. The headline metrics are the **equalised odds difference** (the larger of the TPR gap and the FPR gap, and the lead criterion because it conditions on the true outcome) and the **demographic parity difference and ratio**, shown alongside. The four-fifths rule is reported as a familiar yardstick only; it is a US employment-selection benchmark, not a legal test for a model of this kind.

**A rule for small groups, fixed before looking at any group-level result.** True positive rates depend on how many genuine positives a group contains, so a group's usefulness for fairness measurement depends on those counts, not its total size. A group is treated as reliably measurable only if it has at least 30 true positives *and* 30 true negatives in both the validation set (where mitigation is fitted) and the test set (where it is judged). Thirty is a conventional minimum, not a power calculation: even at 30 a TPR interval is roughly ±16 percentage points. Applying the rule, White, Black and Asian-Pac-Islander qualify, while Amer-Indian-Eskimo (16 test positives, 5 in validation) and Other (9 and 9) do not. Groups below the minimum are still reported, with their wide intervals, but are excluded from the headline gaps, and are left at the original 0.626 decision in the mitigation, flagged as unprotected.

**Why not collapse to "Non-White"?** Pooling all non-White groups into one is a common shortcut because it makes every group large. It was deliberately not used as the analysis frame, because pooling heterogeneous groups can average offsetting effects into a figure that describes none of them, and because it treats very different communities as interchangeable. Instead, the pooled Non-White category appears once, as a labelled diagnostic: each group's gap to White is computed alongside the pooled gap, so any masking is shown rather than asserted.

**Mitigation design.** `ThresholdOptimizer` is fitted on the 5,858-row validation set and evaluated on the test set, using balanced accuracy as its objective. That choice needs explaining: `ThresholdOptimizer` cannot optimise F1, which is the criterion used to tune the 0.626 threshold, and balanced accuracy is the supported objective least dominated by the 76% majority class. It does, however, pull decisions towards selecting more people than the F1-tuned threshold does, which affects how the "cost" of mitigation should be read, and is tested by a sensitivity check. Two fairness constraints are applied through the same method — equalised odds and demographic parity — so that the conflict between them is shown empirically rather than asserted. Sex is the primary mitigation, being two large, well-powered groups. Race is a secondary demonstration, applied to the three supported groups only. Equalised odds is a *randomised* predictor: for some groups it mixes two thresholds at random, so two people with identical features can receive different decisions. That is a further fairness-relevant caveat in its own right, and the stability of the results across 20 random seeds is reported.

**Separating real changes from noise.** A paired bootstrap of 1,000 resamples of the test set applies every variant to the same resample, so the interval on the change from the baseline reflects the difference between decision rules and not the luck of the draw. A change is reported as *clear* only if its interval excludes zero, as *borderline* if it only just does, and otherwise as *unproven*. Three limits apply. The intervals capture test-set sampling noise only, not the uncertainty in fitting thresholds on the validation set, so they are optimistic for the mitigated variants. Many comparisons are made without correction, so "clear" means indicative rather than conclusive. And max-minus-min statistics are biased upward when groups are small, which is a further reason the five-way race figures are treated with low confidence.


## Results:

Results from the project related to the business objective.

## Conclusions:

Conclusions from the project findings and results.

## Next steps:  

Next steps based on current results and conclusions from above and suggested follow-up actions, analysis etc.

## Python code:
You can view the full Python script used for the analysis here: 
[View the Python Script](/fairness_audit_v3.py)
