---
layout: default
title: Mobile game retention (Bayesian A/B test)
permalink: /bayesian-ab-test/
---

### Goals and objectives:

This portfolio project revisits A/B testing from a Bayesian perspective, as a companion to my earlier [chi-squared A/B testing](https://marcgrover-datascience.github.io/ab-test/) project. The business scenario is a real mobile game experiment. In the puzzle game *Cookie Cats*, players progress along a map of levels that is divided into sections by **gates**: progression checkpoints at which further progress is temporarily blocked until an unlocking condition is met. Depending on the version and features available, a player can unlock a gate by waiting, by paying to unlock it immediately, by collecting the required keys through play, or by asking friends for keys. Descriptions of the experiment often summarise this as "wait or pay", but this is a simplification; the gate is best understood as a temporary progression barrier rather than simply a demand for payment.

Gates serve several related purposes. They introduce a natural pause in long play sessions, encourage players to return to the game later, control how quickly players consume content, and support monetisation, since some players will pay rather than wait or use another unlocking route. The published description of this experiment presents the gate as an enforced break intended to increase and prolong players' enjoyment of the game, while also supporting in-app purchases.

The experiment did not compare having a gate with having no gate. It compared the **position of the first gate**: 90,189 new players were randomly assigned to a version in which the first gate was positioned at level 30 (**gate_30**, the existing design and the control group) or at level 40 (**gate_40**, the treatment group). For each player, the dataset records whether they returned to the game 1 day and 7 days after installing it, and how many game rounds they played in their first 14 days. The objective is to decide which gate position the game should use, with player retention as the primary measure of success.

The frequentist approach used in the earlier project asks: *if there were truly no difference, how surprising would this data be?* The answer, a p-value, is often misread as the probability that the new version is better. The Bayesian approach answers that question directly. It produces a full probability distribution for the true retention rate of each version, from which it is possible to state, for example, that "there is a 96% probability that gate_30 retains more players than gate_40", and to quantify how much retention would be lost, on average, if the wrong version were chosen. These outputs map naturally onto business decisions, where the question is rarely "is the difference statistically significant?" and more often "which option should we choose, and how risky is that choice?"

The analysis is deliberately not limited to producing a single headline number. It is built around three pre-agreed decision criteria, each answering a different question:
- **Probability of being better:** is one version better with at least 95% probability?
- **Expected loss:** if we choose that version and are wrong, is the average cost below 0.1 percentage points of retention?
- **Region of practical equivalence (ROPE):** is the difference large enough to matter in practice, defined here as more than ±0.5 percentage points?

Beyond the core analysis, the project covers the areas where Bayesian A/B testing is most often misunderstood or misapplied. The Bayesian result is placed side by side with the equivalent frequentist test on the same data, to show exactly where the two approaches agree, where they differ, and why. The influence of the prior (the assumption made before seeing the data) is tested with four alternatives. The model's assumptions are checked against the data, and the main model is independently reproduced with PyMC, a widely used probabilistic programming library. Two secondary metrics are analysed: 7-day retention, and game rounds played, which requires a different technique because it is a heavily skewed count rather than a yes/no outcome. Finally, the project examines the "peeking" problem, the common belief that Bayesian tests can be checked as often as desired without consequence, using a simulation of experiments in which there is no real difference.

Taken together, the project demonstrates not only the correct implementation of Bayesian A/B testing, but the judgement to validate models, recognise when a plausible-looking model gives misleading answers, distinguish a probable difference from a practically meaningful one, and communicate uncertainty honestly to decision-makers.

### Application:

A/B testing compares two versions of a product, process or message by randomly assigning people to each and measuring the outcome. Both frequentist and Bayesian methods can analyse the same experiment, and with large samples and neutral assumptions they usually produce very similar numbers. The difference lies in the question each answers and in how naturally the answer supports a decision.

The **frequentist** approach (chi-squared tests, t-tests, p-values and confidence intervals) treats the true difference between versions as a fixed, unknown quantity and asks how the data would behave across hypothetical repetitions of the experiment. It is the established standard in regulated settings and scientific publication, and it provides well-understood control over error rates.

The **Bayesian** approach treats the true difference as uncertain and describes that uncertainty with a probability distribution, which is updated as data arrives. It allows direct probability statements about the quantity the business cares about, incorporates the cost of a wrong decision through expected loss, and can formally include prior knowledge, such as the results of earlier tests. It is widely used by experimentation platforms because its outputs are easier for non-specialists to interpret correctly. This project shows that these advantages are real, but that they do not remove the need for careful study design.

#### Key concepts

The following terms are used throughout this page:

| Concept | Meaning |
|---|---|
| **Prior** | What is assumed about a quantity *before* seeing the data. Here, a "uniform" prior treats every retention rate from 0% to 100% as equally plausible. |
| **Posterior** | The updated belief *after* combining the prior with the data. It is a full probability distribution, not a single number. |
| **Credible interval / HDI** | A range that contains the true value with a stated probability (95% here). The **highest density interval (HDI)** is the narrowest such range. |
| **Confidence interval** | The frequentist counterpart. Strictly, it means that 95% of intervals constructed this way would contain the true value, which is not the same as a 95% probability that this particular interval does. |
| **Percentage points (pp)** | The absolute gap between two percentages. A change from 44.82% to 44.23% is −0.59 pp, which is a relative change of −1.3%. |
| **Expected loss** | The average amount of retention given up by choosing a version, across all plausible scenarios in which it is actually the worse option. It combines the *chance* of being wrong with the *cost* of being wrong. |
| **ROPE** | Region of practical equivalence: a band of differences too small to matter to the business, here ±0.5 pp. A result is only practically meaningful if the difference is confidently outside this band. |
| **Monte Carlo simulation** | Answering a probability question by drawing a large number of random samples and counting outcomes. |
| **MCMC** | Markov chain Monte Carlo: a family of algorithms (used by PyMC) that draw samples from a posterior distribution when it cannot be calculated directly. |

Bayesian A/B testing is applicable wherever decisions are made under uncertainty and the cost of an error can be estimated.

💻 In **technology**, product teams test changes to onboarding, pricing pages and features. Bayesian methods are well suited to this setting because the output, "an 85% chance this variant improves conversion, with a small expected loss", can be acted on directly by product managers. Prior results from similar tests can also be used to temper exaggerated early findings.

🛍️ In **retail**, promotional mechanics, recommendation algorithms and checkout designs are tested continuously, often across many product categories. Bayesian expected loss allows a retailer to make a reasonable decision when an effect is small and a conventional test would remain inconclusive, provided the cost of a wrong choice has been explicitly judged to be acceptable.

🏦 In **financial services**, firms test application journeys, communication wording and risk disclosures. Credible intervals and practical equivalence ranges support decisions such as demonstrating that a simplified form performs *no worse* than the existing one, which is a common requirement when a change is introduced for cost or compliance reasons.

🏭 In **manufacturing and procurement**, the same framework compares suppliers, process settings or approval workflows on defect rates, on-time delivery or processing times. Where a decision must be made with limited data, a prior based on historical performance can be formally combined with new evidence, and the full posterior distribution supports risk-based rather than all-or-nothing decisions.

### Methodology:

The workflow was developed in Python using Pandas and NumPy for data handling, SciPy for probability distributions, statsmodels for the frequentist comparison tests, PyMC (version 6, with the nutpie sampler) for MCMC models, and Matplotlib for visualisations. The dataset is the publicly available Cookie Cats A/B test dataset from [Kaggle](https://www.kaggle.com/datasets/marwandiab/cookie-catsdataset?). It identifies each player's experimental version only as gate_30 or gate_40, and does not record whether a player reached the gate or how they unlocked it. All random processes use a fixed seed, so the results on this page are exactly reproducible.

The Kaggle dataset page does not specify a licence. The dataset is therefore used here for educational and analytical purposes, with the source clearly attributed.

**Data integrity checks** were performed before any analysis. The script confirms that all expected columns are present, that there are no missing values, that no player appears more than once (a player in both groups would invalidate the comparison), and that only the two expected group labels exist. It then performs a **sample ratio mismatch (SRM)** check: a chi-squared goodness-of-fit test of whether the split between groups is consistent with the intended 50/50 allocation. A significant imbalance can indicate a fault in how players were assigned or recorded, which could bias the results. Finally, the game-rounds field is screened for extreme outliers, defined as values more than ten times the 99.9th percentile.

**The Beta-Binomial model** is the core Bayesian model for a yes/no outcome such as retention. The number of retained players in each group is modelled as a binomial outcome with an unknown retention rate, and that rate is given a Beta(1, 1) prior, which is uniform across 0% to 100%. The Beta distribution is the *conjugate* prior for this problem, which means the posterior can be calculated exactly with a simple formula: with *s* retained players out of *n*, the posterior is Beta(1 + *s*, 1 + *n* − *s*). No approximation or sampling algorithm is needed for this step.

**Decision metrics** were calculated by Monte Carlo simulation. 200,000 plausible retention rates were drawn from each group's posterior and compared pair by pair, with each pair representing one plausible version of reality given the data. From these draws the script calculates the probability that each version is better, the posterior distribution of the absolute difference (in percentage points) and of the relative lift (in percent), the 95% HDI for each, the expected loss of choosing each version, and the probability that the difference lies within the ROPE. The pre-agreed decision rule chooses a version only if it is better with at least 95% probability **and** the expected loss of choosing it is no more than 0.1 pp. The ROPE assessment is reported separately, to distinguish a *probable* difference from a *practically meaningful* one.

**Frequentist comparison.** A two-proportion z-test and a chi-squared test (without continuity correction, so that the two are mathematically equivalent) were run on the same data, together with Wilson confidence intervals for each group and a Newcombe confidence interval for the difference. The results are presented side by side with the Bayesian outputs.

**Prior sensitivity analysis** repeats the analysis under four priors: uniform Beta(1, 1); Jeffreys Beta(0.5, 0.5), a standard "minimally informative" choice; a weakly informative Beta(9, 11), centred on 45% and equivalent to 20 players' worth of information; and a deliberately strong *sceptical* prior, Beta(4,500, 5,500), equivalent to 10,000 players per group. Because the same prior is applied to both groups, a strong prior pulls both rates towards the same value and so shrinks the estimated difference towards zero. This tests whether the conclusion depends on the assumption made before seeing the data.

**Model checking.** The Beta-Binomial model assumes that every player within a group shares the same underlying retention probability. A **posterior predictive check** tests this assumption by simulating new data from the fitted model and comparing it with the real data: each group was divided into 20 batches, and the variation in retention between batches was compared with the variation the model predicts. The model was also refitted using MCMC in PyMC. Because the exact answer is known for this model, this confirms that the sampling-based approach, which is needed for more complex models, reproduces it. MCMC convergence was assessed with the **R-hat** statistic, which compares independent sampling chains: values below 1.01 indicate that the chains agree and the results can be trusted.

**7-day retention** was analysed with the same Beta-Binomial model and decision rules. It was treated as a secondary metric: 1-day retention was designated as the primary metric in advance, because examining several metrics and then reporting whichever looks most favourable inflates the chance of a spurious finding.

**Game rounds** required a different approach. The data is a heavily right-skewed count: the median player played 16 or 17 rounds, but some played several hundred, and there is no convenient exact Bayesian model for the mean of such data. The primary method was the **Bayesian bootstrap**. Each of 20,000 draws assigns random weights to the observed players and calculates a weighted mean, and together the draws form a posterior distribution for the mean without assuming any particular shape for the data. Separate decision thresholds were set for this metric: a ROPE of ±2 rounds per player (about 4% of the mean) and an expected-loss tolerance of 0.5 rounds. One extreme outlier was excluded from this analysis only. As a comparison, a **negative binomial model**, a standard parametric model for over-dispersed counts, was fitted in PyMC, and its fit to the data was assessed by comparing its predicted spread, proportion of zeros and 99th percentile with the observed values.

**Sequential monitoring.** In practice, experiments are often monitored while they are running, with a decision taken as soon as a result appears conclusive. Two analyses examine the consequences. First, because the dataset does not record when players joined, player arrival was simulated in 21 random orders, and the posterior probability was recalculated after every 1,000 players. At these sample sizes, a normal approximation to the posterior was used for speed, after checking its accuracy against the full Monte Carlo result. Second, an **A/A simulation** generated 5,000 artificial experiments in which both groups have *exactly the same* true retention rate, the same size as the real experiment, and recorded how often each decision rule would declare a "winner" when checked between 1 and 20 times during the experiment. Two rules were compared: the agreed rule, and a stricter **practical superiority** rule, which declares a winner only if it is at least 95% probable that the difference exceeds the ROPE.

**Eleven visualisations** were produced: observed retention rates by group; posterior distributions of 1-day retention; the posterior of the difference with the HDI and ROPE marked; the posterior of the relative lift; the expected loss of each decision; confidence intervals against credible intervals; the posterior of the difference under each prior; 1-day against 7-day retention differences; the difference in mean game rounds from both methods; sequential monitoring paths; and false-winner rates from the A/A simulation.

### Results:

#### Data integrity and descriptive statistics

All integrity checks were passed, with one important exception. The sample ratio mismatch check found 44,700 players in gate_30 and 45,489 in gate_40, an imbalance that is unlikely under a true 50/50 allocation (χ² = 6.90, p = 0.0086). Each group is analysed using its own sample size, so the imbalance does not distort the calculations themselves; however, in a live experiment it would be a signal to investigate the assignment process before relying on the result. One extreme outlier was identified: a single gate_30 player recorded 49,854 game rounds, against a 99.9th percentile of 1,074.

| Group | Players | 1-day retention | 7-day retention | Median game rounds |
|---|---|---|---|---|
| gate_30 | 44,700 | 44.82% | 19.02% | 17 |
| gate_40 | 45,489 | 44.23% | 18.20% | 16 |

**Plot 1** compares the observed retention rates. gate_30 retains slightly more players at both 1 and 7 days.

![plot_bayes_01_retention_rates](plot_bayes_01_retention_rates.png)

#### Primary metric: 1-day retention

With the uniform prior, the posterior distributions were Beta(20,035, 24,667) for gate_30 and Beta(20,120, 25,371) for gate_40, with posterior means of 44.82% and 44.23%. **Plot 2** shows that the two posteriors overlap only partly: each is narrow, reflecting the large sample, and gate_30's sits to the right.

![plot_bayes_03_posteriors](plot_bayes_03_posteriors.png)

| Measure | Result |
|---|---|
| P(gate_30 retains more players than gate_40) | 0.962 |
| Difference (gate_40 − gate_30), posterior mean | −0.59 pp |
| 95% HDI for the difference | −1.24 pp to +0.06 pp |
| Relative lift of gate_40, posterior mean (95% HDI) | −1.31% (−2.74% to +0.13%) |
| Expected loss if gate_30 is chosen | 0.005 pp |
| Expected loss if gate_40 is chosen | 0.595 pp |
| P(difference within ROPE of ±0.5 pp) | 0.393 |
| **Decision rule** | **Choose gate_30** |
| **Practical significance** | **Undetermined** |

Both conditions of the decision rule are met for gate_30: it is better with 96.2% probability, and the expected loss of choosing it is 0.005 pp, far below the 0.1 pp tolerance. The expected loss of choosing gate_40 is over 100 times higher. However, the 95% HDI extends from −1.24 pp, which is well beyond the ROPE, to +0.06 pp, which is inside it. The data is therefore consistent both with a meaningful advantage for gate_30 and with a negligible one, so whether the difference *matters in practice* cannot yet be determined.

**Plot 3** shows the posterior of the difference, with the ROPE shaded and the HDI marked. Most of the distribution lies below zero, but a substantial part lies within the ROPE. **Plot 4** shows the same result as a relative lift. **Plot 5** compares the expected loss of each decision with the tolerance.

![plot_bayes_04_difference_posterior](plot_bayes_04_difference_posterior.png)

![plot_bayes_05_lift_posterior](plot_bayes_05_lift_posterior.png)

![plot_bayes_06_expected_loss](plot_bayes_06_expected_loss.png)

#### Comparison with the frequentist approach

| | Frequentist | Bayesian |
|---|---|---|
| Estimated difference | −0.59 pp | −0.59 pp |
| 95% interval | −1.24 to +0.06 pp (confidence interval) | −1.24 to +0.06 pp (HDI) |
| Evidence | p = 0.074 (two-sided) | P(gate_30 better) = 0.962 |
| Conclusion | Fail to reject the null hypothesis at α = 0.05 | Choose gate_30 |

The z-test (z = −1.78) and chi-squared test (χ² = 3.18) gave identical p-values, as expected, since the chi-squared statistic equals z². The estimates and intervals from the two approaches are numerically identical to two decimal places; **Plot 6** shows the same agreement for each group's retention rate. The conclusions differ, and it is important to be precise about why. The Bayesian probability of 0.962 is almost exactly 1 minus the *one-sided* p-value (0.963). It is the same evidence expressed in a different form, not stronger evidence. Requiring 95% probability for either version to be better is comparable to a two-sided test at α = 0.10, rather than 0.05, so the Bayesian rule as specified here is the more permissive of the two. Its justification is not that it extracts more from the data, but that it adds the expected-loss condition: it is willing to act on a probable difference because the cost of being wrong has been shown to be small.

![plot_bayes_07_ci_vs_hdi](plot_bayes_07_ci_vs_hdi.png)

#### Prior sensitivity and model checking

| Prior | Equivalent players | Difference (95% HDI) | P(gate_30 better) | Decision |
|---|---|---|---|---|
| Uniform Beta(1, 1) | 2 | −0.59 pp (−1.24, +0.06) | 0.962 | Choose gate_30 |
| Jeffreys Beta(0.5, 0.5) | 1 | −0.59 pp (−1.25, +0.05) | 0.963 | Choose gate_30 |
| Weakly informative Beta(9, 11) | 20 | −0.59 pp (−1.24, +0.05) | 0.963 | Choose gate_30 |
| Sceptical Beta(4,500, 5,500) | 10,000 | −0.49 pp (−1.07, +0.10) | 0.948 | No decision |

With around 45,000 players per group, the three reasonable priors give practically identical results: the data overwhelms the prior. Only the deliberately strong sceptical prior changes the outcome, reducing the probability just below the 95% threshold. **Plot 7** shows the posterior of the difference under each prior. The conclusion is therefore robust to any reasonable choice of prior, but it sits close enough to the decision threshold that a strongly sceptical stakeholder could legitimately ask for more evidence.

![plot_bayes_08_prior_sensitivity](plot_bayes_08_prior_sensitivity.png)

The posterior predictive check found that the variation in retention between batches of players was consistent with the model for both groups (posterior predictive p-values of 0.87 and 0.72, where values close to 0 or 1 would indicate a poor fit). The PyMC model converged (R-hat = 0.9999) and reproduced the exact result to within simulation error: a mean difference of −0.588 pp against −0.590 pp, and P(gate_40 better) of 0.0385 against 0.0377.

#### Secondary metric: 7-day retention

7-day retention points in the same direction, more strongly. gate_30 is better with 99.9% probability, with a difference of −0.82 pp (95% HDI −1.34 to −0.31 pp), equivalent to a relative reduction of 4.3% for gate_40. The frequentist test is also significant (z = −3.16, p = 0.0016). The decision rule chooses gate_30, but practical significance remains undetermined: the HDI is entirely below zero, yet its upper end lies inside the ROPE, so a negligible effect cannot be ruled out. **Plot 8** compares the two retention metrics.

![plot_bayes_10_retention7_difference](plot_bayes_10_retention7_difference.png)

#### Secondary metric: game rounds

Excluding the single outlier reduced the gate_30 mean from 52.46 to 51.34 rounds per player, a shift of 1.1 rounds. That is far larger than the difference being tested, which demonstrates how a single extreme value can distort a comparison of means. After exclusion, the two groups are almost indistinguishable:

| Measure | Bayesian bootstrap | Negative binomial (PyMC) |
|---|---|---|
| Difference in mean rounds (gate_40 − gate_30) | −0.04 | −0.04 |
| 95% HDI | −1.35 to +1.34 | −1.01 to +0.92 |
| HDI width | 2.69 rounds | 1.92 rounds |
| P(gate_40 better) | 0.478 | 0.465 |

Using the bootstrap, the entire 95% HDI lies within the ROPE of ±2 rounds (P = 0.996), so the two versions are **practically equivalent** in engagement. The Welch t-test agrees (p = 0.95). The medians tell a slightly different story: P(gate_40's median is lower) = 0.93, with a most likely difference of 1 round. A small difference in typical engagement is therefore plausible even though the averages are equivalent.

The two methods agree on the estimate, but **not on its uncertainty**. The negative binomial interval is 29% narrower than the bootstrap's. The posterior predictive check explains why: the model predicts a standard deviation of about 73 rounds against an observed 102–103, twice the observed proportion of players with zero rounds (9.8% against 4.3%), and too short a tail (a 99th percentile of 341 against 493). Because the uncertainty in an average depends on how spread out the data is, a model that underestimates the spread produces an over-confident interval. A simple calculation from the observed standard deviation gives a 95% interval of about ±1.34 rounds, which matches the bootstrap exactly and confirms that the bootstrap result is correct. The bootstrap was therefore retained as the primary result. **Plot 9** shows the over-confident negative binomial distribution against the bootstrap.

![plot_bayes_11_gamerounds_difference](plot_bayes_11_gamerounds_difference.png)

#### Sequential monitoring and the peeking problem

The normal approximation used for this analysis was confirmed to be accurate (P(gate_40 better) of 0.0372 against 0.0377 from the full Monte Carlo calculation). **Plot 10** shows how the probability that gate_30 is better changes as players arrive, in 21 simulated arrival orders. Every order finishes at the same value, because the final data is identical, but the paths are very different. If the experiment had been stopped as soon as the decision rule was met, the median stopping point for 1-day retention would have been just 7,000 of the 90,189 players. In 4 of the 21 orders, an interim look would at some point have declared **gate_40** the winner: the opposite of the conclusion supported by the full data. For 7-day retention, where the effect is stronger, the rule was never reversed, but the median stopping point was still 20,000 players.

![plot_bayes_12_sequential_monitoring](plot_bayes_12_sequential_monitoring.png)

The A/A simulation quantifies the risk. With no true difference between the groups:

| Number of looks | Agreed rule (probability + loss) | Practical superiority rule |
|---|---|---|
| 1 | 9.6% | 0.1% |
| 2 | 15.4% | 0.7% |
| 4 | 22.1% | 2.1% |
| 5 | 25.1% | 2.9% |
| 10 | 33.7% | 6.1% |
| 20 | 42.0% | 10.8% |

Analysed once at the end, the agreed rule declares a false winner in about 10% of experiments, consistent with its equivalence to α = 0.10. Checking 20 times and stopping at the first "win" raises this to 42%. The expected-loss condition gave no protection at all: a probability-only rule produced identical rates, because when there is no real difference the posterior is centred near zero and the expected loss of either choice is small. Expected loss limits the *cost* of a wrong decision, not the *frequency* of wrong decisions. The practical superiority rule is far more robust, at 0.1% with one look and 10.8% with 20, because random noise rarely produces a confident difference larger than the ROPE. Applied to the real data, however, it declares **no winner** for either retention metric: the probability that gate_30 is better by more than 0.5 pp is 0.61 for 1-day and 0.89 for 7-day retention. **Plot 11** compares the two rules.

![plot_bayes_13_peeking_simulation](plot_bayes_13_peeking_simulation.png)

### Conclusions:

#### Gate position decision

The evidence consistently favours keeping the first gate at level 30. gate_30 is probably better for 1-day retention (96% probability) and very probably better for 7-day retention (99.9% probability), and the expected cost of choosing it, if it is in fact the worse option, is negligible. Moving the first gate to level 40 offers no compensating benefit in engagement, since mean game rounds are practically equivalent. The decision to keep the first gate at level 30 is therefore low-risk.

What the evidence does **not** establish is that the advantage is large enough to matter commercially. For both retention metrics, the plausible range of the difference includes values inside the ±0.5 pp equivalence band, and the stricter practical superiority rule declares no winner. The accurate summary for a decision-maker is: *gate_30 is probably better, choosing it carries very little risk, but the size of its advantage is uncertain and may be small.* Distinguishing between "probably better" and "meaningfully better" is one of the most valuable things the Bayesian framework makes explicit.

#### Interpreting the result for the game

The scope of the conclusion needs care. The experiment compared two positions for the first gate, not having a gate against having none, so the results say nothing about whether gates themselves help or harm retention. They indicate only that, of the two positions tested, the earlier one is associated with slightly higher retention.

A plausible explanation is consistent with the stated purpose of the gates: an earlier enforced break may interrupt play before players tire of the game, and give them a reason to return later. Under gate_40, players can play ten more levels without interruption, which may bring forward the point at which some lose interest. This explanation is a hypothesis rather than a finding. The dataset records only the version each player was assigned to; it does not record whether a player reached the gate, how long they spent at it, or which unlocking route they used, whether waiting, paying, collecting keys or asking friends. The analysis therefore cannot show *why* gate_30 performs better, or how the gate position affects purchases.

The size of the measured effect should also be read in context. The median player played only 16 or 17 game rounds in their first 14 days, and reaching level 30 requires at least around 30 rounds, so more than half of the players in each group are unlikely to have reached either gate position during the period measured. For those players, the two versions of the game would have been effectively identical. The differences reported here are averaged across all players, and the effect among players who actually reached level 30 or beyond is likely to be larger. This dilution is one reason the overall difference is small.

#### Bayesian and frequentist results

The two approaches produced the same estimate and the same interval; they differed only in the threshold applied to the evidence. The frequentist conclusion of "not significant" is sometimes misread as "no effect", and the Bayesian "choose gate_30" can be misread as stronger evidence. Neither reading is correct. The Bayesian framing is more useful here because it supports a decision directly, through the probability of being better and the expected loss, but its decision rule is more permissive than a conventional 5% significance test, and this should be acknowledged openly whenever results from the two approaches are compared.

#### Model validation

Three findings show why model checking is an essential part of the analysis rather than an optional extra. First, the prior made no material difference at this sample size, so the result does not depend on a subjective assumption. Second, the retention model was supported by its posterior predictive check and independently reproduced with MCMC. Third, the negative binomial model for game rounds estimated the mean correctly but understated its uncertainty by around 29%. Had it been used without checking, it would have presented the engagement result with unjustified confidence. A model can produce the right answer to one question and a misleading answer to the next; the remedy is to check its fit against the data and, where possible, compare it with an assumption-free method.

#### Monitoring and stopping

A Bayesian posterior remains a valid summary of the evidence however often it is examined. However, a *decision rule* applied repeatedly declares false winners far more often than when applied once: in this simulation, about four times as often with 20 looks. This contradicts a common claim that Bayesian tests are immune to "peeking". The monitoring paths also showed that, in a minority of arrival orders, an early stop would have chosen the wrong version. Requiring practical rather than merely probable superiority greatly reduces this risk, at the cost of needing more data to confirm genuine small effects.

#### Broader observations

The project demonstrates that a Bayesian A/B test is more than a change of formula. Its value comes from asking decision-focused questions (how likely, how costly and how large), from checking that the model's assumptions hold, from being clear about what the experiment can and cannot explain, and from being explicit about the trade-off between acting quickly and acting reliably. Applied with that discipline, it produces conclusions that are both statistically defensible and directly usable by the people who must make the decision.

### Best practices:

The following practices summarise the lessons from this project and apply to any Bayesian A/B test:
- **Define the decision rule before the experiment.** Agree the primary metric, the probability threshold, the expected-loss tolerance and the ROPE in advance. Choosing them after seeing the data undermines the result.
- **Separate probable from meaningful.** Report the probability of being better *and* whether the difference is confidently outside the ROPE. A highly probable but trivially small difference may not justify a change.
- **Be precise about what was compared.** State exactly what differed between the versions, and limit conclusions to that comparison. Here, the test compared gate positions, not the presence of a gate.
- **Choose the sample size or duration in advance, and limit interim looks.** If monitoring is required, plan the number of looks in advance and use a stricter rule, such as practical superiority, for early stopping.
- **Do not rely on expected loss to control false positives.** It bounds the cost of a wrong decision, not how often wrong decisions are made.
- **Check the sample ratio before analysing outcomes.** An unexpected imbalance between groups can indicate an assignment fault that invalidates the comparison.
- **Test sensitivity to the prior.** Show that reasonable alternative priors lead to the same conclusion; where they do not, report this openly.
- **Validate the model against the data.** Use posterior predictive checks, and compare parametric models with an assumption-free method such as the Bayesian bootstrap, especially for skewed data.
- **Check MCMC convergence.** Confirm that R-hat is below 1.01 before relying on any sampling-based result.
- **Handle outliers transparently.** Report their effect, and exclude them only from analyses they would distort.
- **Communicate results honestly.** When comparing with frequentist results, explain that the Bayesian probability reflects the same evidence, and state the threshold applied.

### Next steps:

The primary recommendations would include:
- **Keep the first gate at level 30.** It is the lower-risk option on both retention metrics, and moving the gate offers no measurable engagement benefit. If the commercial value of a 0.5 pp change in retention is material, the size of the advantage could be confirmed with a further experiment designed to measure it precisely.
- **Investigate the sample ratio mismatch.** The imbalance between groups is unlikely to have arisen by chance and should be explained, for example by a fault in assignment or data recording, before the result is used as the basis for wider decisions.
- **Record how players interact with the gate.** Capturing whether each player reached the gate, how long they spent there and which unlocking route they used (waiting, paying, collecting keys or asking friends) would allow the effect to be measured among the players actually exposed to it, and would help to explain *why* gate position affects retention.
- **Measure the outcomes that matter commercially.** Retention and game rounds are leading indicators. Because gates also support monetisation, in-app purchases and revenue per player should be analysed alongside retention, since a gate position could affect retention and revenue in different directions.
- **Plan future tests using the expected precision.** For a Bayesian test, the equivalent of a power calculation is to determine, before the experiment, the sample size needed for the HDI to be narrow enough to fall confidently inside or outside the ROPE.
- **Explore segment-level effects with a hierarchical model.** The effect of the gate may differ by player type, region or device. A hierarchical Bayesian model would estimate segment-level effects while sharing information between segments, which avoids over-interpreting noisy results from small groups.
- **Extend to multi-variant and adaptive designs.** Comparing several gate positions at once, or using an adaptive approach such as Thompson sampling to direct more players to better-performing versions during the experiment, would build on the framework developed here.

### Python code:

You can view the full Python script used for the analysis here:
[View the Python Script](/Bayesian AB Test_v5.py)
