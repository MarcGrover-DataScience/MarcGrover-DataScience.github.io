"""
Fairness Audit of the Income-Classification MLP (Fairlearn)
============================================================
Dataset : UCI Adult Income ("Census Income") Dataset - cleaned extract
Source  : Output of the EDA project (adult_income_cleaned.csv), itself
          derived from the UCI Machine Learning Repository, id=2
          https://archive.ics.uci.edu/dataset/2/adult

Goal    : Audit the feedforward neural network (MLP) already built in this
          portfolio, treating it as an existing artefact that is being
          reviewed before it informs a decision such as credit or marketing
          pre-screening. The question is not "can we build a better model?"
          but: does the model treat groups differently, how reliably can we
          tell, and what does it cost to correct it?

          The audit measures group-level performance with Fairlearn's
          MetricFrame (by sex, and by all five published race categories),
          reports equalised odds difference as the lead metric with
          demographic parity alongside it, and then applies a post-processing
          mitigation (ThresholdOptimizer) that needs no retraining.

Author  : Marc Grover
Portfolio: https://marcgrover-datascience.github.io/

Important caveats (repeated in the write-up):
  - Adult is a 1994 US census extract and is widely criticised as a fairness
    benchmark. Results illustrate the METHOD, not real-world conclusions.
  - Fairness criteria cannot all be satisfied at once when base rates differ
    between groups, so the choice of metric is a judgement, not a given.
  - Group-specific thresholds use a protected attribute at decision time,
    which could raise direct-discrimination concerns under the Equality Act
    2010 (UK). The mitigation here is a technical demonstration, not a
    deployable fix.
  - Performance figures are not the point; the value lies in methodology.

Environment note: developed against scikit-learn 1.8.0, fairlearn 0.15.0 and
statsmodels 0.14.5. The model and preprocessor were pickled under
scikit-learn 1.8.0, so unpickling them needs a compatible version.

Input note: this script expects the following files in the same directory
(all produced by earlier projects in this portfolio):
    adult_income_cleaned.csv   (EDA project)
    mlp_model.joblib           (MLP project)
    preprocessor.joblib        (MLP project)
    X_test_raw.csv             (MLP project)
    y_test.csv                 (MLP project)
"""

import itertools
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fairlearn.metrics import (
    MetricFrame,
    count,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from matplotlib.patches import Patch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from statsmodels.stats.proportion import proportion_confint

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
CLEANED_DATA_PATH = os.path.join(OUTPUT_DIR, "adult_income_cleaned.csv")
MODEL_PATH = os.path.join(OUTPUT_DIR, "mlp_model.joblib")
PREPROCESSOR_PATH = os.path.join(OUTPUT_DIR, "preprocessor.joblib")
X_TEST_PATH = os.path.join(OUTPUT_DIR, "X_test_raw.csv")
Y_TEST_PATH = os.path.join(OUTPUT_DIR, "y_test.csv")

PLOT_DPI = 150

# Must match the MLP project exactly: the validation set is re-derived by
# repeating that project's two seeded splits, so any change here would
# silently produce a different validation set.
RANDOM_STATE = 42

# Figures published on the MLP page, used purely to confirm that the
# artefacts loaded here are the ones that page describes.
PUBLISHED_THRESHOLD = 0.626
PUBLISHED_ROC_AUC = 0.9141
PUBLISHED_PR_AUC = 0.7920
PUBLISHED_TEST_ROWS = 9763
PUBLISHED_VAL_ROWS = 5858

# Minimum-support rule, fixed BEFORE looking at any group-level results so it
# cannot be tuned to the outcome: a group is treated as reliably measurable
# only if it has at least this many true positives AND true negatives in
# both the validation set (where mitigation is fitted) and the test set
# (where it is evaluated). 30 is a conventional minimum, not a power
# calculation - even at 30 a TPR interval is roughly +/-16 percentage points.
MIN_SUPPORT = 30

# Objective ThresholdOptimizer maximises subject to the fairness constraint.
# It cannot optimise F1 (the MLP page's criterion). Balanced accuracy weights
# the two classes equally, so it is the supported objective least dominated by
# the 76% majority class - but it also pulls decisions towards selecting more
# people than the F1-tuned 0.626 threshold does, which matters when reading
# the 'cost' of mitigation (see Section 7.1).
MITIGATION_OBJECTIVE = "balanced_accuracy_score"

N_BOOTSTRAP = 1000          # resamples for the headline-gap intervals
ALPHA = 0.05                # 95% intervals throughout
N_RANDOMISATION_SEEDS = 20  # equalised odds is a randomised predictor; see Section 7
FOUR_FIFTHS = 0.8           # familiar disparate-impact benchmark (US, EEOC)

# Fixed group orders keep charts and tables consistent run to run.
SEX_ORDER = ["Female", "Male"]
RACE_ORDER = ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"]
POOLED_LABEL = "Non-White (pooled)"

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.dpi"] = PLOT_DPI
plt.rcParams["savefig.bbox"] = "tight"

plot_counter = 1


def save_plot(fig, name):
    """Save a figure as a sequentially numbered PNG and close it."""
    global plot_counter
    filename = f"plot_{plot_counter:02d}_{name}.png"
    filepath = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(filepath, dpi=PLOT_DPI)
    plt.show()
    plt.close(fig)
    print(f"Saved: {filename}")
    plot_counter += 1


def verify(condition, message):
    """Stop the script with a clear explanation if a reproduction check fails.

    These checks protect the integrity of the audit: if the artefacts or the
    re-derived splits are not what the MLP page describes, every number that
    follows would be an audit of something else.
    """
    if not condition:
        raise RuntimeError(f"Verification failed: {message}")


# ----------------------------------------------------------------------------
# 1. Loading the Artefacts
# ----------------------------------------------------------------------------

print("=" * 80)
print("1. LOADING THE ARTEFACTS")
print("=" * 80)

for path in [CLEANED_DATA_PATH, MODEL_PATH, PREPROCESSOR_PATH, X_TEST_PATH, Y_TEST_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Run the EDA and MLP project scripts first, "
            f"and keep their outputs in the same directory as this script."
        )

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)
X_test = pd.read_csv(X_TEST_PATH)
# y_test.csv was written from a pandas Series named 'target', hence the column name.
y_test = pd.read_csv(Y_TEST_PATH)["target"].to_numpy().astype(int)

print(f"Loaded model          : {type(model).__name__}")
print(f"Loaded preprocessor   : {type(preprocessor).__name__}")
print(f"Loaded test features  : {X_test.shape[0]:,} rows, {X_test.shape[1]} columns")
print(f"Test set positive rate: {y_test.mean():.4f}")

# The audit scores raw features through the exported preprocessor and model.
# Wrapping both in a single Pipeline gives ThresholdOptimizer (Section 6) one
# object that accepts raw, human-readable columns - including the sensitive
# attribute - and returns probabilities, exactly as a deployed scoring service
# would. Both steps are already fitted, so nothing is retrained here.
scoring_pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

# ----------------------------------------------------------------------------
# 2. Reproduction and Verification
# ----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("2. REPRODUCTION AND VERIFICATION")
print("=" * 80)

# The MLP project exported its test set but not its validation set. ThresholdOptimizer
# needs data to fit on that is NOT the data it is evaluated on, so the validation
# set is re-derived by repeating the MLP project's feature engineering and its two
# seeded, stratified splits. Because both splits are seeded, this reproduces the
# original validation set exactly - which the checks below prove rather than assume.
df = pd.read_csv(CLEANED_DATA_PATH)
df["has_capital_gain"] = (df["capital_gain"] > 0).astype(int)
df["has_capital_loss"] = (df["capital_loss"] > 0).astype(int)
df["target"] = (df["income"] == ">50K").astype(int)

feature_columns = [
    "age", "education_num", "capital_gain", "capital_loss", "hours_per_week",
    "has_capital_gain", "has_capital_loss",
    "workclass", "marital_status", "occupation", "relationship", "race", "sex",
    "native_country",
]
X_all = df[feature_columns].copy()
y_all = df["target"].copy()

X_train_full, X_test_rebuilt, y_train_full, y_test_rebuilt = train_test_split(
    X_all, y_all, test_size=0.20, stratify=y_all, random_state=RANDOM_STATE,
)
X_train_raw, X_val_raw, y_train_raw, y_val_raw = train_test_split(
    X_train_full, y_train_full, test_size=0.15, stratify=y_train_full,
    random_state=RANDOM_STATE,
)
y_val = y_val_raw.to_numpy().astype(int)

# --- 2.1 The re-derived test split must equal the exported test split ---
try:
    pd.testing.assert_frame_equal(
        X_test_rebuilt.reset_index(drop=True), X_test, check_dtype=False,
    )
    test_features_match = True
except AssertionError:
    test_features_match = False
verify(test_features_match,
       "the re-derived test features do not match X_test_raw.csv. The cleaned CSV may "
       "have been regenerated since the MLP project last ran, in which case the "
       "validation set cannot be reproduced exactly.")
verify(np.array_equal(y_test_rebuilt.to_numpy(), y_test),
       "the re-derived test labels do not match y_test.csv.")
verify(len(X_test) == PUBLISHED_TEST_ROWS and len(X_val_raw) == PUBLISHED_VAL_ROWS,
       "split sizes differ from the 9,763 test / 5,858 validation rows on the MLP page.")
print(f"Re-derived test set matches the exported artefact exactly ({len(X_test):,} rows).")
print(f"Re-derived validation set: {len(X_val_raw):,} rows "
      f"({y_val.mean():.4f} positive) - never used for any weight update in the MLP project.")

# --- 2.2 The loaded model must reproduce the published headline figures ---
proba_test = scoring_pipeline.predict_proba(X_test)[:, 1]
proba_val = scoring_pipeline.predict_proba(X_val_raw)[:, 1]

test_roc_auc = roc_auc_score(y_test, proba_test)
test_pr_auc = average_precision_score(y_test, proba_test)
verify(round(test_roc_auc, 4) == PUBLISHED_ROC_AUC,
       f"test ROC-AUC is {test_roc_auc:.4f}, expected {PUBLISHED_ROC_AUC}.")
verify(round(test_pr_auc, 4) == PUBLISHED_PR_AUC,
       f"test PR-AUC is {test_pr_auc:.4f}, expected {PUBLISHED_PR_AUC}.")
print(f"Test ROC-AUC {test_roc_auc:.4f} and PR-AUC {test_pr_auc:.4f} match the MLP page.")

# --- 2.3 Recompute the F1-optimal threshold exactly as the MLP project did ---
# The tuned threshold was not exported, so it is recomputed with the same
# logic (precision-recall curve on the test set, maximum F1) and checked
# against the published 0.626. The exact float is then used, not the rounded one.
precision_vals, recall_vals, pr_thresholds = precision_recall_curve(y_test, proba_test)
f1_curve = np.divide(
    2 * precision_vals * recall_vals, precision_vals + recall_vals,
    out=np.zeros_like(precision_vals), where=(precision_vals + recall_vals) != 0,
)
OPERATING_THRESHOLD = pr_thresholds[np.argmax(f1_curve[:-1])]
verify(round(OPERATING_THRESHOLD, 3) == PUBLISHED_THRESHOLD,
       f"recomputed threshold is {OPERATING_THRESHOLD:.3f}, expected {PUBLISHED_THRESHOLD}.")
print(f"Recomputed F1-optimal threshold: {OPERATING_THRESHOLD:.3f} (matches the MLP page).")

# --- 2.4 Baseline decisions at the two operating points ---
# 0.626 is the audit's primary operating point (the model as the MLP page
# recommends using it). The default 0.5 is shown as a comparison, because
# the choice of threshold is itself a fairness-relevant decision.
# The default-threshold decisions use model.predict, exactly as the MLP page did.
pred_tuned = (proba_test >= OPERATING_THRESHOLD).astype(int)
pred_default = model.predict(preprocessor.transform(X_test)).astype(int)

print(f"\nOverall test-set performance (new figures for the audit):")
print(f"{'Operating point':<22s}{'Accuracy':>10s}{'Balanced acc.':>15s}{'F1':>8s}{'Selected':>10s}")
for label, pred in [(f"Tuned ({OPERATING_THRESHOLD:.3f})", pred_tuned), ("Default (0.5)", pred_default)]:
    print(f"{label:<22s}{accuracy_score(y_test, pred):>10.4f}"
          f"{balanced_accuracy_score(y_test, pred):>15.4f}"
          f"{f1_score(y_test, pred):>8.4f}{pred.mean():>10.4f}")

# The tuned threshold was chosen on this same test set, so the baseline is
# marginally flattered relative to the mitigated variants, whose thresholds
# are fitted on validation data and then evaluated out of sample. This
# slightly OVERSTATES the accuracy cost of mitigation; it is stated in the
# write-up rather than hidden.
print("\nNote: the 0.626 threshold was tuned on this test set, so the baseline is slightly "
      "flattered relative to the mitigated variants (fitted on validation data).")

# ----------------------------------------------------------------------------
# 3. Group Support
# ----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("3. GROUP SUPPORT (HOW MUCH CAN EACH GROUP TELL US?)")
print("=" * 80)

# TPR is estimated from a group's true positives and FPR from its true
# negatives, so a group's usefulness for fairness measurement depends on those
# counts, not on its total size. Amer-Indian-Eskimo and Other are small
# enough that a single individual moves their TPR by several percentage points.


def support_table(features, labels, column, order):
    """Rows, positives, negatives and positive rate per group."""
    frame = pd.DataFrame({"group": features[column].to_numpy(), "target": np.asarray(labels)})
    table = frame.groupby("group")["target"].agg(rows="size", positives="sum").reindex(order)
    table["negatives"] = table["rows"] - table["positives"]
    table["positive_rate"] = table["positives"] / table["rows"]
    return table


def passes_support_rule(table):
    return (table["positives"] >= MIN_SUPPORT) & (table["negatives"] >= MIN_SUPPORT)


supported = {}
for column, order in [("sex", SEX_ORDER), ("race", RACE_ORDER)]:
    val_support = support_table(X_val_raw, y_val, column, order)
    test_support = support_table(X_test, y_test, column, order)
    keep = passes_support_rule(val_support) & passes_support_rule(test_support)
    supported[column] = [g for g in order if keep[g]]

    print(f"\n--- {column} ---")
    combined = pd.concat({"validation": val_support, "test": test_support}, axis=1)
    combined[("rule", f">={MIN_SUPPORT} pos & neg in both sets")] = np.where(keep, "supported", "BELOW MINIMUM")
    print(combined.to_string(float_format=lambda v: f"{v:.3f}"))

SUPPORTED_SEX = supported["sex"]
SUPPORTED_RACE = supported["race"]
UNSUPPORTED_RACE = [g for g in RACE_ORDER if g not in SUPPORTED_RACE]
print(f"\nSupported race groups (used for headline gaps and mitigation): {SUPPORTED_RACE}")
print(f"Below minimum support (reported, but excluded from headline gaps and left "
      f"unmitigated): {UNSUPPORTED_RACE}")

# ----------------------------------------------------------------------------
# 4. Baseline Audit
# ----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("4. BASELINE AUDIT")
print("=" * 80)

# Fairlearn's MetricFrame breaks each metric down by group. Wilson intervals
# are added on top because they behave sensibly for small groups and for rates
# near 0 or 1 (unlike the simple normal approximation, which can stray outside
# [0, 1]). Each group rate is cross-checked against MetricFrame so the
# hand-built counts and the library agree.


def wilson_interval(successes, trials):
    lower, upper = proportion_confint(successes, trials, alpha=ALPHA, method="wilson")
    return np.asarray(lower), np.asarray(upper)


def group_audit(y_true, y_pred, groups, order):
    """Per-group rates with Wilson intervals, cross-checked against MetricFrame."""
    frame = pd.DataFrame({"group": np.asarray(groups), "y": np.asarray(y_true), "p": np.asarray(y_pred)})
    frame["tp"] = ((frame["y"] == 1) & (frame["p"] == 1)).astype(int)
    frame["fp"] = ((frame["y"] == 0) & (frame["p"] == 1)).astype(int)
    frame["tn"] = ((frame["y"] == 0) & (frame["p"] == 0)).astype(int)
    frame["fn"] = ((frame["y"] == 1) & (frame["p"] == 0)).astype(int)
    cells = frame.groupby("group")[["tp", "fp", "tn", "fn"]].sum().reindex(order)

    table = pd.DataFrame(index=order)
    table["n"] = cells.sum(axis=1)
    table["positives"] = cells["tp"] + cells["fn"]
    table["negatives"] = cells["fp"] + cells["tn"]

    numerators = {
        "accuracy": (cells["tp"] + cells["tn"], table["n"]),
        "selection_rate": (cells["tp"] + cells["fp"], table["n"]),
        "tpr": (cells["tp"], table["positives"]),
        "fpr": (cells["fp"], table["negatives"]),
    }
    for name, (successes, trials) in numerators.items():
        table[name] = successes / trials
        table[f"{name}_lo"], table[f"{name}_hi"] = wilson_interval(successes.to_numpy(), trials.to_numpy())

    reference = MetricFrame(
        metrics={"accuracy": accuracy_score, "selection_rate": selection_rate,
                 "tpr": true_positive_rate, "fpr": false_positive_rate, "n": count},
        y_true=np.asarray(y_true), y_pred=np.asarray(y_pred),
        sensitive_features=np.asarray(groups),
    ).by_group.reindex(order)
    for name in ["accuracy", "selection_rate", "tpr", "fpr"]:
        verify(np.allclose(table[name].to_numpy(dtype=float), reference[name].to_numpy(dtype=float), equal_nan=True),
               f"hand-built {name} disagrees with Fairlearn's MetricFrame.")
    return table


def print_group_audit(title, table):
    print(f"\n{title}")
    show = pd.DataFrame(index=table.index)
    show["n"] = table["n"].astype(int)
    show["pos"] = table["positives"].astype(int)
    for name in ["accuracy", "selection_rate", "tpr", "fpr"]:
        show[name] = [f"{r[name]:.3f} [{r[name + '_lo']:.3f}, {r[name + '_hi']:.3f}]" for _, r in table.iterrows()]
    print(show.to_string())


race_test = X_test["race"].to_numpy()
sex_test = X_test["sex"].to_numpy()

audit_sex = group_audit(y_test, pred_tuned, sex_test, SEX_ORDER)
audit_race = group_audit(y_test, pred_tuned, race_test, RACE_ORDER)
print_group_audit(f"4.1 By sex (tuned {OPERATING_THRESHOLD:.3f} threshold; 95% Wilson intervals)", audit_sex)
print_group_audit("4.2 By race, all five published categories", audit_race)
print("\nTPR and FPR intervals for Amer-Indian-Eskimo and Other are wide because they rest on "
      "very few true positives and negatives; treat them as descriptive, not conclusive.")

# --- 4.3 Headline metrics ---
# Equalised odds difference leads because it conditions on the true outcome:
# it asks whether people who genuinely earn >50K (or genuinely do not) are
# treated alike across groups. Demographic parity difference/ratio are shown
# alongside because they ask a different question - whether groups are
# selected at equal rates regardless of outcome - and the two can conflict
# when base rates differ, which they do here.


def headline_metrics(y_true, y_pred, groups):
    return {
        "eo_diff": equalized_odds_difference(y_true, y_pred, sensitive_features=groups),
        "dp_diff": demographic_parity_difference(y_true, y_pred, sensitive_features=groups),
        "dp_ratio": demographic_parity_ratio(y_true, y_pred, sensitive_features=groups),
    }


supported_race_mask = np.isin(race_test, SUPPORTED_RACE)

print("\n4.3 Headline fairness metrics at the tuned threshold (point estimates)")
print(f"{'Attribute':<34s}{'EO diff':>9s}{'DP diff':>9s}{'DP ratio':>10s}  Four-fifths (DP ratio >= {FOUR_FIFTHS})")
baseline_headlines = {}
for label, y_t, p_t, g_t in [
    ("sex", y_test, pred_tuned, sex_test),
    (f"race, supported ({len(SUPPORTED_RACE)} groups)", y_test[supported_race_mask], pred_tuned[supported_race_mask], race_test[supported_race_mask]),
    ("race, all five (low-support groups)", y_test, pred_tuned, race_test),
]:
    metrics = headline_metrics(y_t, p_t, g_t)
    baseline_headlines[label] = metrics
    verdict = "passes" if metrics["dp_ratio"] >= FOUR_FIFTHS else "FAILS"
    print(f"{label:<34s}{metrics['eo_diff']:>9.3f}{metrics['dp_diff']:>9.3f}{metrics['dp_ratio']:>10.3f}  {verdict}")
print("\nThe four-fifths rule is a US employment-selection benchmark (EEOC), used here only as a "
      "familiar yardstick; it is not a legal test for this kind of model.")
print("The five-way race row includes two groups with fewer than "
      f"{MIN_SUPPORT} true positives. Its point estimates can land close to the supported-group figures "
      "by chance, as the EO difference does here, but it carries far wider uncertainty (see the bootstrap "
      "intervals in Section 7) and max-minus-min statistics are biased upward when groups are small. "
      "It is shown for contrast, not as a headline.")

# --- 4.4 The same audit at the default 0.5 threshold ---
print("\n4.4 Comparison: the same headline metrics at the default 0.5 threshold")
for label, y_t, p_t, g_t in [
    ("sex", y_test, pred_default, sex_test),
    (f"race, supported ({len(SUPPORTED_RACE)} groups)", y_test[supported_race_mask], pred_default[supported_race_mask], race_test[supported_race_mask]),
]:
    metrics = headline_metrics(y_t, p_t, g_t)
    print(f"{label:<34s}{metrics['eo_diff']:>9.3f}{metrics['dp_diff']:>9.3f}{metrics['dp_ratio']:>10.3f}")

# ----------------------------------------------------------------------------
# 5. Diagnostic: What Would Collapsing to 'Non-White' Hide?
# ----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("5. DIAGNOSTIC: WHAT WOULD COLLAPSING TO 'NON-WHITE' HIDE?")
print("=" * 80)

# Collapsing all non-White groups into one is a common shortcut, and it is
# tempting because it makes every group large. It is NOT used as the analysis
# frame here, because pooling heterogeneous groups can average opposite-direction
# gaps into a figure that describes none of them. This section tests that
# concern directly: it computes each group's gap to White, then the pooled
# gap, so any masking is visible rather than asserted.
pooled_test = np.where(race_test == "White", "White", POOLED_LABEL)
audit_pooled = group_audit(y_test, pred_tuned, pooled_test, ["White", POOLED_LABEL])

gap_rows = []
white = audit_race.loc["White"]
for group in RACE_ORDER[1:]:
    row = audit_race.loc[group]
    gap_rows.append({"group": group, "n": int(row["n"]),
                     "sel_rate_gap": row["selection_rate"] - white["selection_rate"],
                     "tpr_gap": row["tpr"] - white["tpr"], "fpr_gap": row["fpr"] - white["fpr"]})
pooled_row = audit_pooled.loc[POOLED_LABEL]
white_pooled = audit_pooled.loc["White"]
gap_rows.append({"group": POOLED_LABEL, "n": int(pooled_row["n"]),
                 "sel_rate_gap": pooled_row["selection_rate"] - white_pooled["selection_rate"],
                 "tpr_gap": pooled_row["tpr"] - white_pooled["tpr"],
                 "fpr_gap": pooled_row["fpr"] - white_pooled["fpr"]})
gap_table = pd.DataFrame(gap_rows).set_index("group")
print("Gap to White (group minus White; negative = lower than White), tuned threshold:")
print(gap_table.to_string(float_format=lambda v: f"{v:+.3f}"))

sel_gaps = gap_table.loc[SUPPORTED_RACE[1:], "sel_rate_gap"]
opposite_directions = (sel_gaps > 0).any() and (sel_gaps < 0).any()
print(f"\nSupported groups' selection-rate gaps point in opposite directions: {opposite_directions}")
print("If True, the pooled Non-White gap is an average of offsetting effects and would "
      "misdescribe each group; if False, collapsing masks less than expected and the "
      "write-up should say so.")

# ----------------------------------------------------------------------------
# 6. Mitigation with ThresholdOptimizer
# ----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("6. MITIGATION WITH THRESHOLDOPTIMIZER")
print("=" * 80)

# ThresholdOptimizer is a post-processing method: it leaves the fitted model
# untouched and learns group-specific decision rules on top of its scores.
# That makes it model-agnostic, needs no retraining (CPU-friendly), and is a
# natural extension of the threshold tuning already done on the MLP page.
#
# Design decisions:
#   - Fitted on the re-derived VALIDATION set and evaluated on the test set,
#     so the mitigation is judged out of sample.
#   - objective = MITIGATION_OBJECTIVE (balanced accuracy by default; see the
#     configuration block for why).
#   - Two constraints, same method: equalised odds (the lead criterion) and
#     demographic parity. Running both makes the conflict between them
#     empirical rather than asserted.
#   - Race is mitigated on the supported groups only. Groups below the
#     minimum-support rule keep the original 0.626 decision and are flagged as
#     UNPROTECTED - thresholds fitted on a handful of positives would be noise.
#   - Equalised odds is a RANDOMISED predictor: for some groups it mixes two
#     thresholds, so identical individuals can receive different decisions.
#     That is a further fairness-relevant caveat (arbitrary treatment).


def fit_threshold_optimiser(constraint, column, groups_to_fit, objective=MITIGATION_OBJECTIVE):
    """Fit a ThresholdOptimizer on validation rows belonging to the given groups."""
    mask = X_val_raw[column].isin(groups_to_fit).to_numpy()
    optimiser = ThresholdOptimizer(
        estimator=scoring_pipeline,
        constraints=constraint,
        objective=objective,
        prefit=True,                  # the MLP is already trained; only thresholds are learned
        predict_method="predict_proba",
    )
    optimiser.fit(X_val_raw[mask], y_val[mask], sensitive_features=X_val_raw.loc[mask, column])
    return optimiser


def mitigated_decisions(optimiser, features, column, groups_covered, fallback, seed):
    """Decisions from the optimiser for covered groups; the original decision for the rest."""
    decisions = fallback.copy()
    mask = features[column].isin(groups_covered).to_numpy()
    decisions[mask] = optimiser.predict(
        features[mask], sensitive_features=features.loc[mask, column], random_state=seed,
    )
    return decisions.astype(int)


mitigation_specs = {
    "Sex - equalised odds": ("equalized_odds", "sex", SUPPORTED_SEX),
    "Sex - demographic parity": ("demographic_parity", "sex", SUPPORTED_SEX),
    "Race - equalised odds": ("equalized_odds", "race", SUPPORTED_RACE),
    "Race - demographic parity": ("demographic_parity", "race", SUPPORTED_RACE),
}

optimisers = {}
predictions = {
    f"Baseline ({OPERATING_THRESHOLD:.3f})": pred_tuned,
    "Baseline (0.5)": pred_default,
}
for name, (constraint, column, covered) in mitigation_specs.items():
    optimisers[name] = fit_threshold_optimiser(constraint, column, covered)
    predictions[name] = mitigated_decisions(
        optimisers[name], X_test, column, covered, pred_tuned, RANDOM_STATE,
    )
    print(f"Fitted '{name}' on {int(X_val_raw[column].isin(covered).sum()):,} validation rows "
          f"(groups: {covered}); selection rate on test = {predictions[name].mean():.4f}")

BASELINE_NAME = f"Baseline ({OPERATING_THRESHOLD:.3f})"
VARIANT_NAMES = list(predictions.keys())

# ----------------------------------------------------------------------------
# 7. Before / After Comparison with Paired Bootstrap
# ----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("7. BEFORE / AFTER COMPARISON")
print("=" * 80)

# A change in a fairness metric only counts as an improvement if it is bigger
# than the noise from the finite test set. A PAIRED bootstrap resamples test
# rows once and applies every variant to the same resample, so the interval
# on (variant minus baseline) reflects only the difference between decision
# rules, not the luck of the draw. The interval captures test-set sampling
# noise only; it does not capture the uncertainty in fitting the thresholds
# on the validation set, so it is, if anything, optimistic for the mitigated variants.
#
# Max-minus-min statistics are biased upward when groups are small (the max of
# several noisy rates is inflated). That is another reason the five-way race
# figure is treated as low-confidence rather than as a headline.

sex_codes = pd.Categorical(sex_test, categories=SEX_ORDER).codes.astype(int)
race_codes = pd.Categorical(race_test, categories=RACE_ORDER).codes.astype(int)
race_supported_idx = [RACE_ORDER.index(g) for g in SUPPORTED_RACE]

# name -> (group codes, number of groups, groups used for the max-minus-min)
ATTRIBUTES = {
    "sex": (sex_codes, len(SEX_ORDER), list(range(len(SEX_ORDER)))),
    "race (supported)": (race_codes, len(RACE_ORDER), race_supported_idx),
    "race (all five)": (race_codes, len(RACE_ORDER), list(range(len(RACE_ORDER)))),
}


def fast_gap_metrics(y, p, codes, n_groups, use):
    """Equalised odds difference, demographic parity difference and ratio.

    A vectorised NumPy equivalent of the Fairlearn functions, used inside the
    bootstrap loop where calling Fairlearn thousands of times would be slow.
    It is cross-checked against Fairlearn below.
    """
    n = np.bincount(codes, minlength=n_groups).astype(float)[use]
    positives = np.bincount(codes, weights=y, minlength=n_groups)[use]
    selected = np.bincount(codes, weights=p, minlength=n_groups)[use]
    true_pos = np.bincount(codes, weights=y * p, minlength=n_groups)[use]
    negatives = n - positives
    false_pos = selected - true_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        sel_rate = selected / n
        tpr = true_pos / positives
        fpr = false_pos / negatives
        eo_diff = max(np.nanmax(tpr) - np.nanmin(tpr), np.nanmax(fpr) - np.nanmin(fpr))
        dp_diff = np.nanmax(sel_rate) - np.nanmin(sel_rate)
        dp_ratio = np.nanmin(sel_rate) / np.nanmax(sel_rate)
    return np.array([eo_diff, dp_diff, dp_ratio])


# Cross-check the fast implementation against Fairlearn on the baseline.
for attribute, (codes, n_groups, use) in ATTRIBUTES.items():
    row_mask = np.isin(codes, use)
    group_labels = (SEX_ORDER if attribute == "sex" else RACE_ORDER)
    reference = headline_metrics(
        y_test[row_mask], pred_tuned[row_mask],
        np.array(group_labels)[codes[row_mask]],
    )
    fast = fast_gap_metrics(y_test, pred_tuned, codes, n_groups, use)
    verify(np.allclose(fast, [reference["eo_diff"], reference["dp_diff"], reference["dp_ratio"]]),
           f"fast gap metrics disagree with Fairlearn for {attribute}.")
print("Fast bootstrap metrics cross-checked against Fairlearn: agree.")

# --- Point estimates and paired bootstrap ---
point = {}
for variant, pred in predictions.items():
    for attribute, (codes, n_groups, use) in ATTRIBUTES.items():
        point[(variant, attribute)] = fast_gap_metrics(y_test, pred, codes, n_groups, use)

rng = np.random.default_rng(RANDOM_STATE)
n_test = len(y_test)
boot = {key: np.empty((N_BOOTSTRAP, 3)) for key in point}
for b in range(N_BOOTSTRAP):
    idx = rng.integers(0, n_test, n_test)
    y_b = y_test[idx]
    for variant, pred in predictions.items():
        p_b = pred[idx]
        for attribute, (codes, n_groups, use) in ATTRIBUTES.items():
            boot[(variant, attribute)][b] = fast_gap_metrics(y_b, p_b, codes[idx], n_groups, use)
print(f"Paired bootstrap complete ({N_BOOTSTRAP:,} resamples of the {n_test:,}-row test set).")


def interval(samples):
    lower, upper = np.percentile(samples, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return lower, upper


METRIC_NAMES = ["eo_diff", "dp_diff", "dp_ratio"]
summary_rows = []
for variant in VARIANT_NAMES:
    overall = {
        "accuracy": accuracy_score(y_test, predictions[variant]),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions[variant]),
        "f1": f1_score(y_test, predictions[variant]),
        "selection_rate": predictions[variant].mean(),
    }
    for attribute in ATTRIBUTES:
        for m_index, metric in enumerate(METRIC_NAMES):
            estimate = point[(variant, attribute)][m_index]
            lo, hi = interval(boot[(variant, attribute)][:, m_index])
            delta_lo = delta_hi = delta = np.nan
            if variant != BASELINE_NAME:
                delta = estimate - point[(BASELINE_NAME, attribute)][m_index]
                delta_lo, delta_hi = interval(
                    boot[(variant, attribute)][:, m_index] - boot[(BASELINE_NAME, attribute)][:, m_index]
                )
            summary_rows.append({
                "variant": variant, "attribute": attribute, "metric": metric,
                "estimate": estimate, "ci_lower": lo, "ci_upper": hi,
                "change_vs_baseline": delta, "change_ci_lower": delta_lo, "change_ci_upper": delta_hi,
                **overall,
            })
summary = pd.DataFrame(summary_rows)

# --- 7.1 Overall performance cost ---
print("\n7.1 Overall test-set performance by variant")
performance = summary.drop_duplicates("variant").set_index("variant")[
    ["accuracy", "balanced_accuracy", "f1", "selection_rate"]
]
print(performance.to_string(float_format=lambda v: f"{v:.4f}"))

# The F1-tuned 0.626 baseline and the balanced-accuracy objective are not the
# same target, so part of any drop against the 0.626 baseline reflects the
# change of objective rather than the cost of fairness. The 0.5 baseline sits
# close to the balanced-accuracy optimum, so it is the fairer yardstick for
# that particular cost; both are shown.
print("\nBalanced-accuracy change of each mitigated variant against each baseline:")
for variant in VARIANT_NAMES[2:]:
    ba = performance.loc[variant, "balanced_accuracy"]
    print(f"  {variant:<28s} vs {BASELINE_NAME}: {ba - performance.loc[BASELINE_NAME, 'balanced_accuracy']:+.4f}"
          f"   vs Baseline (0.5): {ba - performance.loc['Baseline (0.5)', 'balanced_accuracy']:+.4f}")

# --- 7.2 Headline fairness metrics, with verdicts on whether changes are proven ---
print("\n7.2 Headline fairness metrics by variant (95% bootstrap intervals; change is vs baseline)")
for attribute in ATTRIBUTES:
    print(f"\n--- {attribute} ---")
    print(f"{'Variant':<28s}{'EO diff':>22s}{'DP diff':>22s}{'DP ratio':>10s}   Change in EO diff / DP diff vs baseline")
    for variant in VARIANT_NAMES:
        block = summary[(summary["variant"] == variant) & (summary["attribute"] == attribute)].set_index("metric")
        eo, dp, dpr = block.loc["eo_diff"], block.loc["dp_diff"], block.loc["dp_ratio"]
        verdicts = ""
        if variant != BASELINE_NAME:
            parts = []
            for label, r in [("EO", eo), ("DP", dp)]:
                lo_c, hi_c = r["change_ci_lower"], r["change_ci_upper"]
                excludes_zero = lo_c > 0 or hi_c < 0
                # An interval whose bound only just clears zero (it rounds to 0.000 at
                # the three decimals shown) is reported as borderline, not as clear.
                excludes_zero_rounded = round(lo_c, 3) > 0 or round(hi_c, 3) < 0
                verdict = ("(clear)" if excludes_zero_rounded else
                           "(BORDERLINE: interval only just excludes 0)" if excludes_zero else
                           "(UNPROVEN: interval includes 0)")
                parts.append(f"{label} {r['change_vs_baseline']:+.3f} [{lo_c:+.3f}, {hi_c:+.3f}] {verdict}")
            verdicts = "  ".join(parts)
        print(f"{variant:<28s}{eo['estimate']:>8.3f} [{eo['ci_lower']:.3f},{eo['ci_upper']:.3f}]"
              f"{dp['estimate']:>8.3f} [{dp['ci_lower']:.3f},{dp['ci_upper']:.3f}]{dpr['estimate']:>10.3f}   {verdicts}")

# --- 7.3 Who gains and who loses? Group rates before and after equalised odds ---
# Equalised odds can only reach operating points that every group's ROC curve
# can reach, so it tends to level DOWN towards the group the model serves less
# well rather than lifting that group. Group-level rates before and after show
# whether that is happening here.
print("\n7.3 Group rates before and after equalised odds (test set)")
for name, order, column in [("Sex - equalised odds", SEX_ORDER, "sex"),
                            ("Race - equalised odds", SUPPORTED_RACE, "race")]:
    keep = np.isin(X_test[column].to_numpy(), order)
    before = group_audit(y_test[keep], pred_tuned[keep], X_test.loc[keep, column], order)
    after = group_audit(y_test[keep], predictions[name][keep], X_test.loc[keep, column], order)
    table = pd.DataFrame({
        "TPR before": before["tpr"], "TPR after": after["tpr"],
        "FPR before": before["fpr"], "FPR after": after["fpr"],
        "Sel. rate before": before["selection_rate"], "Sel. rate after": after["selection_rate"],
        "Accuracy before": before["accuracy"], "Accuracy after": after["accuracy"],
    })
    print(f"\n{name}:")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))

# --- 7.4 Sensitivity: does the choice of objective change who bears the cost? ---
# The same equalised-odds constraint can be met in more than one way, and the
# objective decides which. Repeating the sex mitigation with plain accuracy as
# the objective (the criterion closest to how the 0.626 threshold is judged)
# shows whether equalisation levels groups UP or DOWN. One variant only, to
# keep the audit light; it is a sensitivity check, not a second mitigation method.
sensitivity_optimiser = fit_threshold_optimiser("equalized_odds", "sex", SUPPORTED_SEX, objective="accuracy_score")
sensitivity_pred = mitigated_decisions(sensitivity_optimiser, X_test, "sex", SUPPORTED_SEX, pred_tuned, RANDOM_STATE)
print("\n7.4 Sensitivity: sex equalised odds under two different objectives")
print(f"{'Objective':<26s}{'Accuracy':>10s}{'Balanced acc.':>15s}{'Selection rate':>16s}"
      f"{'Female TPR':>12s}{'Male TPR':>10s}{'Female FPR':>12s}{'Male FPR':>10s}")
for label, pred in [(f"Baseline ({OPERATING_THRESHOLD:.3f})", pred_tuned),
                    ("balanced_accuracy_score", predictions["Sex - equalised odds"]),
                    ("accuracy_score", sensitivity_pred)]:
    grouped = group_audit(y_test, pred, sex_test, SEX_ORDER)
    print(f"{label:<26s}{accuracy_score(y_test, pred):>10.4f}{balanced_accuracy_score(y_test, pred):>15.4f}"
          f"{pred.mean():>16.4f}{grouped.loc['Female', 'tpr']:>12.3f}{grouped.loc['Male', 'tpr']:>10.3f}"
          f"{grouped.loc['Female', 'fpr']:>12.3f}{grouped.loc['Male', 'fpr']:>10.3f}")
print("Equalising TPR and FPR is only half the decision: the objective determines whether the "
      "groups meet at a more generous or a more cautious operating point.")

# --- 7.5 Stability of the randomised predictors ---
# Equalised odds (and, for some groups, demographic parity) interpolates
# between two thresholds at random. The seeded run above is one draw, so the
# spread across seeds shows how much of any reported result is the draw.
print(f"\n7.5 Stability across {N_RANDOMISATION_SEEDS} random seeds of the randomised predictors")
print(f"{'Variant':<28s}{'EO diff (attr.) min-max':>26s}{'Balanced acc. min-max':>26s}")
for name, (constraint, column, covered) in mitigation_specs.items():
    attribute = "sex" if column == "sex" else "race (supported)"
    codes, n_groups, use = ATTRIBUTES[attribute]
    eo_values, ba_values = [], []
    for seed in range(N_RANDOMISATION_SEEDS):
        draw = mitigated_decisions(optimisers[name], X_test, column, covered, pred_tuned, seed)
        eo_values.append(fast_gap_metrics(y_test, draw, codes, n_groups, use)[0])
        ba_values.append(balanced_accuracy_score(y_test, draw))
    print(f"{name:<28s}{min(eo_values):>12.3f} - {max(eo_values):<10.3f}{min(ba_values):>14.4f} - {max(ba_values):<10.4f}")

# ----------------------------------------------------------------------------
# 8. Visualisations
# ----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("8. VISUALISATIONS")
print("=" * 80)

viridis = sns.color_palette("viridis", 5)
GROUP_COLOURS = {
    "Female": viridis[1], "Male": viridis[3],
    "White": viridis[0], "Black": viridis[1], "Asian-Pac-Islander": viridis[2],
    "Amer-Indian-Eskimo": viridis[3], "Other": viridis[4], POOLED_LABEL: "grey",
}
WRAPPED_LABELS = {"Asian-Pac-Islander": "Asian-Pac-\nIslander", "Amer-Indian-Eskimo": "Amer-Indian-\nEskimo",
                  POOLED_LABEL: "Non-White\n(pooled)"}


def race_table_with_pooled(table_race, table_pooled):
    """Append the pooled Non-White row to the five-way race table (diagnostic bar)."""
    pooled = table_pooled.loc[[POOLED_LABEL]]
    return pd.concat([table_race, pooled])


def draw_rate_bars(ax, table, metric, denominator, denominator_label, supported_groups, title):
    """Bar chart of a rate with Wilson intervals; faded = below minimum support, hatched = pooled."""
    labels = list(table.index)
    x = np.arange(len(labels))
    values = table[metric].to_numpy(dtype=float)
    lower = table[f"{metric}_lo"].to_numpy(dtype=float)
    upper = table[f"{metric}_hi"].to_numpy(dtype=float)
    for i, group in enumerate(labels):
        pooled = group == POOLED_LABEL
        reliable = pooled or group in supported_groups
        ax.bar(i, values[i], width=0.65, color=GROUP_COLOURS[group],
               alpha=1.0 if reliable else 0.35, hatch="//" if pooled else None,
               edgecolor="black" if pooled else "white")
        ax.text(i, upper[i] + 0.01, f"{values[i]:.3f}", ha="center", va="bottom", fontsize=8)
    ax.errorbar(x, values, yerr=np.vstack([values - lower, upper - values]),
                fmt="none", ecolor="black", capsize=4, linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{WRAPPED_LABELS.get(g, g)}\n({denominator_label}={int(table.loc[g, denominator]):,})"
                        for g in labels], fontsize=8)
    ax.set_title(title)
    ax.set_ylim(0, min(1.05, max(upper) + 0.12))


def rate_legend_handles():
    return [Patch(facecolor="grey", alpha=0.35, label=f"Below minimum support (<{MIN_SUPPORT} pos. or neg.)"),
            Patch(facecolor="grey", hatch="//", edgecolor="black", label="Pooled Non-White (diagnostic only)")]


audit_race_plot = race_table_with_pooled(audit_race, audit_pooled)
supported_for_plot = set(SUPPORTED_RACE)

# --- Plot 1: Selection rate by group ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True, gridspec_kw={"width_ratios": [2, 5]})
draw_rate_bars(axes[0], audit_sex, "selection_rate", "n", "n", set(SUPPORTED_SEX), "By Sex")
draw_rate_bars(axes[1], audit_race_plot, "selection_rate", "n", "n", supported_for_plot, "By Race")
for ax in axes:
    ax.axhline(pred_tuned.mean(), color="black", linestyle="--", linewidth=1)
axes[0].set_ylabel("Selection Rate (predicted >50K)")
axes[1].legend(handles=rate_legend_handles() + [plt.Line2D([0], [0], color="black", linestyle="--",
               label=f"Overall ({pred_tuned.mean():.3f})")], loc="upper right", fontsize=8)
fig.suptitle(f"Selection Rate by Group — Test Set ({OPERATING_THRESHOLD:.3f} threshold, 95% Wilson intervals)")
save_plot(fig, "selection_rate_by_group")

# --- Plot 2: TPR and FPR by group ---
fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey="row", gridspec_kw={"width_ratios": [2, 5]})
draw_rate_bars(axes[0, 0], audit_sex, "tpr", "positives", "pos", set(SUPPORTED_SEX), "True Positive Rate — Sex")
draw_rate_bars(axes[0, 1], audit_race_plot, "tpr", "positives", "pos", supported_for_plot, "True Positive Rate — Race")
draw_rate_bars(axes[1, 0], audit_sex, "fpr", "negatives", "neg", set(SUPPORTED_SEX), "False Positive Rate — Sex")
draw_rate_bars(axes[1, 1], audit_race_plot, "fpr", "negatives", "neg", supported_for_plot, "False Positive Rate — Race")
axes[0, 0].set_ylabel("True Positive Rate")
axes[1, 0].set_ylabel("False Positive Rate")
fig.suptitle(f"Error Rates by Group — Test Set ({OPERATING_THRESHOLD:.3f} threshold, 95% Wilson intervals)")
fig.tight_layout(rect=(0, 0.04, 1, 1))
# A figure-level legend avoids covering any bar in the panels above.
fig.legend(handles=rate_legend_handles(), loc="lower center", ncol=2, fontsize=9, frameon=False)
save_plot(fig, "tpr_fpr_by_group")

# --- Plot 3: Before / after headline metrics ---
panels = [
    ("sex", [BASELINE_NAME, "Sex - equalised odds", "Sex - demographic parity"], "Sex"),
    ("race (supported)", [BASELINE_NAME, "Race - equalised odds", "Race - demographic parity"],
     f"Race ({', '.join(SUPPORTED_RACE)})"),
]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
for ax, (attribute, variants, title) in zip(axes, panels):
    x = np.arange(len(variants))
    width = 0.36
    for offset, (metric, m_index, colour) in zip([-width / 2, width / 2],
                                                  [("Equalised odds difference", 0, viridis[1]),
                                                   ("Demographic parity difference", 1, viridis[3])]):
        estimates = np.array([point[(v, attribute)][m_index] for v in variants])
        intervals = np.array([interval(boot[(v, attribute)][:, m_index]) for v in variants])
        ax.bar(x + offset, estimates, width=width, color=colour, label=metric)
        ax.errorbar(x + offset, estimates, yerr=np.vstack([estimates - intervals[:, 0], intervals[:, 1] - estimates]),
                    fmt="none", ecolor="black", capsize=4, linewidth=1.2)
        for xi, est, hi in zip(x + offset, estimates, intervals[:, 1]):
            ax.text(xi, hi + 0.005, f"{est:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([v.replace(" - ", "\n") for v in variants], fontsize=9)
    ax.set_title(title)
    ax.set_ylim(0, 1.15 * max(interval(boot[(v, attribute)][:, m])[1] for v in variants for m in (0, 1)))
axes[0].set_ylabel("Difference between groups (lower is fairer)")
axes[0].legend(loc="upper right", fontsize=8)
fig.suptitle("Fairness Metrics Before and After Mitigation — Test Set (95% bootstrap intervals)")
fig.tight_layout()
save_plot(fig, "before_after_fairness_metrics")

# --- Plot 4: Accuracy-versus-disparity trade-off ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
trade_off_variants = {
    "sex": [BASELINE_NAME, "Baseline (0.5)", "Sex - equalised odds", "Sex - demographic parity"],
    "race (supported)": [BASELINE_NAME, "Baseline (0.5)", "Race - equalised odds", "Race - demographic parity"],
}
for ax, (attribute, variants) in zip(axes, trade_off_variants.items()):
    # Per-point label offsets stop neighbouring labels colliding when two
    # mitigated variants land close together.
    label_offsets = [(8, 6), (8, 6), (-8, 14), (8, -26)]
    for variant, colour, offset in zip(variants, [viridis[0], viridis[1], viridis[2], viridis[3]], label_offsets):
        x_val = point[(variant, attribute)][0]
        y_val_ba = balanced_accuracy_score(y_test, predictions[variant])
        ax.scatter(x_val, y_val_ba, s=110, color=colour, edgecolor="black", zorder=3)
        ax.annotate(variant.replace(" - ", "\n"), (x_val, y_val_ba), textcoords="offset points",
                    xytext=offset, fontsize=8)
    ax.set_xlabel(f"Equalised odds difference — {attribute} (lower is fairer)")
    ax.set_title(f"Mitigating by {attribute.split(' ')[0].capitalize()}")
    ax.margins(x=0.25, y=0.15)
axes[0].set_ylabel("Balanced accuracy (axis truncated)")
fig.suptitle("The Cost of Correcting Disparity: Balanced Accuracy versus Equalised Odds Difference")
fig.tight_layout()
save_plot(fig, "accuracy_disparity_tradeoff")

# --- Plot 5: Group ROC curves with baseline and mitigated operating points ---
# Equalised odds asks every group to sit at the SAME point in ROC space.
# Plotting each group's curve, its baseline operating point and its
# post-mitigation operating point shows what the mitigation actually does:
# it moves groups along (or, via randomisation, between points on) their own
# curves until they meet.
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
roc_panels = [
    ("Sex", "sex", SEX_ORDER, X_test["sex"].to_numpy(), "Sex - equalised odds"),
    ("Race (supported groups)", "race", SUPPORTED_RACE, race_test, "Race - equalised odds"),
]
for ax, (title, column, groups, labels, variant) in zip(axes, roc_panels):
    for group in groups:
        mask = labels == group
        fpr_curve, tpr_curve, _ = roc_curve(y_test[mask], proba_test[mask])
        ax.plot(fpr_curve, tpr_curve, color=GROUP_COLOURS[group], alpha=0.8, label=f"{group} (ROC)")
        for pred, marker, face in [(pred_tuned, "o", "white"), (predictions[variant], "*", GROUP_COLOURS[group])]:
            group_tpr = pred[mask & (y_test == 1)].mean()
            group_fpr = pred[mask & (y_test == 0)].mean()
            ax.scatter(group_fpr, group_tpr, marker=marker, s=190 if marker == "*" else 90,
                       facecolor=face, edgecolor=GROUP_COLOURS[group], linewidth=1.8, zorder=4)
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    handles, _ = ax.get_legend_handles_labels()
    handles += [plt.Line2D([0], [0], marker="o", color="grey", markerfacecolor="white", linestyle="", label="Baseline operating point"),
                plt.Line2D([0], [0], marker="*", color="grey", markersize=13, linestyle="", label="After equalised odds")]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
fig.suptitle("Group ROC Curves and Operating Points — Test Set (equalised odds mitigation)")
fig.tight_layout()
save_plot(fig, "group_operating_points")

# ----------------------------------------------------------------------------
# 9. Export and Summary
# ----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("9. EXPORT AND SUMMARY")
print("=" * 80)

summary_path = os.path.join(OUTPUT_DIR, "fairness_audit_summary.csv")
summary.to_csv(summary_path, index=False)
print(f"Saved long-form results table to: {summary_path}")

print("\nKey points to carry into the write-up:")
print(f"  - Audited artefact reproduced the MLP page exactly (ROC-AUC {test_roc_auc:.4f}; "
      f"threshold {OPERATING_THRESHOLD:.3f}).")
print(f"  - Supported race groups: {SUPPORTED_RACE}; below minimum support: {UNSUPPORTED_RACE}.")
print("  - Check Section 7 verdicts: any change marked UNPROVEN must be reported as such.")
print("  - Mitigation uses protected attributes at decision time and (for equalised odds)")
print("    randomisation: a technical demonstration, not a deployable fix.")

print("\n" + "=" * 80)
print("SCRIPT COMPLETE")
print("=" * 80)
