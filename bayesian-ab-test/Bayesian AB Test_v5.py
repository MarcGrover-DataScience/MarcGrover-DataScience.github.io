# Bayesian A/B testing - Cookie Cats mobile game experiment
#   Two versions of a game are compared to decide which one retains more players.
#   The Bayesian approach answers the question "how likely is it that B is better than A,
#   and what would it cost if we chose wrongly?" rather than "is the difference statistically significant?"
#
# Dataset: Cookie Cats (Kaggle) - 90,189 players randomly assigned to one of two versions:
#   gate_30 (control)   : the first progress gate is at level 30
#   gate_40 (treatment) : the first progress gate is moved to level 40
#   retention_1 / retention_7 : did the player return 1 / 7 days after installing?
#   sum_gamerounds            : number of game rounds played in the first 14 days
#
# Structure:
#   Phase 0 : Data loading, integrity checks and descriptive statistics
#   Phase 1 : Beta-Binomial model - posterior for each group (primary metric: retention_1)
#   Phase 2 : Decision metrics - P(B > A), lift, HDI, expected loss, ROPE
#   Phase 3 : Comparison with the frequentist approach (z-test / chi-squared)
#   Phase 4 : Sensitivity to the prior, posterior predictive check, optional PyMC cross-check
#   Phase 5 : Secondary metrics - retention_7 (Beta-Binomial) and sum_gamerounds
#             (Bayesian bootstrap; optional PyMC negative binomial model)
#   Phase 6 : Sequential monitoring - the posterior as data arrives, and the "peeking" problem

# Suppress PyTensor's harmless "g++ not available" message (PyMC 6 compiles with Numba, not g++).
# It is issued through logging rather than warnings, so it must be silenced here, before PyMC is imported.
import logging
logging.getLogger('pytensor.configdefaults').setLevel(logging.ERROR)

# Load packages
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import beta as sp_beta
from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportions_ztest, proportion_confint, confint_proportions_2indep
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_FILE = 'cookie_cats.csv'        # Downloaded from Kaggle - place in the project root folder
CONTROL = 'gate_30'                  # Group A
TREATMENT = 'gate_40'                # Group B
METRIC = 'retention_1'               # Primary metric (pre-specified) for Phases 1-4
SECONDARY_METRIC = 'retention_7'     # Secondary binary metric (Phase 5)
ROUNDS_METRIC = 'sum_gamerounds'     # Secondary continuous metric (Phase 5)

# Prior - Beta(1, 1) is uniform: every retention rate between 0% and 100% is equally plausible
PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0

# Decision thresholds - retention metrics (agreed defaults)
PROB_THRESHOLD = 0.95                # P(B > A) or P(A > B) required to choose a winner
LOSS_TOLERANCE = 0.001               # Expected loss tolerated: 0.1 percentage points
ROPE = 0.005                         # Region of practical equivalence: +/- 0.5 percentage points
CRED_MASS = 0.95                     # Credible interval width

# Decision thresholds - game rounds (mean rounds per player in first 14 days)
LOSS_TOLERANCE_ROUNDS = 0.5          # Expected loss tolerated: 0.5 rounds per player
ROPE_ROUNDS = 2.0                    # ROPE: +/- 2 rounds per player (about 4% of the mean)
OUTLIER_MULTIPLE = 10                # Values above this multiple of the 99.9th percentile are excluded

N_SAMPLES = 200_000                  # Monte Carlo draws from each Beta posterior
N_BOOTSTRAP = 20_000                 # Bayesian bootstrap draws for game rounds
RANDOM_SEED = 42
USE_PYMC = True                      # Set False to skip the optional PyMC models (Phases 4 and 5)
PYMC_DRAWS = 5_000                   # MCMC draws per chain (4 chains)
SHOW_PLOTS = True                    # Set False to save plots without displaying them

# Sequential monitoring (Phase 6)
CHECK_EVERY = 1_000                  # Players (both groups combined) between interim looks
N_ALT_ORDERS = 20                    # Alternative random arrival orders shown on the monitoring plot
N_AA_SIMS = 5_000                    # Simulated A/A experiments for the peeking simulation
N_AA_LOOKS = 20                      # Maximum number of interim looks in the A/A simulation

COLOURS = {CONTROL: 'seagreen', TREATMENT: 'cornflowerblue'}   # Consistent with the chi-squared A/B project

rng = np.random.default_rng(RANDOM_SEED)


def finish_plot(filename):
    """Save the current figure at 300 dpi and display it if SHOW_PLOTS is True."""
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def hdi(samples, cred_mass=0.95):
    """
    Highest Density Interval: the narrowest interval containing cred_mass of the samples.
    For symmetric posteriors it is almost identical to the equal-tailed interval;
    for skewed posteriors (e.g. relative lift) it is narrower and contains the most plausible values.
    """
    sorted_s = np.sort(samples)
    n_in = int(np.floor(cred_mass * len(sorted_s)))
    widths = sorted_s[n_in:] - sorted_s[:len(sorted_s) - n_in]
    i = np.argmin(widths)
    return sorted_s[i], sorted_s[i + n_in]


def split_rhat(chains):
    """
    Split R-hat for one parameter, computed with numpy (independent of the ArviZ API).
    chains: array of shape (n_chains, n_draws). Values below 1.01 indicate the chains agree.
    """
    half = chains.shape[1] // 2
    splits = np.vstack([chains[:, :half], chains[:, half:2 * half]])
    w = splits.var(axis=1, ddof=1).mean()
    b = half * splits.mean(axis=1).var(ddof=1)
    return np.sqrt(((half - 1) / half * w + b / half) / w)


def pp(x):
    """Format a proportion as percentage points with two decimals."""
    return f'{x * 100:+.2f} pp'


# ============================================================================
# PHASE 0: DATA LOADING, INTEGRITY CHECKS AND DESCRIPTIVE STATISTICS
# ============================================================================
print("BAYESIAN A/B TESTING - COOKIE CATS")
print("PHASE 0: Data Loading, Integrity Checks and Descriptive Statistics")
print("---------------------------------------------------------------\n")

df = pd.read_csv(DATA_FILE)
print(df.head())
print(f"\nTotal observations: {len(df):,}")

# Check 1: Expected columns present
expected_cols = {'userid', 'version', 'sum_gamerounds', 'retention_1', 'retention_7'}
missing_cols = expected_cols - set(df.columns)
if missing_cols:
    raise ValueError(f"Missing expected columns: {missing_cols}")
print("\n1. Expected columns: SATISFIED - all five columns present")

# Retention flags may be read as booleans or as 'True'/'False' text - convert to integer 0/1
for col in ['retention_1', 'retention_7']:
    df[col] = df[col].astype(str).str.strip().str.lower().map({'true': 1, 'false': 0, '1': 1, '0': 0})

# Check 2: Missing values
n_missing = df[list(expected_cols)].isna().sum()
if n_missing.sum() == 0:
    print("2. Missing values: SATISFIED - none found")
else:
    print("2. Missing values: VIOLATED")
    print(n_missing[n_missing > 0])

# Check 3: Duplicate users (a user in both groups would break independence)
n_dupes = df['userid'].duplicated().sum()
print(f"3. Duplicate userid: {'SATISFIED - none found' if n_dupes == 0 else f'VIOLATED - {n_dupes} duplicates'}")

# Check 4: Group labels
groups_found = set(df['version'].unique())
if groups_found != {CONTROL, TREATMENT}:
    raise ValueError(f"Unexpected group labels: {groups_found}")
print(f"4. Group labels: SATISFIED - {CONTROL} (control) and {TREATMENT} (treatment)")

# Check 5: Sample Ratio Mismatch (SRM) - chi-squared goodness-of-fit against the intended 50/50 split.
# A significant imbalance can indicate a problem with how users were assigned (e.g. a logging or bucketing bug).
group_counts = df['version'].value_counts().reindex([CONTROL, TREATMENT])
srm_chi2, srm_p = stats.chisquare(group_counts.values)
print("5. Sample Ratio Mismatch (intended 50/50 split):")
print(f"   {CONTROL}: {group_counts[CONTROL]:,}   {TREATMENT}: {group_counts[TREATMENT]:,}")
print(f"   chi2 = {srm_chi2:.3f}, p = {srm_p:.4f}")
if srm_p < 0.01:
    print("   WARNING - The split differs from 50/50 more than chance would usually explain.")
    print("   The groups are still analysed separately (each posterior uses its own n), but in a live")
    print("   experiment the assignment process should be investigated before trusting the result.")
else:
    print("   SATISFIED - No evidence of an assignment imbalance.")

# Check 6: Outliers in sum_gamerounds (excluded from the game-rounds analysis in Phase 5 only)
q999 = df[ROUNDS_METRIC].quantile(0.999)
max_rounds = df[ROUNDS_METRIC].max()
outlier_mask = df[ROUNDS_METRIC] > OUTLIER_MULTIPLE * q999
print("6. Outliers in sum_gamerounds:")
print(f"   99.9th percentile = {q999:,.0f}; maximum = {max_rounds:,.0f}")
if outlier_mask.any():
    for _, row in df.loc[outlier_mask].iterrows():
        print(f"   FLAGGED - userid {row['userid']} ({row['version']}): {row[ROUNDS_METRIC]:,} rounds "
              f"(> {OUTLIER_MULTIPLE} x 99.9th percentile)")
    print("   Retained for the retention metrics (binary, unaffected); excluded from the")
    print("   game-rounds analysis in Phase 5, where its effect is also reported.")
else:
    print("   SATISFIED - No extreme outliers.")

# Descriptive statistics
summary = df.groupby('version').agg(
    Players=('userid', 'count'),
    Retained_1=('retention_1', 'sum'),
    Rate_1=('retention_1', 'mean'),
    Retained_7=('retention_7', 'sum'),
    Rate_7=('retention_7', 'mean'),
    Median_Rounds=('sum_gamerounds', 'median'),
).reindex([CONTROL, TREATMENT])
print("\nDescriptive Statistics by Group:")
print(summary.to_string(formatters={'Rate_1': '{:.2%}'.format, 'Rate_7': '{:.2%}'.format}))

# Visualisation 1: Observed retention rates by group (1-day and 7-day)
fig, ax = plt.subplots(figsize=(9, 6))
x = np.arange(2)
width = 0.35
for i, grp in enumerate([CONTROL, TREATMENT]):
    rates = [summary.loc[grp, 'Rate_1'] * 100, summary.loc[grp, 'Rate_7'] * 100]
    bars = ax.bar(x + (i - 0.5) * width, rates, width, color=COLOURS[grp], alpha=0.8, label=grp)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{bar.get_height():.2f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(['1-day retention', '7-day retention'])
ax.set_ylabel('Retention Rate (%)', fontsize=11)
ax.set_title('Observed Retention Rates by Group', fontsize=12, fontweight='bold')
ax.set_ylim(0, summary['Rate_1'].max() * 100 * 1.2)
ax.legend()
ax.grid(axis='y', alpha=0.3, linestyle='--')
finish_plot('plot_bayes_01_retention_rates.png')

# Visualisation 2: Distribution of game rounds (log scale) - shows the skew and the outlier
fig, ax = plt.subplots(figsize=(9, 6))
data_box = [df.loc[df['version'] == g, ROUNDS_METRIC] + 1 for g in [CONTROL, TREATMENT]]
bp = ax.boxplot(data_box, patch_artist=True, widths=0.5,
                flierprops=dict(marker='.', markersize=3, alpha=0.3))
ax.set_xticks([1, 2])
ax.set_xticklabels([CONTROL, TREATMENT])
for patch, grp in zip(bp['boxes'], [CONTROL, TREATMENT]):
    patch.set_facecolor(COLOURS[grp])
    patch.set_alpha(0.8)
ax.set_yscale('log')
ax.set_ylabel('Game rounds in first 14 days + 1 (log scale)', fontsize=11)
ax.set_title('Distribution of Game Rounds by Group', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--')
finish_plot('plot_bayes_02_gamerounds_distribution.png')


# ============================================================================
# PHASE 1: BETA-BINOMIAL MODEL - PRIOR AND POSTERIOR
# ============================================================================
# Each player either returns (1) or not (0), so the count of retained players follows a Binomial distribution.
# The Beta distribution is the conjugate prior for a Binomial proportion:
#   Prior     : p ~ Beta(alpha, beta)
#   Data      : s retained out of n players
#   Posterior : p ~ Beta(alpha + s, beta + n - s)
# The posterior is exact - no sampling algorithm (MCMC) is required.
print(f"\n \nPHASE 1: Beta-Binomial Model ({METRIC})")
print("---------------------------------------------------------------\n")

print(f"Prior: Beta({PRIOR_ALPHA:g}, {PRIOR_BETA:g}) for both groups")
print(f"  Prior mean = {PRIOR_ALPHA / (PRIOR_ALPHA + PRIOR_BETA):.2f}; "
      f"equivalent to {PRIOR_ALPHA + PRIOR_BETA:g} pseudo-observations (negligible against ~45,000 per group)")


def posterior_params(successes, trials, a=PRIOR_ALPHA, b=PRIOR_BETA):
    """Return the Beta posterior parameters for a Binomial likelihood."""
    return a + successes, b + trials - successes


def beta_posteriors(metric, a0=PRIOR_ALPHA, b0=PRIOR_BETA):
    """Return {group: {'s', 'n', 'a', 'b'}} - data and Beta posterior parameters for a binary metric."""
    out = {}
    for g in [CONTROL, TREATMENT]:
        s = int(df.loc[df['version'] == g, metric].sum())
        n = int((df['version'] == g).sum())
        a_post, b_post = posterior_params(s, n, a0, b0)
        out[g] = {'s': s, 'n': n, 'a': a_post, 'b': b_post}
    return out


posteriors = beta_posteriors(METRIC)
for grp, p in posteriors.items():
    dist = sp_beta(p['a'], p['b'])
    eq_low, eq_high = dist.ppf([(1 - CRED_MASS) / 2, (1 + CRED_MASS) / 2])
    print(f"\n{grp}:")
    print(f"  Data      : {p['s']:,} retained of {p['n']:,} ({p['s'] / p['n']:.2%})")
    print(f"  Posterior : Beta({p['a']:,.0f}, {p['b']:,.0f})")
    print(f"  Posterior mean = {dist.mean():.4%};  sd = {dist.std() * 100:.3f} pp")
    print(f"  {CRED_MASS:.0%} equal-tailed credible interval: [{eq_low:.2%}, {eq_high:.2%}]")

# Visualisation 3: Posterior distribution of each group's retention rate
# (The flat Beta(1, 1) prior adds nothing visually - it is stated in the title; its influence is assessed in Phase 4)
fig, ax = plt.subplots(figsize=(10, 6))
means = [sp_beta(p['a'], p['b']).mean() for p in posteriors.values()]
x_zoom = np.linspace(min(means) - 0.015, max(means) + 0.015, 1000)
for grp, p in posteriors.items():
    dist = sp_beta(p['a'], p['b'])
    ax.plot(x_zoom * 100, dist.pdf(x_zoom), color=COLOURS[grp], linewidth=2,
            label=f"{grp}: Beta({p['a']:,.0f}, {p['b']:,.0f})")
    ax.fill_between(x_zoom * 100, dist.pdf(x_zoom), color=COLOURS[grp], alpha=0.25)
ax.set_xlabel(f'{METRIC} rate (%)', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title(f'Posterior Distributions of {METRIC}\n'
             f'(prior Beta({PRIOR_ALPHA:g}, {PRIOR_BETA:g}) for both groups)', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(alpha=0.3, linestyle='--')
finish_plot('plot_bayes_03_posteriors.png')


# ============================================================================
# PHASE 2: DECISION METRICS
# ============================================================================
# Monte Carlo: draw from each posterior and compare the draws pairwise.
# Each pair (p_A, p_B) is one plausible "state of the world" given the data and prior.
print(f"\n \nPHASE 2: Decision Metrics ({METRIC})")
print("---------------------------------------------------------------\n")


def summarise_difference(sample_a, sample_b, rope=ROPE):
    """Decision metrics for B vs A from paired posterior samples of any metric (rates or means)."""
    diff = sample_b - sample_a
    lift = diff / sample_a
    return {
        'p_a': sample_a, 'p_b': sample_b, 'diff': diff, 'lift': lift,
        'prob_b_better': (diff > 0).mean(),
        'diff_mean': diff.mean(),
        'diff_hdi': hdi(diff, CRED_MASS),
        'lift_mean': lift.mean(),
        'lift_hdi': hdi(lift, CRED_MASS),
        # Expected loss = average amount given up if we choose this option and it is actually worse
        'loss_choose_a': np.maximum(diff, 0).mean(),
        'loss_choose_b': np.maximum(-diff, 0).mean(),
        'prob_in_rope': (np.abs(diff) < rope).mean(),
    }


def decision_metrics(post_a, post_b, n_samples=N_SAMPLES):
    """Draw from two Beta posteriors and compute the decision metrics for B vs A."""
    p_a = rng.beta(post_a['a'], post_a['b'], n_samples)
    p_b = rng.beta(post_b['a'], post_b['b'], n_samples)
    return summarise_difference(p_a, p_b, ROPE)


def make_decision(m, loss_tol=LOSS_TOLERANCE, rope=ROPE):
    """Apply the agreed decision rules; returns (probability/loss decision, ROPE verdict)."""
    prob_a_better = 1 - m['prob_b_better']
    if m['prob_b_better'] >= PROB_THRESHOLD and m['loss_choose_b'] <= loss_tol:
        decision = f'Choose {TREATMENT}'
    elif prob_a_better >= PROB_THRESHOLD and m['loss_choose_a'] <= loss_tol:
        decision = f'Choose {CONTROL}'
    else:
        decision = 'No decision - collect more data'
    low, high = m['diff_hdi']
    if low > -rope and high < rope:
        rope_verdict = 'Practically equivalent (HDI inside ROPE)'
        if decision.startswith('No decision'):
            # No winner, but the difference is confidently negligible: more data would not change the choice
            decision = 'No meaningful difference - either option acceptable'
    elif high < -rope or low > rope:
        rope_verdict = 'Practically meaningful difference (HDI outside ROPE)'
    else:
        rope_verdict = 'Undetermined (HDI overlaps ROPE boundary)'
    return decision, rope_verdict


m = decision_metrics(posteriors[CONTROL], posteriors[TREATMENT])
decision, rope_verdict = make_decision(m)
mc_se = np.sqrt(m['prob_b_better'] * (1 - m['prob_b_better']) / N_SAMPLES)

print(f"Monte Carlo draws per group: {N_SAMPLES:,}\n")
print(f"P({TREATMENT} > {CONTROL})   = {m['prob_b_better']:.4f}  (Monte Carlo SE = {mc_se:.4f})")
print(f"P({CONTROL} > {TREATMENT})   = {1 - m['prob_b_better']:.4f}")
print(f"\nAbsolute difference ({TREATMENT} - {CONTROL}):")
print(f"  Mean = {pp(m['diff_mean'])};  {CRED_MASS:.0%} HDI = [{pp(m['diff_hdi'][0])}, {pp(m['diff_hdi'][1])}]")
print("Relative lift:")
print(f"  Mean = {m['lift_mean']:+.2%};  {CRED_MASS:.0%} HDI = [{m['lift_hdi'][0]:+.2%}, {m['lift_hdi'][1]:+.2%}]")
print(f"\nExpected loss (tolerance = {LOSS_TOLERANCE * 100:.2f} pp):")
print(f"  If we choose {CONTROL}: {m['loss_choose_a'] * 100:.4f} pp")
print(f"  If we choose {TREATMENT}: {m['loss_choose_b'] * 100:.4f} pp")
print(f"\nROPE = +/- {ROPE * 100:.1f} pp")
print(f"  P(difference inside ROPE) = {m['prob_in_rope']:.4f}")

print("\nDECISION:")
print(f"  Probability and expected-loss rule : {decision}")
print(f"  Practical significance (ROPE)      : {rope_verdict}")

# Visualisation 4: Posterior of the absolute difference with HDI and ROPE
fig, ax = plt.subplots(figsize=(10, 6))
diff_pp = m['diff'] * 100
ax.hist(diff_pp, bins=150, density=True, histtype='stepfilled', color='mediumpurple', alpha=1.0, zorder=2,
        label='Posterior of difference')
ax.axvspan(-ROPE * 100, ROPE * 100, color='gold', alpha=0.3, zorder=0, label=f'ROPE (+/- {ROPE * 100:.1f} pp)')
ax.axvline(0, color='black', linewidth=1, zorder=3)
for bound in m['diff_hdi']:
    ax.axvline(bound * 100, color='#e74c3c', linestyle='--', linewidth=1.5, zorder=3)
ax.plot([], [], color='#e74c3c', linestyle='--',
        label=f'{CRED_MASS:.0%} HDI [{m["diff_hdi"][0] * 100:.2f}, {m["diff_hdi"][1] * 100:.2f}] pp')
ax.text(0.02, 0.95, f'P({TREATMENT} > {CONTROL}) = {m["prob_b_better"]:.3f}\n'
                    f'P({CONTROL} > {TREATMENT}) = {1 - m["prob_b_better"]:.3f}',
        transform=ax.transAxes, va='top', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))
ax.set_xlabel(f'Difference in {METRIC} rate ({TREATMENT} - {CONTROL}), percentage points', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Posterior Distribution of the Difference', fontsize=12, fontweight='bold')
ax.legend(fontsize=9, loc='upper right')
ax.grid(alpha=0.3, linestyle='--')
finish_plot('plot_bayes_04_difference_posterior.png')

# Visualisation 5: Posterior of the relative lift
fig, ax = plt.subplots(figsize=(10, 6))
lift_pct = m['lift'] * 100
ax.hist(lift_pct, bins=150, density=True, histtype='stepfilled', color='steelblue', alpha=0.6)
ax.axvline(0, color='black', linewidth=1)
for bound in m['lift_hdi']:
    ax.axvline(bound * 100, color='#e74c3c', linestyle='--', linewidth=1.5)
ax.set_xlabel(f'Relative lift of {TREATMENT} over {CONTROL} (%)', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title(f'Posterior Distribution of Relative Lift\n'
             f'Mean {m["lift_mean"]:+.2%}, {CRED_MASS:.0%} HDI '
             f'[{m["lift_hdi"][0]:+.2%}, {m["lift_hdi"][1]:+.2%}]', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3, linestyle='--')
finish_plot('plot_bayes_05_lift_posterior.png')

# Visualisation 6: Expected loss of each choice against the tolerance
fig, ax = plt.subplots(figsize=(8, 6))
losses = [m['loss_choose_a'] * 100, m['loss_choose_b'] * 100]
bars = ax.bar([f'Choose {CONTROL}', f'Choose {TREATMENT}'], losses,
              color=[COLOURS[CONTROL], COLOURS[TREATMENT]], alpha=0.8)
ax.axhline(LOSS_TOLERANCE * 100, color='#e74c3c', linestyle='--', linewidth=1.5,
           label=f'Tolerance = {LOSS_TOLERANCE * 100:.2f} pp')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{bar.get_height():.4f} pp',
            ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_ylabel('Expected loss (percentage points)', fontsize=11)
ax.set_title('Expected Loss of Each Decision', fontsize=12, fontweight='bold')
ax.set_ylim(0, max(max(losses), LOSS_TOLERANCE * 100) * 1.25)
ax.legend()
ax.grid(axis='y', alpha=0.3, linestyle='--')
finish_plot('plot_bayes_06_expected_loss.png')


# ============================================================================
# PHASE 3: COMPARISON WITH THE FREQUENTIST APPROACH
# ============================================================================
print(f"\n \nPHASE 3: Comparison with the Frequentist Approach ({METRIC})")
print("---------------------------------------------------------------\n")

s_a, n_a = posteriors[CONTROL]['s'], posteriors[CONTROL]['n']
s_b, n_b = posteriors[TREATMENT]['s'], posteriors[TREATMENT]['n']

# Two-proportion z-test (two-sided) - equivalent to the chi-squared test without Yates' correction (z^2 = chi2)
z_stat, p_two_sided = proportions_ztest([s_b, s_a], [n_b, n_a])
contingency = np.array([[s_a, n_a - s_a], [s_b, n_b - s_b]])
chi2_stat, p_chi2, _, _ = chi2_contingency(contingency, correction=False)
print(f"Two-proportion z-test : z = {z_stat:.4f}, p (two-sided) = {p_two_sided:.4f}")
print(f"Chi-squared (no Yates): chi2 = {chi2_stat:.4f}, p = {p_chi2:.4f}   (check: z^2 = {z_stat ** 2:.4f})")

# Wilson confidence intervals per group and Newcombe interval for the difference
wilson = {g: proportion_confint(posteriors[g]['s'], posteriors[g]['n'], alpha=1 - CRED_MASS, method='wilson')
          for g in [CONTROL, TREATMENT]}
ci_diff = confint_proportions_2indep(s_b, n_b, s_a, n_a, method='newcomb', compare='diff', alpha=1 - CRED_MASS)
observed_diff = s_b / n_b - s_a / n_a

comparison = pd.DataFrame({
    'Frequentist': [
        f'{observed_diff * 100:+.2f} pp',
        f'[{ci_diff[0] * 100:+.2f}, {ci_diff[1] * 100:+.2f}] pp (95% CI)',
        f'p = {p_two_sided:.4f} (two-sided)',
        'Reject H0' if p_two_sided < 0.05 else 'Fail to reject H0 (alpha = 0.05)',
    ],
    'Bayesian': [
        f'{m["diff_mean"] * 100:+.2f} pp (posterior mean)',
        f'[{m["diff_hdi"][0] * 100:+.2f}, {m["diff_hdi"][1] * 100:+.2f}] pp (95% HDI)',
        f'P({CONTROL} > {TREATMENT}) = {1 - m["prob_b_better"]:.4f}',
        decision,
    ],
}, index=['Estimated difference', 'Interval', 'Evidence', 'Conclusion'])
print("\nSide-by-side comparison:")
print(comparison.to_string())

print("\nInterpretation notes:")
print("  - With a uniform prior and large samples, the two intervals are almost identical numerically.")
print("    The difference is in meaning: the credible interval says 'the difference lies in this range")
print("    with 95% probability'; the confidence interval says '95% of intervals built this way would")
print("    contain the true difference'.")
print(f"  - P({CONTROL} > {TREATMENT}) is approximately 1 - (one-sided p-value) = "
      f"{1 - p_two_sided / 2:.4f}. It is the same evidence expressed")
print("    differently, NOT stronger evidence. A 95% threshold on a one-sided probability is roughly")
print("    comparable to alpha = 0.10 two-sided, which is why the two approaches can reach different")
print("    conclusions here. The Bayesian rule also requires the expected loss to be small.")

# Visualisation 7: Frequentist confidence intervals vs Bayesian credible intervals
fig, ax = plt.subplots(figsize=(10, 5.5))
rows = []
for g in [CONTROL, TREATMENT]:
    p_samples = m['p_a'] if g == CONTROL else m['p_b']
    rows.append((f'{g} - Wilson 95% CI', posteriors[g]['s'] / posteriors[g]['n'], wilson[g], COLOURS[g], 'o'))
    rows.append((f'{g} - Bayesian 95% HDI', p_samples.mean(), hdi(p_samples, CRED_MASS), COLOURS[g], 's'))
for i, (label, est, (lo, hi), col, mk) in enumerate(rows):
    ax.errorbar(est * 100, i, xerr=[[(est - lo) * 100], [(hi - est) * 100]], fmt=mk, color=col,
                capsize=6, capthick=2, markersize=8)
    ax.text(hi * 100 + 0.05, i, f'{est:.2%} [{lo:.2%}, {hi:.2%}]', va='center', fontsize=9)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows])
ax.invert_yaxis()
ax.set_xlabel(f'{METRIC} rate (%)', fontsize=11)
ax.set_title('Confidence Intervals vs Credible Intervals', fontsize=12, fontweight='bold')
ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] + 0.6)
ax.grid(axis='x', alpha=0.3, linestyle='--')
finish_plot('plot_bayes_07_ci_vs_hdi.png')


# ============================================================================
# PHASE 4: SENSITIVITY TO THE PRIOR AND POSTERIOR PREDICTIVE CHECK
# ============================================================================
print(f"\n \nPHASE 4: Sensitivity Analysis and Posterior Predictive Check ({METRIC})")
print("---------------------------------------------------------------\n")

# Part A: Prior sensitivity
# The same prior is applied to both groups. A strong prior therefore pulls both rates towards the
# same value, shrinking the difference towards zero - this is a "sceptical" prior.
priors = {
    'Uniform Beta(1, 1)': (1, 1),
    'Jeffreys Beta(0.5, 0.5)': (0.5, 0.5),
    'Weakly informative Beta(9, 11)': (9, 11),          # Centred on 45%, worth 20 players
    'Sceptical Beta(4500, 5500)': (4500, 5500),         # Centred on 45%, worth 10,000 players per group
}
print("Prior sensitivity (same prior applied to both groups):")
sens_rows = []
sens_diffs = {}
for name, (a0, b0) in priors.items():
    post = beta_posteriors(METRIC, a0, b0)
    ms = decision_metrics(post[CONTROL], post[TREATMENT])
    dec, rv = make_decision(ms)
    sens_diffs[name] = ms['diff']
    sens_rows.append({
        'Prior': name,
        'Prior weight (a+b)': a0 + b0,
        'Diff mean': pp(ms['diff_mean']),
        '95% HDI': f"[{ms['diff_hdi'][0] * 100:+.2f}, {ms['diff_hdi'][1] * 100:+.2f}]",
        f'P({CONTROL} > {TREATMENT})': f"{1 - ms['prob_b_better']:.4f}",
        f'Loss choose {CONTROL} (pp)': f"{ms['loss_choose_a'] * 100:.4f}",
        'Decision': dec,
    })
sens_table = pd.DataFrame(sens_rows).set_index('Prior')
with pd.option_context('display.width', 200, 'display.max_columns', 20):
    print(sens_table)
print("\n  Uniform, Jeffreys and weakly informative priors give practically identical results: with")
print("  ~45,000 players per group the data overwhelms the prior. Only a deliberately strong prior")
print("  (worth ~10,000 players) moves the result noticeably.")

# Visualisation 8: Difference posterior under each prior
fig, ax = plt.subplots(figsize=(10, 6))
prior_colours = ['slateblue', 'seagreen', 'darkorange', 'grey']
xs = np.linspace(-2, 1, 400)
for (name, d), col in zip(sens_diffs.items(), prior_colours):
    density = stats.gaussian_kde(d * 100)
    ax.plot(xs, density(xs), color=col, linewidth=2, label=name)
ax.axvspan(-ROPE * 100, ROPE * 100, color='gold', alpha=0.2, label='ROPE')
ax.axvline(0, color='black', linewidth=1)
ax.set_xlabel(f'Difference ({TREATMENT} - {CONTROL}), percentage points', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Prior Sensitivity: Posterior of the Difference', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(alpha=0.3, linestyle='--')
finish_plot('plot_bayes_08_prior_sensitivity.png')

# Part B: Posterior predictive check
# The Binomial model assumes every player in a group shares the SAME retention probability.
# If that holds, retention rates in random subsets of players should vary only by sampling noise.
# Test: split each group into 20 batches (by userid order) and compare the spread of batch rates
# with the spread we would expect if the model were true (simulated from the posterior).
# Note: if userid is not related to time, this checks for heterogeneity across arbitrary batches only.
N_BATCHES = 20
N_PPC_SIMS = 2_000
print(f"\nPosterior predictive check: spread of retention rate across {N_BATCHES} batches per group")
ppc_results = {}
for grp in [CONTROL, TREATMENT]:
    g = df.loc[df['version'] == grp].sort_values('userid')
    batches = np.array_split(g[METRIC].values, N_BATCHES)
    batch_sizes = np.array([len(b) for b in batches])
    observed_sd = np.std([b.mean() for b in batches], ddof=1)
    # Simulate: draw p from the posterior, then batch counts from Binomial(batch size, p)
    p_draws = rng.beta(posteriors[grp]['a'], posteriors[grp]['b'], N_PPC_SIMS)
    sim_counts = rng.binomial(batch_sizes[None, :], p_draws[:, None])
    sim_sd = np.std(sim_counts / batch_sizes[None, :], axis=1, ddof=1)
    ppc_p = (sim_sd >= observed_sd).mean()
    ppc_results[grp] = (observed_sd, sim_sd, ppc_p)
    status = 'CONSISTENT' if 0.025 < ppc_p < 0.975 else 'INCONSISTENT'
    print(f"  {grp}: observed SD of batch rates = {observed_sd * 100:.3f} pp; "
          f"posterior predictive p = {ppc_p:.3f} -> {status}")
print("  A posterior predictive p near 0 means the data varies more than the model expects")
print("  (e.g. retention drifting over time); near 1 means it varies less. Values between 0.025 and")
print("  0.975 indicate the constant-rate assumption is reasonable.")

# Visualisation 9: Posterior predictive check
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, grp in zip(axes, [CONTROL, TREATMENT]):
    observed_sd, sim_sd, ppc_p = ppc_results[grp]
    ax.hist(sim_sd * 100, bins=50, histtype='stepfilled', color=COLOURS[grp], alpha=0.6,
            label='Simulated under the model')
    ax.axvline(observed_sd * 100, color='#e74c3c', linewidth=2, linestyle='--',
               label=f'Observed = {observed_sd * 100:.3f} pp')
    ax.set_title(f'{grp} (posterior predictive p = {ppc_p:.3f})', fontsize=11, fontweight='bold')
    ax.set_xlabel('SD of batch retention rates (pp)')
    ax.set_ylabel('Simulations')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, linestyle='--')
fig.suptitle('Posterior Predictive Check: Is Retention Constant Across Batches?', fontsize=13, fontweight='bold')
finish_plot('plot_bayes_09_posterior_predictive.png')

# Part C (optional): PyMC cross-check
# Fits the same model by MCMC sampling. It should reproduce the exact conjugate result,
# demonstrating that PyMC works and providing a starting point for models with no conjugate form.
# cores=1 avoids Windows multiprocessing issues when running a flat script.
pm = None
if USE_PYMC:
    print("\nOptional PyMC cross-check (MCMC):")
    try:
        import pymc as pm
        with pm.Model():
            p_ctrl = pm.Beta('p_control', alpha=PRIOR_ALPHA, beta=PRIOR_BETA)
            p_trt = pm.Beta('p_treatment', alpha=PRIOR_ALPHA, beta=PRIOR_BETA)
            pm.Binomial('obs_control', n=n_a, p=p_ctrl, observed=s_a)
            pm.Binomial('obs_treatment', n=n_b, p=p_trt, observed=s_b)
            pm.Deterministic('diff', p_trt - p_ctrl)
            trace = pm.sample(draws=PYMC_DRAWS, tune=1000, chains=4, cores=1,
                              random_seed=RANDOM_SEED, progressbar=False)
        diff_chains = trace.posterior['diff'].values            # shape (chains, draws)
        pymc_diff = diff_chains.ravel()
        print(f"  Convergence: split R-hat (diff) = {split_rhat(diff_chains):.4f} (should be < 1.01)")
        print(f"  {'':22}{'Conjugate':>12}{'PyMC':>12}")
        print(f"  {'Diff mean (pp)':22}{m['diff_mean'] * 100:>12.4f}{pymc_diff.mean() * 100:>12.4f}")
        print(f"  {'P(B > A)':22}{m['prob_b_better']:>12.4f}{(pymc_diff > 0).mean():>12.4f}")
        h = hdi(pymc_diff, CRED_MASS)
        print(f"  {'95% HDI low (pp)':22}{m['diff_hdi'][0] * 100:>12.4f}{h[0] * 100:>12.4f}")
        print(f"  {'95% HDI high (pp)':22}{m['diff_hdi'][1] * 100:>12.4f}{h[1] * 100:>12.4f}")
        print(f"  Note: HDI bounds are estimated from the tails of {pymc_diff.size:,} MCMC draws, so differences")
        print("  of a few hundredths of a pp from the exact result are Monte Carlo error, not a model difference.")
    except ImportError:
        pm = None
        print("  PyMC is not installed - skipping. Set USE_PYMC = False to hide this message.")


# ============================================================================
# PHASE 5: SECONDARY METRICS
# ============================================================================
# retention_1 was pre-specified as the primary metric. The metrics below are secondary: they add context
# (does the effect persist? does engagement change?) but are not used to choose the winner on their own.
# Evaluating many metrics and reporting whichever looks best inflates the chance of a spurious finding.
print(f"\n \nPHASE 5: Secondary Metrics ({SECONDARY_METRIC} and {ROUNDS_METRIC})")
print("---------------------------------------------------------------")

# Part A: retention_7 - same Beta-Binomial model and decision rules as the primary metric
print(f"\nPart A: {SECONDARY_METRIC} (Beta-Binomial, prior Beta({PRIOR_ALPHA:g}, {PRIOR_BETA:g}))\n")
posteriors_7 = beta_posteriors(SECONDARY_METRIC)
m7 = decision_metrics(posteriors_7[CONTROL], posteriors_7[TREATMENT])
decision_7, rope_verdict_7 = make_decision(m7)
for grp, p in posteriors_7.items():
    print(f"  {grp}: {p['s']:,} retained of {p['n']:,} ({p['s'] / p['n']:.2%})")
z7, p7_two_sided = proportions_ztest([posteriors_7[TREATMENT]['s'], posteriors_7[CONTROL]['s']],
                                     [posteriors_7[TREATMENT]['n'], posteriors_7[CONTROL]['n']])
print(f"\n  P({CONTROL} > {TREATMENT}) = {1 - m7['prob_b_better']:.4f}")
print(f"  Difference ({TREATMENT} - {CONTROL}): mean {pp(m7['diff_mean'])}; "
      f"{CRED_MASS:.0%} HDI [{pp(m7['diff_hdi'][0])}, {pp(m7['diff_hdi'][1])}]")
print(f"  Relative lift: mean {m7['lift_mean']:+.2%}; "
      f"{CRED_MASS:.0%} HDI [{m7['lift_hdi'][0]:+.2%}, {m7['lift_hdi'][1]:+.2%}]")
print(f"  Expected loss: choose {CONTROL} {m7['loss_choose_a'] * 100:.4f} pp; "
      f"choose {TREATMENT} {m7['loss_choose_b'] * 100:.4f} pp")
print(f"  P(difference inside ROPE) = {m7['prob_in_rope']:.4f}")
print(f"  Frequentist check: z = {z7:.4f}, p (two-sided) = {p7_two_sided:.4f}")
print(f"\n  Decision rule          : {decision_7}")
print(f"  Practical significance : {rope_verdict_7}")

# Visualisation 10: Difference posteriors for 1-day and 7-day retention
fig, ax = plt.subplots(figsize=(10, 6))
ax.axvspan(-ROPE * 100, ROPE * 100, color='gold', alpha=0.3, zorder=0, label=f'ROPE (+/- {ROPE * 100:.1f} pp)')
for mm, label, col in [(m, METRIC, 'mediumpurple'), (m7, SECONDARY_METRIC, 'darkorange')]:
    ax.hist(mm['diff'] * 100, bins=150, density=True, histtype='stepfilled', color=col, alpha=0.6, zorder=2,
            label=f'{label}: P({CONTROL} > {TREATMENT}) = {1 - mm["prob_b_better"]:.3f}')
    for bound in mm['diff_hdi']:
        ax.axvline(bound * 100, color=col, linestyle='--', linewidth=1.5, zorder=3)
ax.axvline(0, color='black', linewidth=1, zorder=3)
ax.set_xlabel(f'Difference in retention rate ({TREATMENT} - {CONTROL}), percentage points', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Posterior of the Difference: 1-day vs 7-day Retention\n(dashed lines = 95% HDI)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=9, loc='upper right')
ax.grid(alpha=0.3, linestyle='--')
finish_plot('plot_bayes_10_retention7_difference.png')

# Part B: sum_gamerounds - mean rounds per player
# Game rounds are counts with a heavy right tail and no convenient conjugate model.
# Primary method: Bayesian bootstrap (Rubin, 1981). Each draw re-weights the observed players with
# Dirichlet(1, ..., 1) weights and computes the weighted mean; the draws form a posterior for the mean
# that assumes nothing about the shape of the distribution. Players with identical values are grouped,
# so the weights are drawn as Dirichlet(counts) over the distinct values - mathematically equivalent and faster.
print(f"\nPart B: {ROUNDS_METRIC} (mean rounds per player in first 14 days)\n")

rounds_df = df.loc[~outlier_mask]
print(f"  Players excluded as extreme outliers: {outlier_mask.sum()}")
print(f"  {'Group':10}{'Mean (all)':>12}{'Mean (excl.)':>14}{'SD (excl.)':>12}{'Median':>8}{'% zero':>9}")
for grp in [CONTROL, TREATMENT]:
    all_vals = df.loc[df['version'] == grp, ROUNDS_METRIC]
    vals = rounds_df.loc[rounds_df['version'] == grp, ROUNDS_METRIC]
    print(f"  {grp:10}{all_vals.mean():>12.2f}{vals.mean():>14.2f}{vals.std():>12.2f}"
          f"{vals.median():>8.0f}{(vals == 0).mean():>9.2%}")
if outlier_mask.any():
    shift = {g: df.loc[df['version'] == g, ROUNDS_METRIC].mean() - rounds_df.loc[rounds_df['version'] == g,
             ROUNDS_METRIC].mean() for g in [CONTROL, TREATMENT]}
    print(f"  Excluding the outlier(s) changes the group means by {shift[CONTROL]:.2f} ({CONTROL}) and "
          f"{shift[TREATMENT]:.2f} ({TREATMENT}) rounds -")
    print("  a large shift relative to the difference being tested, which is why they are excluded.")

rounds_agg = {}
bb_means = {}
bb_medians = {}
for grp in [CONTROL, TREATMENT]:
    values, counts = np.unique(rounds_df.loc[rounds_df['version'] == grp, ROUNDS_METRIC].values,
                               return_counts=True)
    rounds_agg[grp] = (values, counts)
    weights = rng.dirichlet(counts, size=N_BOOTSTRAP)                # shape (N_BOOTSTRAP, n_distinct)
    bb_means[grp] = weights @ values
    cum_w = np.cumsum(weights, axis=1)
    bb_medians[grp] = values[np.argmax(cum_w >= 0.5, axis=1)]

mr = summarise_difference(bb_means[CONTROL], bb_means[TREATMENT], ROPE_ROUNDS)
decision_r, rope_verdict_r = make_decision(mr, LOSS_TOLERANCE_ROUNDS, ROPE_ROUNDS)
median_diff = bb_medians[TREATMENT] - bb_medians[CONTROL]
t_stat, p_welch = stats.ttest_ind(rounds_df.loc[rounds_df['version'] == TREATMENT, ROUNDS_METRIC],
                                  rounds_df.loc[rounds_df['version'] == CONTROL, ROUNDS_METRIC], equal_var=False)

print(f"\n  Bayesian bootstrap ({N_BOOTSTRAP:,} draws per group):")
for grp in [CONTROL, TREATMENT]:
    lo, hi = hdi(bb_means[grp], CRED_MASS)
    print(f"    {grp}: posterior mean of mean rounds = {bb_means[grp].mean():.2f} "
          f"({CRED_MASS:.0%} HDI [{lo:.2f}, {hi:.2f}])")
print(f"  P({TREATMENT} > {CONTROL}) for mean rounds = {mr['prob_b_better']:.4f}")
print(f"  Difference in means ({TREATMENT} - {CONTROL}): {mr['diff_mean']:+.2f} rounds; "
      f"{CRED_MASS:.0%} HDI [{mr['diff_hdi'][0]:+.2f}, {mr['diff_hdi'][1]:+.2f}]")
print(f"  Expected loss: choose {CONTROL} {mr['loss_choose_a']:.3f} rounds; "
      f"choose {TREATMENT} {mr['loss_choose_b']:.3f} rounds (tolerance {LOSS_TOLERANCE_ROUNDS:g})")
print(f"  P(difference inside ROPE of +/- {ROPE_ROUNDS:g} rounds) = {mr['prob_in_rope']:.4f}")
print(f"  Median difference: P({TREATMENT} median < {CONTROL} median) = {(median_diff < 0).mean():.4f} "
      f"(most likely difference = {pd.Series(median_diff).mode()[0]:+.0f} rounds)")
print(f"  Frequentist check (Welch t-test on means): t = {t_stat:.3f}, p (two-sided) = {p_welch:.4f}")
print(f"\n  Decision rule          : {decision_r}")
print(f"  Practical significance : {rope_verdict_r}")

# Optional: PyMC negative binomial model - a parametric alternative to the bootstrap
# rounds ~ NegativeBinomial(mu, alpha) per group, where mu is the mean and alpha controls over-dispersion
# (variance = mu + mu^2 / alpha). The likelihood is evaluated once per distinct value and weighted by its
# count (equivalent to one term per player, but much faster).
# Purpose in this project: to illustrate MODEL CHECKING. A parametric model is only as trustworthy as its fit;
# comparing it with the assumption-free bootstrap shows whether its uncertainty can be relied on.
nb_diff = None
if pm is not None:
    print("\n  Optional PyMC negative binomial model (MCMC):")
    with pm.Model():
        mu = pm.HalfNormal('mu', sigma=200, shape=2)            # Mean rounds per player: [control, treatment]
        alpha = pm.HalfNormal('alpha', sigma=5, shape=2)        # Dispersion: smaller = heavier tail
        for i, grp in enumerate([CONTROL, TREATMENT]):
            values, counts = rounds_agg[grp]
            nb = pm.NegativeBinomial.dist(mu=mu[i], alpha=alpha[i])
            pm.Potential(f'loglik_{grp}', (counts * pm.logp(nb, values)).sum())
        pm.Deterministic('diff', mu[1] - mu[0])
        nb_trace = pm.sample(draws=PYMC_DRAWS, tune=1000, chains=4, cores=1,
                             random_seed=RANDOM_SEED, progressbar=False)
    nb_chains = nb_trace.posterior['diff'].values
    nb_diff = nb_chains.ravel()
    mu_draws = nb_trace.posterior['mu'].values.reshape(-1, 2)
    alpha_draws = nb_trace.posterior['alpha'].values.reshape(-1, 2)
    nb_hdi = hdi(nb_diff, CRED_MASS)
    print(f"    Convergence: split R-hat (diff) = {split_rhat(nb_chains):.4f} (should be < 1.01)")

    # Comparison with the bootstrap: point estimate AND uncertainty
    bb_width = mr['diff_hdi'][1] - mr['diff_hdi'][0]
    nb_width = nb_hdi[1] - nb_hdi[0]
    print(f"    {'':26}{'Bootstrap':>14}{'Neg. binomial':>16}")
    print(f"    {'Difference in means':26}{mr['diff_mean']:>+14.2f}{nb_diff.mean():>+16.2f}")
    bb_hdi_txt = f"[{mr['diff_hdi'][0]:+.2f}, {mr['diff_hdi'][1]:+.2f}]"
    nb_hdi_txt = f"[{nb_hdi[0]:+.2f}, {nb_hdi[1]:+.2f}]"
    print(f"    {'95% HDI':26}{bb_hdi_txt:>14}{nb_hdi_txt:>16}")
    print(f"    {'HDI width (rounds)':26}{bb_width:>14.2f}{nb_width:>16.2f}")
    prob_label = f'P({TREATMENT} > {CONTROL})'
    print(f"    {prob_label:26}{mr['prob_b_better']:>14.4f}{(nb_diff > 0).mean():>16.4f}")

    # Posterior predictive check: does the fitted distribution reproduce the observed shape and spread?
    print("\n    Posterior predictive check (observed vs model, posterior mean):")
    print(f"    {'':10}{'SD obs':>9}{'SD model':>10}{'% zero obs':>12}{'% zero model':>14}"
          f"{'99th pct obs':>14}{'99th pct model':>16}")
    sd_ratios = []
    for i, grp in enumerate([CONTROL, TREATMENT]):
        vals = rounds_df.loc[rounds_df['version'] == grp, ROUNDS_METRIC]
        sub = slice(None, None, 20)                              # thin draws for speed
        mu_s, alpha_s = mu_draws[sub, i], alpha_draws[sub, i]
        sd_model = np.sqrt(mu_s + mu_s ** 2 / alpha_s).mean()
        sd_ratios.append(sd_model / vals.std())
        p_param = alpha_s / (alpha_s + mu_s)
        zero_model = stats.nbinom.pmf(0, alpha_s, p_param).mean()
        q99_model = stats.nbinom.ppf(0.99, alpha_s, p_param).mean()
        print(f"    {grp:10}{vals.std():>9.1f}{sd_model:>10.1f}{(vals == 0).mean():>12.2%}{zero_model:>14.2%}"
              f"{vals.quantile(0.99):>14.0f}{q99_model:>16.0f}")

    if nb_width < 0.85 * bb_width:
        print(f"\n    INTERPRETATION: The two methods agree on the estimated difference, but the negative binomial")
        print(f"    underestimates the spread of game rounds (model SD is about {np.mean(sd_ratios):.0%} of the")
        print("    observed SD) because it misfits the zeros and the long right tail. As the uncertainty in a")
        print("    mean depends on the spread of the data, its 95% HDI is "
              f"{1 - nb_width / bb_width:.0%} narrower than the bootstrap's -")
        print("    it is OVER-CONFIDENT. The assumption-free Bayesian bootstrap is retained as the primary result.")
        print("    Lesson: a model can estimate the mean well and still give misleading uncertainty; check the fit.")
    else:
        print("\n    INTERPRETATION: The two methods agree on both the estimated difference and its uncertainty,")
        print("    so the bootstrap result is not sensitive to the choice of method.")

# Visualisation 11: Posterior of the difference in mean game rounds
fig, ax = plt.subplots(figsize=(10, 6))
ax.axvspan(-ROPE_ROUNDS, ROPE_ROUNDS, color='gold', alpha=0.3, zorder=0, label=f'ROPE (+/- {ROPE_ROUNDS:g} rounds)')
ax.hist(mr['diff'], bins=100, density=True, histtype='stepfilled', color='teal', alpha=0.6, zorder=2,
        label='Bayesian bootstrap (primary)')
for bound in mr['diff_hdi']:
    ax.axvline(bound, color='#e74c3c', linestyle='--', linewidth=1.5, zorder=3)
ax.plot([], [], color='#e74c3c', linestyle='--',
        label=f'Bootstrap {CRED_MASS:.0%} HDI [{mr["diff_hdi"][0]:.2f}, {mr["diff_hdi"][1]:.2f}]')
if nb_diff is not None:
    xs_r = np.linspace(mr['diff'].min(), mr['diff'].max(), 400)
    ax.plot(xs_r, stats.gaussian_kde(nb_diff)(xs_r), color='black', linewidth=2, zorder=3,
            label='PyMC negative binomial (over-confident)' if nb_width < 0.85 * bb_width
            else 'PyMC negative binomial')
ax.axvline(0, color='black', linewidth=1, zorder=3)
ax.set_xlabel(f'Difference in mean game rounds per player ({TREATMENT} - {CONTROL})', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title(f'Posterior of the Difference in Mean Game Rounds\n{rope_verdict_r}', fontsize=12, fontweight='bold')
ax.legend(fontsize=9, loc='upper right')
ax.grid(alpha=0.3, linestyle='--')
finish_plot('plot_bayes_11_gamerounds_difference.png')


# ============================================================================
# PHASE 6: SEQUENTIAL MONITORING AND THE PEEKING PROBLEM
# ============================================================================
# The dataset has no timestamps, so the order in which players arrived is unknown. Arrival is simulated
# by shuffling the players (seeded for reproducibility); other orders are shown to illustrate variability.
# For speed, the Beta posteriors at each interim look are summarised with a normal approximation,
# which is extremely accurate at these sample sizes (checked against Monte Carlo below).
print("\n \nPHASE 6: Sequential Monitoring and the Peeking Problem")
print("---------------------------------------------------------------\n")


def diff_moments(s_ctrl, n_ctrl, s_trt, n_trt, a0=PRIOR_ALPHA, b0=PRIOR_BETA):
    """Mean and SD of the posterior difference (treatment - control) from Beta posteriors. Element-wise."""
    def moments(s, n):
        a, b = a0 + s, b0 + n - s
        return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))
    mean_c, var_c = moments(s_ctrl, n_ctrl)
    mean_t, var_t = moments(s_trt, n_trt)
    return mean_t - mean_c, np.sqrt(var_c + var_t)


def prob_and_loss(s_ctrl, n_ctrl, s_trt, n_trt):
    """
    Normal approximation to P(treatment > control) and expected losses from Beta posteriors.
    Works element-wise on arrays. For d ~ N(mu, sd^2): E[max(d, 0)] = sd*phi(z) + mu*Phi(z), z = mu/sd.
    """
    mu_d, sd_d = diff_moments(s_ctrl, n_ctrl, s_trt, n_trt)
    z = mu_d / sd_d
    prob_trt = stats.norm.cdf(z)
    loss_choose_ctrl = sd_d * stats.norm.pdf(z) + mu_d * prob_trt
    loss_choose_trt = sd_d * stats.norm.pdf(z) - mu_d * (1 - prob_trt)
    return prob_trt, loss_choose_ctrl, loss_choose_trt


def rule_direction(prob_trt, loss_ctrl, loss_trt):
    """Element-wise decision rule: +1 = choose treatment, -1 = choose control, 0 = no decision."""
    choose_trt = (prob_trt >= PROB_THRESHOLD) & (loss_trt <= LOSS_TOLERANCE)
    choose_ctrl = (1 - prob_trt >= PROB_THRESHOLD) & (loss_ctrl <= LOSS_TOLERANCE)
    return choose_trt.astype(int) - choose_ctrl.astype(int)


def rule_triggered(prob_trt, loss_ctrl, loss_trt):
    """Element-wise: would the agreed decision rule declare a winner (either direction)?"""
    return rule_direction(prob_trt, loss_ctrl, loss_trt) != 0


def practical_rule_triggered(s_ctrl, n_ctrl, s_trt, n_trt):
    """
    Element-wise stricter rule - 'practical superiority': declare a winner only if it is at least 95% probable
    that the difference exceeds the ROPE in one direction, i.e. P(diff > ROPE) or P(diff < -ROPE) >= 95%.
    """
    mu_d, sd_d = diff_moments(s_ctrl, n_ctrl, s_trt, n_trt)
    p_above = 1 - stats.norm.cdf((ROPE - mu_d) / sd_d)
    p_below = stats.norm.cdf((-ROPE - mu_d) / sd_d)
    return (p_above >= PROB_THRESHOLD) | (p_below >= PROB_THRESHOLD)


# Accuracy check of the normal approximation on the full data
p_approx, lc_approx, _ = prob_and_loss(s_a, n_a, s_b, n_b)
print("Normal approximation check (full data, retention_1):")
print(f"  P({TREATMENT} > {CONTROL}): approx {p_approx:.4f} vs Monte Carlo {m['prob_b_better']:.4f}")
print(f"  Loss choose {CONTROL}: approx {lc_approx * 100:.4f} pp vs Monte Carlo {m['loss_choose_a'] * 100:.4f} pp")


def monitoring_path(order, metric):
    """P(control > treatment) and rule direction at each interim look, for a given arrival order."""
    d = df.iloc[order]
    is_trt = (d['version'] == TREATMENT).values
    y = d[metric].values
    n_t, s_t = np.cumsum(is_trt), np.cumsum(y * is_trt)
    n_c, s_c = np.cumsum(~is_trt), np.cumsum(y * ~is_trt)
    idx = np.arange(CHECK_EVERY, len(d) + 1, CHECK_EVERY) - 1
    if idx[-1] != len(d) - 1:
        idx = np.append(idx, len(d) - 1)
    prob_t, loss_c, loss_t = prob_and_loss(s_c[idx], n_c[idx], s_t[idx], n_t[idx])
    return idx + 1, 1 - prob_t, rule_direction(prob_t, loss_c, loss_t)


# Part A: Monitoring the real data as it "arrives"
orders = [rng.permutation(len(df)) for _ in range(N_ALT_ORDERS + 1)]
paths = {mt: [monitoring_path(o, mt) for o in orders] for mt in [METRIC, SECONDARY_METRIC]}
print(f"\nPart A: Monitoring every {CHECK_EVERY:,} players ({N_ALT_ORDERS + 1} simulated arrival orders)")
label_of = {1: f'choose {TREATMENT}', -1: f'choose {CONTROL}', 0: 'no decision'}
for mt in [METRIC, SECONDARY_METRIC]:
    players, prob_c, direc = paths[mt][0]
    final = direc[-1]
    first_stop = [p[0][np.argmax(p[2] != 0)] for p in paths[mt] if (p[2] != 0).any()]
    n_reversed = sum((p[2][:-1] == -final).any() for p in paths[mt]) if final != 0 else \
        sum((p[2][:-1] != 0).any() for p in paths[mt])
    print(f"  {mt}: final result = {label_of[final]} (P({CONTROL} > {TREATMENT}) = {prob_c[-1]:.4f})")
    if first_stop:
        print(f"    Stopping at the first decision: median stop after {int(np.median(first_stop)):,} players "
              f"(range {min(first_stop):,} to {max(first_stop):,}) - i.e. well before the full "
              f"{len(df):,}")
    if final != 0:
        print(f"    Orders in which an interim look pointed to the OPPOSITE winner: {n_reversed} of {len(orders)}")
    else:
        print(f"    Orders in which an interim look declared a winner the full data does not support: "
              f"{n_reversed} of {len(orders)}")
print("  The final posterior is identical for every order (same data); only the path differs. Early in")
print("  the experiment the posterior is wide and P(...) swings widely, so a rule checked repeatedly can")
print("  trigger on noise before the full sample is collected.")

# Visualisation 12: Monitoring paths for 1-day and 7-day retention
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
for ax, mt in zip(axes, [METRIC, SECONDARY_METRIC]):
    for players, prob_c, _ in paths[mt][1:]:
        ax.plot(players, prob_c, color='grey', alpha=0.25, linewidth=1)
    players, prob_c, _ = paths[mt][0]
    ax.plot(players, prob_c, color='mediumpurple', linewidth=2, label='Main arrival order')
    ax.plot([], [], color='grey', alpha=0.5, label=f'{N_ALT_ORDERS} alternative orders')
    ax.axhline(PROB_THRESHOLD, color='#e74c3c', linestyle='--', linewidth=1.5,
               label=f'Threshold {PROB_THRESHOLD:.0%} ({CONTROL} wins)')
    ax.axhline(1 - PROB_THRESHOLD, color='#e74c3c', linestyle=':', linewidth=1.5,
               label=f'Threshold {1 - PROB_THRESHOLD:.0%} ({TREATMENT} wins)')
    ax.set_title(mt, fontsize=11, fontweight='bold')
    ax.set_xlabel('Players observed (both groups)')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3, linestyle='--')
axes[0].set_ylabel(f'P({CONTROL} > {TREATMENT})')
axes[0].legend(fontsize=8, loc='lower right')
fig.suptitle('Sequential Monitoring: Posterior Probability as Data Arrives', fontsize=13, fontweight='bold')
finish_plot('plot_bayes_12_sequential_monitoring.png')

# Part B: A/A simulation - how often is a "winner" declared when there is no real difference?
# Both groups share the same true retention rate. Each simulated experiment collects the same total
# sample as the real one, split into N_AA_LOOKS equal batches. Each decision rule is checked after
# every k-th batch, and we record whether it EVER declares a winner.
pooled_rate = (s_a + s_b) / (n_a + n_b)
n_per_look = int(round(min(n_a, n_b) / N_AA_LOOKS))
inc = rng.binomial(n_per_look, pooled_rate, size=(N_AA_SIMS, N_AA_LOOKS, 2))
cum_s = inc.cumsum(axis=1)
cum_n = n_per_look * np.arange(1, N_AA_LOOKS + 1)
prob_t, loss_c, loss_t = prob_and_loss(cum_s[:, :, 0], cum_n, cum_s[:, :, 1], cum_n)
triggered_rule = rule_triggered(prob_t, loss_c, loss_t)
triggered_prob_only = (prob_t >= PROB_THRESHOLD) | (prob_t <= 1 - PROB_THRESHOLD)
triggered_practical = practical_rule_triggered(cum_s[:, :, 0], cum_n, cum_s[:, :, 1], cum_n)

look_options = [k for k in [1, 2, 4, 5, 10, 20] if N_AA_LOOKS % k == 0]
aa_rows = []
for k in look_options:
    looks = np.arange(N_AA_LOOKS // k - 1, N_AA_LOOKS, N_AA_LOOKS // k)      # equally spaced, always incl. final
    aa_rows.append({'Looks': k,
                    'Agreed rule (probability + loss)': triggered_rule[:, looks].any(axis=1).mean(),
                    'Practical superiority rule': triggered_practical[:, looks].any(axis=1).mean(),
                    '_prob_only': triggered_prob_only[:, looks].any(axis=1).mean()})
aa_table = pd.DataFrame(aa_rows).set_index('Looks')
loss_adds_nothing = np.allclose(aa_table['_prob_only'], aa_table['Agreed rule (probability + loss)'])
aa_table = aa_table.drop(columns='_prob_only')

print(f"\nPart B: A/A simulation ({N_AA_SIMS:,} experiments, no true difference, rate = {pooled_rate:.2%}, "
      f"{n_per_look * N_AA_LOOKS:,} players per group)")
print("  Proportion of experiments that declare a winner at least once:")
print(aa_table.to_string(formatters={c: '{:.1%}'.format for c in aa_table.columns}))
print("  - Agreed rule, one look: about 10% of A/A tests declare a winner - a 95% threshold in EITHER")
print("    direction is comparable to alpha = 0.10 (see Phase 3).")
print("  - Checking repeatedly and stopping at the first 'win' raises this substantially. The posterior is still")
print("    a valid summary of the evidence at each look, but the FREQUENCY of declaring a false winner grows.")
if loss_adds_nothing:
    print("  - The expected-loss tolerance changed none of these rates (a probability-only rule gives identical")
    print("    results): in an A/A test the posterior is centred near zero, so the expected loss is small.")
    print("    It bounds the expected COST of a wrong choice, not the error rate.")
print(f"  - The practical superiority rule (P(|difference| > {ROPE * 100:.1f} pp in one direction) >= "
      f"{PROB_THRESHOLD:.0%}) declares far")
print("    fewer false winners, because noise seldom produces a confident effect larger than the ROPE. Repeated")
print("    looks still inflate its rate, so a fixed sample size or limited number of looks remains good practice.")
print("    The trade-off: it needs more data to confirm real effects that are close in size to the ROPE.")

# How the practical superiority rule would judge the real data (full sample)
print("\n  Practical superiority rule applied to the real data (full sample):")
for mt, mm in [(METRIC, m), (SECONDARY_METRIC, m7)]:
    p_ctrl_practical = (mm['diff'] < -ROPE).mean()
    p_trt_practical = (mm['diff'] > ROPE).mean()
    verdict = (f'choose {CONTROL}' if p_ctrl_practical >= PROB_THRESHOLD else
               f'choose {TREATMENT}' if p_trt_practical >= PROB_THRESHOLD else 'no decision')
    print(f"    {mt}: P({CONTROL} better by > {ROPE * 100:.1f} pp) = {p_ctrl_practical:.4f} -> {verdict}")

# Visualisation 13: False-winner rate vs number of looks, for both rules
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(aa_table))
width = 0.38
rule_cols = [('Agreed rule (probability + loss)', 'slateblue'), ('Practical superiority rule', 'darkorange')]
for j, (col, colour) in enumerate(rule_cols):
    bars = ax.bar(x + (j - 0.5) * width, aa_table[col] * 100, width, color=colour, alpha=0.8, label=col)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{bar.get_height():.1f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.axhline(aa_table[rule_cols[0][0]].iloc[0] * 100, color='#e74c3c', linestyle='--', linewidth=1.5,
           label='Agreed rule, single look (analyse once at the end)')
ax.set_xticks(x)
ax.set_xticklabels([str(k) for k in aa_table.index])
ax.set_xlabel('Number of equally spaced looks at the data', fontsize=11)
ax.set_ylabel('A/A experiments declaring a winner (%)', fontsize=11)
ax.set_title('The Peeking Problem: False Winners When There Is No Real Difference',
             fontsize=12, fontweight='bold')
ax.set_ylim(0, aa_table.values.max() * 100 * 1.2)
ax.legend(fontsize=9, loc='upper left')
ax.grid(axis='y', alpha=0.3, linestyle='--')
finish_plot('plot_bayes_13_peeking_simulation.png')


# ============================================================================
# SUMMARY (Phase 8 best practices and write-up to follow)
# ============================================================================
print("\n\nSUMMARY")
print("---------------------------------------------------------------")
summary_rows = []
for label, mm, dec, rv, unit in [
    (f'{METRIC} (primary)', m, decision, rope_verdict, 'pp'),
    (f'{SECONDARY_METRIC}', m7, decision_7, rope_verdict_7, 'pp'),
    (f'{ROUNDS_METRIC} (mean)', mr, decision_r, rope_verdict_r, 'rounds'),
]:
    scale = 100 if unit == 'pp' else 1
    summary_rows.append({
        'Metric': label,
        'Difference (B - A)': f"{mm['diff_mean'] * scale:+.2f} {unit}",
        '95% HDI': f"[{mm['diff_hdi'][0] * scale:+.2f}, {mm['diff_hdi'][1] * scale:+.2f}]",
        f'P({CONTROL} > {TREATMENT})': f"{1 - mm['prob_b_better']:.4f}",
        'Decision': dec,
        'ROPE': rv.split(' (')[0],
    })
with pd.option_context('display.width', 220, 'display.max_columns', 20, 'display.max_colwidth', 60):
    print(pd.DataFrame(summary_rows).set_index('Metric'))
print(f"\nFrequentist (retention_1, two-sided p) : {p_two_sided:.4f}")
agreed, practical = aa_table.columns
print(f"A/A false-winner rate, 1 look vs {look_options[-1]} looks : "
      f"agreed rule {aa_table[agreed].iloc[0]:.1%} vs {aa_table[agreed].iloc[-1]:.1%}; "
      f"practical superiority rule {aa_table[practical].iloc[0]:.1%} vs {aa_table[practical].iloc[-1]:.1%}")
print("---------------------------------------------------------------")
