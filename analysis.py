import pandas as pd
import numpy as np

from scipy import stats
from math import sqrt


# ============================================================
# DATA LOADING
# ============================================================

def load_seasons(seasons):

    dfs = []

    for season in seasons:

        path = f"../games_{season}.csv"

        df = pd.read_csv(path)

        df["season"] = season

        # Convert timestamp to datetime
        df["datetime"] = pd.to_datetime(
            df["datetime"],
            utc=True
        )

        dfs.append(df)

    df = pd.concat(
        dfs,
        ignore_index=True
    )

    # Sort chronologically
    df = df.sort_values(
        "datetime"
    ).reset_index(drop=True)

    return df


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_data(df):

    # Remove overtime games
    df = df[
        df["home_ot1"].isna()
    ].copy()

    # Sort chronologically
    df = df.sort_values(
        "datetime"
    ).reset_index(drop=True)

    # IMPORTANT:
    # home_q1, home_q2, and home_q3 are individual-quarter scores.
    # The strategy is based on the team's LEAD AFTER THREE QUARTERS,
    # so Q3 margin must be cumulative Q1 + Q2 + Q3, not Q3 scoring
    # margin alone.
    df["home_q3_margin"] = (
        df["home_q1"]
        + df["home_q2"]
        + df["home_q3"]
        - df["visitor_q1"]
        - df["visitor_q2"]
        - df["visitor_q3"]
    )

    # Home team's Q4 margin
    df["home_q4_margin"] = (
        df["home_q4"]
        - df["visitor_q4"]
    )

    # Visitor team's margins
    df["visitor_q3_margin"] = (
        -df["home_q3_margin"]
    )

    df["visitor_q4_margin"] = (
        -df["home_q4_margin"]
    )

    return df


# ============================================================
# MOMENTUM DATASET
# ============================================================

def create_momentum_dataset(
    df,
    threshold=10
):

    rows = []

    df = df.sort_values(
        "datetime"
    )

    for _, game in df.iterrows():

        # Home team led by threshold or more
        if game["home_q3_margin"] >= threshold:

            rows.append({
                "datetime": game["datetime"],
                "season": game["season"],
                "q3_margin": game["home_q3_margin"],
                "q4_margin": game["home_q4_margin"],
                "home": 1
            })

        # Visitor team led by threshold or more
        if game["visitor_q3_margin"] >= threshold:

            rows.append({
                "datetime": game["datetime"],
                "season": game["season"],
                "q3_margin": game["visitor_q3_margin"],
                "q4_margin": game["visitor_q4_margin"],
                "home": 0
            })

    momentum_df = pd.DataFrame(rows)

    if len(momentum_df) > 0:

        momentum_df = momentum_df.sort_values(
            "datetime"
        ).reset_index(drop=True)

    return momentum_df


# ============================================================
# CONFIDENCE INTERVAL
# ============================================================

def calculate_win_rate_ci(
    wins,
    n,
    confidence=0.95
):

    if n == 0:
        return 0, 0

    p = wins / n

    z = stats.norm.ppf(
        1 - (1 - confidence) / 2
    )

    denominator = (
        1 + (z ** 2) / n
    )

    center = (
        p
        + (z ** 2) / (2 * n)
    ) / denominator

    margin = (
        z
        * sqrt(
            (
                p * (1 - p) / n
                + (z ** 2) / (4 * n ** 2)
            )
        )
        / denominator
    )

    lower = center - margin
    upper = center + margin

    return lower, upper


# ============================================================
# STATISTICAL ANALYSIS
# ============================================================

def analyze_threshold(
    momentum_df
):

    # Remove Q4 ties
    momentum_df = momentum_df[
        momentum_df["q4_margin"] != 0
    ].copy()

    wins = (
        momentum_df["q4_margin"] < 0
    ).sum()

    losses = (
        momentum_df["q4_margin"] > 0
    ).sum()

    n = len(momentum_df)

    win_rate = (
        wins / n
        if n > 0
        else 0
    )

    mean_q4_margin = (
        momentum_df["q4_margin"].mean()
    )

    if n > 1:

        t_stat, p_value = stats.ttest_1samp(
            momentum_df["q4_margin"],
            0
        )

    else:

        t_stat = 0
        p_value = 1

    ci_lower, ci_upper = (
        calculate_win_rate_ci(
            wins,
            n
        )
    )

    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "mean_q4_margin": mean_q4_margin,
        "t_stat": t_stat,
        "p_value": p_value
    }


# ============================================================
# BACKTEST
# ============================================================

def backtest(
    momentum_df,
    odds=-110
):

    momentum_df = momentum_df.sort_values(
        "datetime"
    ).copy()

    wins = (
        momentum_df["q4_margin"] < 0
    ).sum()

    losses = (
        momentum_df["q4_margin"] > 0
    ).sum()

    pushes = (
        momentum_df["q4_margin"] == 0
    ).sum()

    # American odds
    if odds < 0:

        profit_per_win = (
            100 / abs(odds)
        )

    else:

        profit_per_win = (
            odds / 100
        )

    returns = []

    for q4_margin in momentum_df["q4_margin"]:

        if q4_margin < 0:

            returns.append(
                profit_per_win
            )

        elif q4_margin > 0:

            returns.append(-1)

        else:

            returns.append(0)

    decided = wins + losses

    profit = sum(returns)

    roi = (
        profit / decided
        if decided > 0
        else 0
    )

    return {
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "profit": profit,
        "roi": roi,
        "returns": returns
    }


# ============================================================
# RISK METRICS
# ============================================================

def calculate_risk_metrics(
    returns
):

    returns = pd.Series(
        returns
    )

    returns = returns[
        returns != 0
    ]

    if len(returns) == 0:

        return {
            "max_drawdown": 0,
            "longest_losing_streak": 0,
            "std_dev": 0,
            "sharpe": 0
        }

    cumulative_profit = (
        returns.cumsum()
    )

    running_max = (
        cumulative_profit.cummax()
    )

    drawdown = (
        cumulative_profit
        - running_max
    )

    max_drawdown = (
        drawdown.min()
    )

    longest_losing_streak = 0
    current_losing_streak = 0

    for result in returns:

        if result < 0:

            current_losing_streak += 1

            longest_losing_streak = max(
                longest_losing_streak,
                current_losing_streak
            )

        else:

            current_losing_streak = 0

    std_dev = returns.std()

    sharpe = (
        returns.mean() / std_dev
        if std_dev > 0
        else 0
    )

    return {
        "max_drawdown": max_drawdown,
        "longest_losing_streak": longest_losing_streak,
        "std_dev": std_dev,
        "sharpe": sharpe
    }


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

def evaluate_thresholds(
    df,
    seasons,
    thresholds
):

    results = []

    subset = df[
        df["season"].isin(seasons)
    ].copy()

    for threshold in thresholds:

        momentum_df = (
            create_momentum_dataset(
                subset,
                threshold=threshold
            )
        )

        analysis = analyze_threshold(
            momentum_df
        )

        backtest_results = backtest(
            momentum_df
        )

        results.append({
            "threshold": threshold,
            "n": analysis["n"],
            "wins": analysis["wins"],
            "losses": analysis["losses"],
            "win_rate": analysis["win_rate"],
            "ci_lower": analysis["ci_lower"],
            "ci_upper": analysis["ci_upper"],
            "mean_q4_margin":
                analysis["mean_q4_margin"],
            "p_value":
                analysis["p_value"],
            "profit":
                backtest_results["profit"],
            "roi":
                backtest_results["roi"]
        })

    return pd.DataFrame(results)


# ============================================================
# REGRESSION ANALYSIS
# ============================================================

def regression_analysis(
    df,
    seasons
):

    subset = df[
        df["season"].isin(seasons)
    ].copy()

    subset = subset[
        subset["home_q3_margin"] != 0
    ].copy()

    # Q3 lead magnitude
    subset["q3_lead_magnitude"] = (
        subset["home_q3_margin"].abs()
    )

    # Absolute Q4 performance against
    # the team that had the Q3 lead
    #
    # If home team led after Q3:
    #   use home Q4 margin
    #
    # If visitor led after Q3:
    #   use visitor Q4 margin
    subset["leading_team_q4_margin"] = np.where(
        subset["home_q3_margin"] > 0,
        subset["home_q4_margin"],
        subset["visitor_q4_margin"]
    )

    # Home indicator for the leading team
    subset["leading_team_home"] = np.where(
        subset["home_q3_margin"] > 0,
        1,
        0
    )

    subset = subset.dropna(
        subset=[
            "q3_lead_magnitude",
            "leading_team_q4_margin"
        ]
    )

    # Regression:
    #
    # Q4 margin =
    # beta0
    # + beta1(Q3 lead magnitude)
    # + beta2(Home)
    #
    X = np.column_stack([
        np.ones(len(subset)),
        subset["q3_lead_magnitude"].values,
        subset["leading_team_home"].values
    ])

    y = (
        subset["leading_team_q4_margin"].values
    )

    model = np.linalg.lstsq(
        X,
        y,
        rcond=None
    )

    coefficients = model[0]

    intercept = coefficients[0]
    beta_q3 = coefficients[1]
    beta_home = coefficients[2]

    predictions = X @ coefficients

    residuals = y - predictions

    n = len(y)
    k = X.shape[1]

    residual_variance = (
        np.sum(residuals ** 2)
        / (n - k)
    )

    covariance = (
        residual_variance
        * np.linalg.inv(X.T @ X)
    )

    standard_errors = np.sqrt(
        np.diag(covariance)
    )

    t_q3 = (
        beta_q3
        / standard_errors[1]
    )

    p_q3 = (
        2
        * stats.t.sf(
            abs(t_q3),
            df=n - k
        )
    )

    r_squared = (
        1
        - (
            np.sum(residuals ** 2)
            / np.sum(
                (y - y.mean()) ** 2
            )
        )
    )

    return {
        "n": n,
        "intercept": intercept,
        "beta_q3": beta_q3,
        "beta_home": beta_home,
        "se_q3": standard_errors[1],
        "t_q3": t_q3,
        "p_q3": p_q3,
        "r_squared": r_squared
    }


# ============================================================
# BOOTSTRAP ROI
# ============================================================

def bootstrap_roi(
    returns,
    iterations=10000,
    seed=42
):

    returns = np.array(
        returns,
        dtype=float
    )

    # Remove pushes
    returns = returns[
        returns != 0
    ]

    if len(returns) == 0:

        return {
            "mean_roi": 0,
            "lower": 0,
            "upper": 0
        }

    rng = np.random.default_rng(
        seed
    )

    bootstrap_rois = []

    n = len(returns)

    for _ in range(iterations):

        sample = rng.choice(
            returns,
            size=n,
            replace=True
        )

        roi = (
            sample.sum()
            / len(sample)
        )

        bootstrap_rois.append(
            roi
        )

    bootstrap_rois = np.array(
        bootstrap_rois
    )

    lower = np.percentile(
        bootstrap_rois,
        2.5
    )

    upper = np.percentile(
        bootstrap_rois,
        97.5
    )

    return {
        "mean_roi":
            bootstrap_rois.mean(),
        "lower":
            lower,
        "upper":
            upper
    }


# ============================================================
# BASELINE STRATEGY
# ============================================================

def create_baseline_dataset(
    df,
    seasons
):

    subset = df[
        df["season"].isin(seasons)
    ].copy()

    rows = []

    subset = subset.sort_values(
        "datetime"
    )

    for _, game in subset.iterrows():

        # Home team led after Q3
        if game["home_q3_margin"] > 0:

            rows.append({
                "datetime": game["datetime"],
                "season": game["season"],
                "q3_margin":
                    game["home_q3_margin"],
                "q4_margin":
                    game["home_q4_margin"],
                "home": 1
            })

        # Visitor team led after Q3
        elif game["visitor_q3_margin"] > 0:

            rows.append({
                "datetime": game["datetime"],
                "season": game["season"],
                "q3_margin":
                    game["visitor_q3_margin"],
                "q4_margin":
                    game["visitor_q4_margin"],
                "home": 0
            })

    return pd.DataFrame(rows)


# ============================================================
# PRINT THRESHOLD RESULTS
# ============================================================

def print_threshold_results(
    results_df,
    title
):

    print(
        f"\n{title}"
    )

    print(
        "=" * 105
    )

    print(
        f"{'Threshold':>10}"
        f"{'N':>8}"
        f"{'Win Rate':>12}"
        f"{'95% CI':>22}"
        f"{'Q4 Avg':>12}"
        f"{'p-value':>12}"
        f"{'ROI':>12}"
    )

    print(
        "-" * 105
    )

    for _, row in results_df.iterrows():

        print(
            f"{int(row['threshold']):>10}"
            f"{int(row['n']):>8}"
            f"{row['win_rate']:>12.3%}"
            f"{row['ci_lower']:.3f}"
            f" - "
            f"{row['ci_upper']:.3f}"
            f"{row['mean_q4_margin']:>12.3f}"
            f"{row['p_value']:>12.4f}"
            f"{row['roi']:>12.2%}"
        )


# ============================================================
# PRINT REGRESSION
# ============================================================

def print_regression_results(
    results,
    title
):

    print(
        f"\n{title}"
    )

    print(
        "=" * 75
    )

    print(
        f"Observations:                 "
        f"{results['n']}"
    )

    print(
        f"Q3 lead coefficient:          "
        f"{results['beta_q3']:.4f}"
    )

    print(
        f"Q3 coefficient std. error:    "
        f"{results['se_q3']:.4f}"
    )

    print(
        f"Q3 coefficient t-stat:        "
        f"{results['t_q3']:.4f}"
    )

    print(
        f"Q3 coefficient p-value:       "
        f"{results['p_q3']:.6f}"
    )

    print(
        f"Home coefficient:             "
        f"{results['beta_home']:.4f}"
    )

    print(
        f"Intercept:                    "
        f"{results['intercept']:.4f}"
    )

    print(
        f"R-squared:                    "
        f"{results['r_squared']:.4f}"
    )

    print(
        "\nInterpretation:"
    )

    if results["beta_q3"] < 0:

        print(
            "Larger Q3 leads are associated with "
            "worse Q4 performance by the leading team."
        )

    else:

        print(
            "Larger Q3 leads are not associated "
            "with worse Q4 performance."
        )


# ============================================================
# EVALUATE STRATEGY
# ============================================================

def evaluate_strategy(
    momentum_df,
    label
):

    analysis = analyze_threshold(
        momentum_df
    )

    backtest_results = backtest(
        momentum_df
    )

    risk = calculate_risk_metrics(
        backtest_results["returns"]
    )

    bootstrap = bootstrap_roi(
        backtest_results["returns"]
    )

    print(
        f"\n{label}"
    )

    print(
        "=" * 75
    )

    print(
        f"Total bets:          "
        f"{analysis['n']}"
    )

    print(
        f"Wins:                "
        f"{analysis['wins']}"
    )

    print(
        f"Losses:              "
        f"{analysis['losses']}"
    )

    print(
        f"Win rate:            "
        f"{analysis['win_rate']:.3%}"
    )

    print(
        f"95% win-rate CI:     "
        f"{analysis['ci_lower']:.3%} - "
        f"{analysis['ci_upper']:.3%}"
    )

    print(
        f"Average Q4 margin:   "
        f"{analysis['mean_q4_margin']:.3f}"
    )

    print(
        f"T-statistic:         "
        f"{analysis['t_stat']:.4f}"
    )

    print(
        f"P-value:             "
        f"{analysis['p_value']:.6f}"
    )

    print(
        f"Profit:              "
        f"{backtest_results['profit']:.2f} units"
    )

    print(
        f"ROI:                 "
        f"{backtest_results['roi']:.3%}"
    )

    print(
        f"Bootstrap ROI:       "
        f"{bootstrap['mean_roi']:.3%}"
    )

    print(
        f"95% bootstrap CI:    "
        f"{bootstrap['lower']:.3%} - "
        f"{bootstrap['upper']:.3%}"
    )

    print(
        f"Max drawdown:        "
        f"{risk['max_drawdown']:.2f} units"
    )

    print(
        f"Longest losing streak:"
        f" {risk['longest_losing_streak']} bets"
    )

    print(
        f"Return volatility:   "
        f"{risk['std_dev']:.3f}"
    )

    print(
        f"Sharpe ratio:        "
        f"{risk['sharpe']:.3f}"
    )

    return {
        "analysis": analysis,
        "backtest": backtest_results,
        "risk": risk,
        "bootstrap": bootstrap
    }


# ============================================================
# MAIN
# ============================================================

seasons = [
    2019,
    2020,
    2021,
    2022,
    2023
]

# Test every threshold from 1 through 20
thresholds = list(
    range(1, 21)
)


# ============================================================
# LOAD DATA
# ============================================================

df = load_seasons(
    seasons
)

print(
    "Total games loaded:",
    len(df)
)

df = prepare_data(
    df
)

print(
    "Games after removing overtime:",
    len(df)
)


# ============================================================
# TRAINING PERIOD
# ============================================================

training_seasons = [
    2019,
    2020,
    2021
]

print(
    "\n"
    + "=" * 105
)

print(
    "STEP 1 — THRESHOLD ROBUSTNESS"
)

print(
    "=" * 105
)

print(
    "Training seasons:",
    training_seasons
)

training_results = evaluate_thresholds(
    df,
    training_seasons,
    thresholds
)

print_threshold_results(
    training_results,
    "ALL CUMULATIVE Q3-LEAD THRESHOLDS — TRAINING DATA"
)


# ============================================================
# REGRESSION
# ============================================================

regression = regression_analysis(
    df,
    training_seasons
)

print_regression_results(
    regression,
    "REGRESSION ANALYSIS — TRAINING DATA"
)


# ============================================================
# SELECT THRESHOLD
# ============================================================

# Require at least 100 observations
eligible = training_results[
    training_results["n"] >= 100
].copy()

best_row = eligible.loc[
    eligible["roi"].idxmax()
]

best_threshold = int(
    best_row["threshold"]
)

print(
    "\n"
    + "=" * 75
)

print(
    "LOCKED STRATEGY"
)

print(
    "=" * 75
)

print(
    f"Selected threshold: "
    f"{best_threshold} points"
)

print(
    "Selection criterion: "
    "highest training ROI"
)

print(
    f"Training observations: "
    f"{int(best_row['n'])}"
)

print(
    f"Training win rate: "
    f"{best_row['win_rate']:.3%}"
)

print(
    f"Training ROI: "
    f"{best_row['roi']:.3%}"
)


# ============================================================
# VALIDATION — 2022
# ============================================================

validation_df = df[
    df["season"] == 2022
].copy()

validation_momentum = (
    create_momentum_dataset(
        validation_df,
        threshold=best_threshold
    )
)

validation_results = evaluate_strategy(
    validation_momentum,
    "STEP 2 — 2022 VALIDATION"
)


# ============================================================
# FINAL OUT-OF-SAMPLE — 2023
# ============================================================

test_df = df[
    df["season"] == 2023
].copy()

test_momentum = (
    create_momentum_dataset(
        test_df,
        threshold=best_threshold
    )
)

final_results = evaluate_strategy(
    test_momentum,
    "STEP 3 — 2023 FINAL OUT-OF-SAMPLE TEST"
)


# ============================================================
# BASELINE — 2023
# ============================================================

baseline_momentum = (
    create_baseline_dataset(
        df,
        seasons=[2023]
    )
)

baseline_results = evaluate_strategy(
    baseline_momentum,
    "2023 BASELINE — FADE ANY TEAM LEADING AFTER Q3"
)


# ============================================================
# STRATEGY VS BASELINE
# ============================================================

strategy_roi = (
    final_results["backtest"]["roi"]
)

baseline_roi = (
    baseline_results["backtest"]["roi"]
)

roi_difference = (
    strategy_roi
    - baseline_roi
)

strategy_win_rate = (
    final_results["analysis"]["win_rate"]
)

baseline_win_rate = (
    baseline_results["analysis"]["win_rate"]
)

win_rate_difference = (
    strategy_win_rate
    - baseline_win_rate
)

print(
    "\n"
    + "=" * 75
)

print(
    "STRATEGY VS BASELINE — 2023"
)

print(
    "=" * 75
)

print(
    f"Selected-threshold ROI: "
    f"{strategy_roi:.3%}"
)

print(
    f"Baseline ROI:               "
    f"{baseline_roi:.3%}"
)

print(
    f"ROI difference:              "
    f"{roi_difference:.3%}"
)

print(
    f"\nSelected strategy win rate: "
    f"{strategy_win_rate:.3%}"
)

print(
    f"Baseline win rate:           "
    f"{baseline_win_rate:.3%}"
)

print(
    f"Win-rate difference:         "
    f"{win_rate_difference:.3%}"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "FINAL RESEARCH SUMMARY"
)

print(
    "=" * 75
)

print(
    "Training period:       2019–2021"
)

print(
    "Validation period:     2022"
)

print(
    "Final test period:     2023"
)

print(
    f"Locked threshold:      "
    f"{best_threshold} points"
)

print(
    f"2022 validation ROI:   "
    f"{validation_results['backtest']['roi']:.3%}"
)

print(
    f"2023 final ROI:        "
    f"{final_results['backtest']['roi']:.3%}"
)

print(
    f"2023 win rate:         "
    f"{final_results['analysis']['win_rate']:.3%}"
)

print(
    f"2023 p-value:          "
    f"{final_results['analysis']['p_value']:.6f}"
)

print(
    f"2023 bootstrap CI:     "
    f"{final_results['bootstrap']['lower']:.3%} - "
    f"{final_results['bootstrap']['upper']:.3%}"
)

print(
    f"2023 max drawdown:     "
    f"{final_results['risk']['max_drawdown']:.2f} units"
)

print(
    f"2023 Sharpe:           "
    f"{final_results['risk']['sharpe']:.3f}"
)

print(
    f"\nRegression Q3 beta:   "
    f"{regression['beta_q3']:.4f}"
)

print(
    f"Regression p-value:   "
    f"{regression['p_q3']:.6f}"
)

print(
    "\nNOTE:"
)

print(
    "All betting returns still assume -110 odds."
)

print(
    "Historical sportsbook prices have not "
    "yet been incorporated."
)