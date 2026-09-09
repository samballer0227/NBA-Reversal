"""
NBA Q3 Momentum Reversal — Market Validation

Purpose
-------
Validate whether the >=20-point cumulative Q3-lead effect is already
explained by the pregame sportsbook market.

This is a MARKET-ADJUSTMENT diagnostic, not a true live-Q4 sportsbook
backtest. The dataset contains a full-game spread and, for many games,
a second-half spread, but it does not document which team the H2 spread
belongs to. Therefore H2 spread is analyzed descriptively only.

Main test:
    1. Identify teams leading by >=20 after Q3.
    2. Convert the full-game spread into the market-implied full-game
       home margin.
    3. Convert that into a rough market-implied Q4 margin by subtracting
       the observed Q3 margin.
    4. Compare actual Q4 margin with this market-implied Q4 margin.

If the leading team still underperforms the market-implied Q4 expectation,
that is stronger evidence that the effect contains information not fully
captured by the pregame market.

Important:
    - Results use the 2019-2023 Kaggle betting dataset.
    - The full-game spread is a positive magnitude; whos_favored identifies
      the favorite.
    - ESPN-sourced rows after Jan. 17, 2023 do not contain H2 odds.
    - Returns are NOT calculated here because a Q4/live spread price is not
      available. This avoids pretending a pregame line is a live Q4 line.
"""

from pathlib import Path
import sys
import math
import numpy as np
import pandas as pd
from scipy import stats


THRESHOLD = 20
SEASONS = [2019, 2020, 2021, 2022, 2023]


def find_data_file():
    """Find the historical betting CSV in common project locations."""
    script_dir = Path(__file__).resolve().parent

    candidates = [
        script_dir / "nba_2008-2026.csv",
        script_dir.parent / "nba_2008-2026.csv",
        Path.cwd() / "nba_2008-2026.csv",
        Path.cwd().parent / "nba_2008-2026.csv",
    ]

    for path in candidates:
        if path.exists():
            return path

    print("ERROR: Could not find nba_2008-2026.csv.")
    print("Expected it in src/ or the project root.")
    sys.exit(1)


def load_data():
    path = find_data_file()

    df = pd.read_csv(path)

    required = [
        "season",
        "date",
        "away",
        "home",
        "score_away",
        "score_home",
        "q1_away",
        "q2_away",
        "q3_away",
        "q4_away",
        "ot_away",
        "q1_home",
        "q2_home",
        "q3_home",
        "q4_home",
        "ot_home",
        "whos_favored",
        "spread",
        "total",
        "h2_spread",
        "h2_total",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        print("ERROR: Missing required columns:")
        for col in missing:
            print(f"  - {col}")
        sys.exit(1)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = pd.to_numeric(df["season"], errors="coerce")

    for col in required:
        if col not in ["date", "season", "away", "home", "whos_favored"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["season"].isin(SEASONS)].copy()

    # Remove overtime so Q4 is the actual fourth quarter.
    # NOTE: ot_home/ot_away are 0 (not NaN) for regulation games in this
    # dataset, so we filter on == 0 rather than isna().
    df = df[(df["ot_home"] == 0) & (df["ot_away"] == 0)].copy()

    return df


def prepare_data(df):
    """Create cumulative Q3 lead and Q4 margin variables."""
    df = df.copy()

    df["home_q3_lead"] = (
        df["q1_home"]
        + df["q2_home"]
        + df["q3_home"]
        - df["q1_away"]
        - df["q2_away"]
        - df["q3_away"]
    )

    df["away_q3_lead"] = -df["home_q3_lead"]

    df["home_q4_margin"] = df["q4_home"] - df["q4_away"]
    df["away_q4_margin"] = -df["home_q4_margin"]

    # Market-implied full-game home margin.
    #
    # spread is stored as a positive magnitude.
    # If home is favored by s, expected home margin = +s.
    # If away is favored by s, expected home margin = -s.
    df["market_expected_home_margin"] = np.where(
        df["whos_favored"].str.lower().eq("home"),
        df["spread"],
        np.where(
            df["whos_favored"].str.lower().eq("away"),
            -df["spread"],
            np.nan,
        ),
    )

    # A rough pregame-market expectation for the remaining Q4:
    #
    # expected full-game margin
    #   = observed Q3 margin + expected Q4 margin
    #
    # therefore:
    #
    # expected Q4 margin = market expected full-game margin - observed Q3 margin
    #
    # This is NOT a live Q4 line. It is a market-adjustment benchmark.
    df["market_expected_home_q4_margin"] = (
        df["market_expected_home_margin"] - df["home_q3_lead"]
    )

    df["market_residual_home_q4"] = (
        df["home_q4_margin"] - df["market_expected_home_q4_margin"]
    )

    return df


def make_momentum_dataset(df, threshold=THRESHOLD):
    """Create one row per team that qualifies as a >=threshold Q3 leader."""
    rows = []

    for _, game in df.iterrows():
        q3_lead = game["home_q3_lead"]

        if pd.isna(q3_lead):
            continue

        if q3_lead >= threshold:
            rows.append(
                {
                    "season": int(game["season"]),
                    "date": game["date"],
                    "game_home": game["home"],
                    "game_away": game["away"],
                    "team": game["home"],
                    "opponent": game["away"],
                    "team_location": "home",
                    "q3_lead": q3_lead,
                    "q4_margin": game["home_q4_margin"],
                    "market_expected_q4_margin": game[
                        "market_expected_home_q4_margin"
                    ],
                    "market_residual_q4": game["market_residual_home_q4"],
                    "spread": game["spread"],
                    "favorite": game["whos_favored"],
                    "h2_spread": game["h2_spread"],
                    "h2_total": game["h2_total"],
                }
            )

        elif q3_lead <= -threshold:
            rows.append(
                {
                    "season": int(game["season"]),
                    "date": game["date"],
                    "game_home": game["home"],
                    "game_away": game["away"],
                    "team": game["away"],
                    "opponent": game["home"],
                    "team_location": "away",
                    "q3_lead": -q3_lead,
                    "q4_margin": game["away_q4_margin"],
                    "market_expected_q4_margin": -game[
                        "market_expected_home_q4_margin"
                    ],
                    "market_residual_q4": -game["market_residual_home_q4"],
                    "spread": game["spread"],
                    "favorite": game["whos_favored"],
                    "h2_spread": game["h2_spread"],
                    "h2_total": game["h2_total"],
                }
            )

    return pd.DataFrame(rows)


def confidence_interval_win_rate(wins, n, confidence=0.95):
    """Wilson score interval."""
    if n == 0:
        return np.nan, np.nan

    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = wins / n

    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = (
        z
        * math.sqrt((p * (1 - p) / n) + z**2 / (4 * n**2))
        / denominator
    )

    return center - half, center + half


def bootstrap_mean(values, iterations=5000, seed=42):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)
    means = np.empty(iterations)

    for i in range(iterations):
        sample = rng.choice(values, size=len(values), replace=True)
        means[i] = np.mean(sample)

    return (
        float(np.mean(values)),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def print_header(title):
    print()
    print("=" * 105)
    print(title)
    print("=" * 105)


def summarize_market_data(df):
    print_header("DATASET / MARKET COVERAGE")

    print(f"Rows loaded (2019-2023): {len(df):,}")
    print(f"Regulation games:          {len(df):,}")

    print("\nMarket-field availability:")
    for col in ["spread", "total", "moneyline_away", "moneyline_home",
                "h2_spread", "h2_total"]:
        if col in df.columns:
            available = df[col].notna().sum()
            pct = 100 * available / len(df)
            print(f"{col:18s} {available:5d}/{len(df):5d} ({pct:6.2f}%)")

    print("\nRows by season:")
    print(df["season"].value_counts().sort_index().to_string())

    h2 = df["h2_spread"].notna()
    print(
        f"\nH2 spread coverage: {h2.sum():,}/{len(df):,} "
        f"({100*h2.mean():.2f}%)"
    )

    if "season" in df.columns:
        print("\nH2 spread coverage by season:")
        coverage = (
            df.groupby("season")["h2_spread"]
            .agg(["count", "size"])
            .assign(pct=lambda x: 100 * x["count"] / x["size"])
        )
        print(coverage.to_string(float_format=lambda x: f"{x:.2f}"))


def summarize_momentum(momentum):
    print_header(f"LOCKED STRATEGY — >= {THRESHOLD}-POINT LEAD AFTER Q3")

    print(f"Momentum observations: {len(momentum):,}")

    if momentum.empty:
        print("No observations found.")
        return

    wins = (momentum["q4_margin"] < 0).sum()
    losses = (momentum["q4_margin"] > 0).sum()
    ties = (momentum["q4_margin"] == 0).sum()
    n_non_ties = wins + losses

    win_rate = wins / n_non_ties if n_non_ties else np.nan
    lo, hi = confidence_interval_win_rate(wins, n_non_ties)

    q4_mean = momentum["q4_margin"].mean()
    t_stat, p_value = stats.ttest_1samp(
        momentum["q4_margin"].dropna(), 0
    )

    print(f"Fade bets / observations: {len(momentum):,}")
    print(f"Fade wins:                 {wins:,}")
    print(f"Fade losses:               {losses:,}")
    print(f"Q4 ties:                   {ties:,}")
    print(f"Win rate (excluding ties): {win_rate:.3%}")
    print(f"95% CI:                    {lo:.3%} - {hi:.3%}")
    print(f"Average leading-team Q4:   {q4_mean:.3f}")
    print(f"Q4 t-statistic:            {t_stat:.4f}")
    print(f"Q4 p-value:                {p_value:.6g}")

    print("\nBy season:")
    season_rows = []

    for season, group in momentum.groupby("season"):
        wins_s = (group["q4_margin"] < 0).sum()
        losses_s = (group["q4_margin"] > 0).sum()
        non_ties_s = wins_s + losses_s
        win_s = wins_s / non_ties_s if non_ties_s else np.nan

        season_rows.append(
            {
                "season": int(season),
                "N": len(group),
                "wins": wins_s,
                "losses": losses_s,
                "win_rate": win_s,
                "avg_q4": group["q4_margin"].mean(),
            }
        )

    season_df = pd.DataFrame(season_rows).set_index("season")
    print(
        season_df.to_string(
            formatters={
                "win_rate": lambda x: f"{x:.3%}",
                "avg_q4": lambda x: f"{x:.3f}",
            }
        )
    )


def market_adjustment_analysis(momentum):
    print_header("MARKET-ADJUSTED Q4 ANALYSIS")

    m = momentum.dropna(
        subset=["q4_margin", "market_expected_q4_margin"]
    ).copy()

    print(
        "Benchmark definition:\n"
        "  market-implied Q4 margin = market-implied full-game margin - observed Q3 lead"
    )
    print(
        "\nThis is a pregame-market benchmark, NOT a live Q4 sportsbook line."
    )

    print(f"\nObservations with usable full-game market data: {len(m):,}")

    if len(m) == 0:
        return

    m["market_residual_q4"] = (
        m["q4_margin"] - m["market_expected_q4_margin"]
    )

    mean_resid = m["market_residual_q4"].mean()
    t_stat, p_value = stats.ttest_1samp(m["market_residual_q4"], 0)
    mean_boot, ci_low, ci_high = bootstrap_mean(
        m["market_residual_q4"].values
    )

    print(f"Average actual Q4 margin:             {m['q4_margin'].mean():.3f}")
    print(f"Average market-implied Q4 margin:     {m['market_expected_q4_margin'].mean():.3f}")
    print(f"Average Q4 market residual:            {mean_resid:.3f}")
    print(f"Residual t-statistic:                   {t_stat:.4f}")
    print(f"Residual p-value:                       {p_value:.6g}")
    print(
        f"Bootstrap mean residual 95% CI:        "
        f"{ci_low:.3f} - {ci_high:.3f}"
    )

    # A useful interpretation:
    # Negative residual = leading team performed worse than pregame market
    # expected after accounting for the observed Q3 lead.
    underperformed = (m["market_residual_q4"] < 0).sum()
    overperformed = (m["market_residual_q4"] > 0).sum()
    non_ties = underperformed + overperformed

    print(
        f"\nLeading team underperformed market benchmark: "
        f"{underperformed}/{non_ties} "
        f"({underperformed/non_ties:.3%})"
    )

    print("\nBy season:")
    rows = []

    for season, group in m.groupby("season"):
        residual = group["market_residual_q4"]
        t, p = stats.ttest_1samp(residual, 0)

        rows.append(
            {
                "season": int(season),
                "N": len(group),
                "actual_q4": group["q4_margin"].mean(),
                "market_q4": group["market_expected_q4_margin"].mean(),
                "residual": residual.mean(),
                "p_value": p,
            }
        )

    out = pd.DataFrame(rows).set_index("season")

    print(
        out.to_string(
            formatters={
                "actual_q4": lambda x: f"{x:.3f}",
                "market_q4": lambda x: f"{x:.3f}",
                "residual": lambda x: f"{x:.3f}",
                "p_value": lambda x: f"{x:.6g}",
            }
        )
    )


def regression_analysis(df, threshold=THRESHOLD):
    print_header("MARKET-ADJUSTED REGRESSION")

    d = df.dropna(
        subset=[
            "home_q3_lead",
            "home_q4_margin",
            "market_expected_home_margin",
        ]
    ).copy()

    # Model actual Q4 margin as a function of Q3 lead and pregame
    # market expectation for the full-game margin.
    #
    # Q4_home = beta0 + beta1 * Q3_home_lead
    #                   + beta2 * market_expected_full_game_margin + error
    #
    # beta1 < 0 after controlling for the market is especially interesting:
    # it means the reversal is not merely explained by the pregame spread.
    X = np.column_stack(
        [
            np.ones(len(d)),
            d["home_q3_lead"].values,
            d["market_expected_home_margin"].values,
        ]
    )
    y = d["home_q4_margin"].values

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ beta

    n = len(y)
    k = X.shape[1]
    dof = n - k

    mse = np.sum(residuals**2) / dof
    cov = mse * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_values = beta / se
    p_values = 2 * stats.t.sf(np.abs(t_values), dof)

    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r_squared = 1 - ss_res / ss_tot

    print(f"Observations:                       {n:,}")
    print(f"Q3 lead coefficient:                {beta[1]:.5f}")
    print(f"Q3 lead std. error:                 {se[1]:.5f}")
    print(f"Q3 lead t-stat:                     {t_values[1]:.4f}")
    print(f"Q3 lead p-value:                    {p_values[1]:.6g}")
    print(f"Pregame market coefficient:         {beta[2]:.5f}")
    print(f"Pregame market p-value:             {p_values[2]:.6g}")
    print(f"Intercept:                           {beta[0]:.5f}")
    print(f"R-squared:                           {r_squared:.5f}")

    print(
        "\nInterpretation:\n"
        "The Q3 coefficient measures the relationship between the size of\n"
        "the lead and Q4 performance while controlling for the pregame\n"
        "market's expected full-game margin."
    )


def h2_market_diagnostic(momentum):
    print_header("SECOND-HALF MARKET DIAGNOSTIC")

    h = momentum.dropna(subset=["h2_spread"]).copy()

    print(f"Momentum observations with H2 spread: {len(h):,}")

    if h.empty:
        print("No H2 observations available.")
        return

    print(f"Mean H2 spread magnitude: {h['h2_spread'].mean():.3f}")
    print(f"Median H2 spread magnitude: {h['h2_spread'].median():.3f}")
    print(f"Std. dev. H2 spread magnitude: {h['h2_spread'].std():.3f}")

    print(
        "\nIMPORTANT LIMITATION:\n"
        "The dataset documents h2_spread as the second-half point spread,\n"
        "but does not provide a separately documented H2 favorite/side.\n"
        "Therefore this script does NOT treat h2_spread as a directional\n"
        "betting line and does not calculate an H2 betting ROI."
    )

    print("\nH2 spread magnitude by season:")
    out = (
        h.groupby("season")["h2_spread"]
        .agg(["count", "mean", "median", "std"])
    )
    print(out.to_string(float_format=lambda x: f"{x:.3f}"))


def compare_thresholds(df):
    """Show whether the market-adjusted residual strengthens with lead size."""
    print_header("THRESHOLD ROBUSTNESS — MARKET-ADJUSTED RESIDUAL")

    rows = []

    for threshold in range(5, 21):
        momentum = make_momentum_dataset(df, threshold)

        if momentum.empty:
            continue

        usable = momentum.dropna(
            subset=["q4_margin", "market_expected_q4_margin"]
        ).copy()

        if len(usable) < 30:
            continue

        residual = (
            usable["q4_margin"]
            - usable["market_expected_q4_margin"]
        )

        t_stat, p_value = stats.ttest_1samp(residual, 0)

        rows.append(
            {
                "threshold": threshold,
                "N": len(usable),
                "actual_q4": usable["q4_margin"].mean(),
                "market_q4": usable["market_expected_q4_margin"].mean(),
                "residual": residual.mean(),
                "p_value": p_value,
            }
        )

    out = pd.DataFrame(rows)

    print(
        out.to_string(
            index=False,
            formatters={
                "actual_q4": lambda x: f"{x:.3f}",
                "market_q4": lambda x: f"{x:.3f}",
                "residual": lambda x: f"{x:.3f}",
                "p_value": lambda x: f"{x:.6g}",
            },
        )
    )


def main():
    print_header("NBA Q3 MOMENTUM REVERSAL — MARKET VALIDATION")

    print(
        f"Locked research threshold: {THRESHOLD} points\n"
        "Training/validation/test design from the main analysis:\n"
        "  Training:   2019-2021\n"
        "  Validation: 2022\n"
        "  Test:       2023"
    )

    df = load_data()
    df = prepare_data(df)

    summarize_market_data(df)

    momentum = make_momentum_dataset(df, THRESHOLD)

    summarize_momentum(momentum)
    market_adjustment_analysis(momentum)
    regression_analysis(df, THRESHOLD)
    h2_market_diagnostic(momentum)
    compare_thresholds(df)

    print_header("RESEARCH CONCLUSION")

    print(
        "This analysis does NOT claim a tradable live-Q4 ROI because the\n"
        "available dataset does not provide a directional Q4/live spread.\n"
        "Instead, it tests whether the Q3 reversal survives adjustment for\n"
        "the pregame sportsbook market."
    )

    print(
        "\nNext step after this diagnostic:\n"
        "Obtain a historical live/closing Q4 or second-half line with the\n"
        "team side explicitly identified. Then perform the true market\n"
        "backtest using the actual line and price."
    )


if __name__ == "__main__":
    main()
