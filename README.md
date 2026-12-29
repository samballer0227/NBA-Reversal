# NBA Q3 Momentum Reversal Analysis

A quantitative research and market-validation project investigating whether NBA teams holding large cumulative leads after three quarters systematically underperform in the fourth quarter (Q4).

## Overview

Using historical play-by-play, quarter-score, and sportsbook betting data (2019–2023 seasons), this repository tests a "fade the leader" Q4 reversal hypothesis through a structured out-of-sample workflow:

1. **Data Pipeline (`quarter_data.py`)**: Downloads NBA play-by-play archives (`shufinskiy/nba_data`), reconstructs regulation quarter-by-quarter scores (`Q1`–`Q4`), validates non-negative scores, and outputs `quarter_scores_2019_2023.csv`.
2. **Statistical Analysis & Backtesting (`analysis.py`)**:
   - Filters out overtime games and calculates cumulative Q3 lead (`Q1 + Q2 + Q3` margin).
   - Splits data chronologically: **Training (2019–2021)**, **Validation (2022)**, and **Out-of-Sample Test (2023)**.
   - Evaluates Q3-lead thresholds from 1 to 20 points with Wilson score 95% confidence intervals, one-sample *t*-tests, and a flat `-110` odds backtest.
   - Fits an OLS regression (`Q4 margin ~ Q3 lead magnitude + Home`) and computes bootstrapped ROI CIs, max drawdown, longest losing streak, volatility, and Sharpe ratio.
3. **Market-Adjusted Validation (`market_analysis.py`)**:
   - Tests whether the `>= 20`-point cumulative Q3-lead effect is already explained by the pregame sportsbook spread (`nba_2008-2026.csv`).
   - Computes a pregame market-implied Q4 benchmark (`expected full-game margin - observed Q3 lead`) and evaluates the actual Q4 residual across seasons and thresholds.
   - Runs a market-adjusted OLS regression controlling for the pregame full-game spread.
4. **Live Market & EV Utilities (`sportsgameodds.py`, `strategy.py`, `test_strategy.py`)**:
   - Fetches available live Q4 spread markets via the SportsGameOdds v2 API.
   - Calculates implied break-even probability, edge, and expected value (EV) per `$1` wagered given American odds and a signal threshold.

## Repository Structure

├── analysis.py                  # Core threshold sweep, regression, and out-of-sample backtest
├── market_analysis.py           # Pregame market-adjustment diagnostic (filters overtime with == 0)
├── quarter_data.py              # Downloads & builds Q1–Q4 score dataset from play-by-play data
├── sportsgameodds.py            # SportsGameOdds v2 API client for NBA Q4 spread markets
├── strategy.py                  # Signal generator, implied probability, and EV calculations
├── test_strategy.py             # Example script demonstrating signal & EV evaluation
├── nba_2008-2026.csv            # Historical NBA scores and betting odds dataset
└── quarter_scores_2019_2023.csv # Generated regulation quarter-by-quarter score dataset

## Tech Stack

- **Python 3**
- **Data & Math:** `pandas`, `numpy`, `scipy`
- **Data Ingestion:** `requests`, `tarfile`

## Setup & Usage

### 1. Install dependencies
```bash
pip install pandas numpy scipy requests
