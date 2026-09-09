THRESHOLD = 10
HISTORICAL_WIN_RATE = 0.5614


def implied_probability(american_odds):
    """
    Convert American odds to break-even probability.
    """

    if american_odds < 0:
        return -american_odds / (-american_odds + 100)

    return 100 / (american_odds + 100)


def calculate_ev(win_probability, american_odds):
    """
    Expected profit per $1 wagered.

    Example:
        56.14% probability at -110
        -> positive expected value
    """

    if american_odds < 0:
        profit_if_win = 100 / abs(american_odds)
    else:
        profit_if_win = american_odds / 100

    loss_if_lose = 1

    ev = (
        win_probability * profit_if_win
        - (1 - win_probability) * loss_if_lose
    )

    return ev


def find_q3_signal(home_q3, away_q3):
    """
    Determine whether our Q3 fade strategy produces a signal.

    Returns None if neither team has a >= threshold lead.
    """

    home_margin = home_q3 - away_q3
    away_margin = away_q3 - home_q3

    if home_margin >= THRESHOLD:
        return {
            "team": "home",
            "opponent": "away",
            "q3_margin": home_margin
        }

    if away_margin >= THRESHOLD:
        return {
            "team": "away",
            "opponent": "home",
            "q3_margin": away_margin
        }

    return None


def evaluate_q4_market(american_odds):
    """
    Evaluate whether our historical model has positive EV
    at the current sportsbook price.
    """

    break_even = implied_probability(american_odds)

    ev = calculate_ev(
        HISTORICAL_WIN_RATE,
        american_odds
    )

    return {
        "model_probability": HISTORICAL_WIN_RATE,
        "break_even_probability": break_even,
        "edge": HISTORICAL_WIN_RATE - break_even,
        "expected_value": ev
    }