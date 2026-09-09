"""
quarter_data.py

Downloads NBA play-by-play data from shufinskiy/nba_data
and constructs a game-level Q1-Q4 score dataset.

Output:
    quarter_scores_2019_2023.csv
"""

from io import BytesIO
import tarfile

import pandas as pd
import requests


SEASONS = [2019, 2020, 2021, 2022, 2023]

OUTPUT_FILE = "quarter_scores_2019_2023.csv"

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "shufinskiy/nba_data/main/"
)


def download_file(url):
    """Download a file from GitHub."""

    response = requests.get(
        url,
        timeout=120
    )

    response.raise_for_status()

    return response.content


def load_nba_data(season):
    """Download one season of NBA play-by-play data."""

    print(f"Loading season {season}...")

    list_url = BASE_URL + "list_data.txt"

    content = download_file(list_url)

    text = content.decode("utf-8")

    lines = text.splitlines()

    target_name = f"nbastats_{season}"

    location = None

    for line in lines:

        if "=" not in line:
            continue

        name, value = line.split("=", 1)

        name = name.strip()
        value = value.strip()

        if name == target_name:

            location = value

            break

    if location is None:

        raise RuntimeError(
            f"Could not find {target_name} in list_data.txt"
        )

    if (
        location.startswith("http://")
        or location.startswith("https://")
    ):

        data_url = location

    else:

        data_url = (
            BASE_URL
            + location.lstrip("/")
        )

    print("  Downloading data...")

    archive_bytes = download_file(
        data_url
    )

    print(
        f"  Downloaded "
        f"{len(archive_bytes) / 1024 / 1024:.1f} MB."
    )

    try:

        with tarfile.open(
            fileobj=BytesIO(archive_bytes),
            mode="r:*"
        ) as archive:

            members = archive.getmembers()

            csv_members = [
                member
                for member in members
                if member.name.lower().endswith(".csv")
            ]

            if not csv_members:

                raise RuntimeError(
                    "No CSV file found inside archive."
                )

            member = max(
                csv_members,
                key=lambda x: x.size
            )

            print(
                f"  Extracting {member.name}..."
            )

            extracted = archive.extractfile(
                member
            )

            if extracted is None:

                raise RuntimeError(
                    "Could not extract CSV."
                )

            df = pd.read_csv(
                extracted
            )

    except tarfile.ReadError:

        raise RuntimeError(
            "Downloaded file is not a readable "
            "tar archive."
        )

    print(
        f"  Loaded "
        f"{len(df):,} play-by-play rows."
    )

    print(
        f"  Columns found: "
        f"{list(df.columns)[:15]}"
    )

    return df


def parse_score(score):

    """
    Parse the NBA SCORE column.

    Example:
        '101 - 96'

    returns:
        (101, 96)

    Returns (None, None) if the score cannot
    be parsed.
    """

    if pd.isna(score):

        return None, None

    score = str(score).strip()

    if not score:

        return None, None

    # SCORE normally looks like:
    #
    # 101 - 96
    #
    # Split around the dash.

    parts = score.split("-")

    if len(parts) != 2:

        return None, None

    try:

        home_score = int(
            parts[0].strip()
        )

        away_score = int(
            parts[1].strip()
        )

        return home_score, away_score

    except ValueError:

        return None, None


def extract_quarter_scores(df):

    """
    Convert play-by-play data into one row per game.

    Quarter scores are reconstructed from the cumulative
    SCORE column at the end of each quarter.
    """

    game_col = "GAME_ID"

    period_col = "PERIOD"

    score_col = "SCORE"

    if game_col not in df.columns:

        raise RuntimeError(
            "GAME_ID column not found."
        )

    if period_col not in df.columns:

        raise RuntimeError(
            "PERIOD column not found."
        )

    if score_col not in df.columns:

        raise RuntimeError(
            "SCORE column not found."
        )

    results = []

    for game_id, game in df.groupby(
        game_col,
        sort=False
    ):

        game = game.copy()

        game[period_col] = pd.to_numeric(
            game[period_col],
            errors="coerce"
        )

        # Only regulation quarters.
        game = game[
            game[period_col].between(1, 4)
        ]

        if game.empty:

            continue

        quarter_end_scores = {}

        valid_game = True

        for quarter in range(1, 5):

            quarter_events = game[
                game[period_col] == quarter
            ]

            if quarter_events.empty:

                valid_game = False

                break

            # Find the final valid SCORE recorded
            # during this quarter.
            end_home = None
            end_away = None

            for score in reversed(
                quarter_events[score_col].tolist()
            ):

                home_score, away_score = parse_score(
                    score
                )

                if (
                    home_score is not None
                    and away_score is not None
                ):

                    end_home = home_score
                    end_away = away_score

                    break

            if (
                end_home is None
                or end_away is None
            ):

                valid_game = False

                break

            quarter_end_scores[
                quarter
            ] = (
                end_home,
                end_away
            )

        if not valid_game:

            continue

        # Cumulative scores at the end of each quarter.
        q1_home, q1_away = quarter_end_scores[1]
        q2_home, q2_away = quarter_end_scores[2]
        q3_home, q3_away = quarter_end_scores[3]
        q4_home, q4_away = quarter_end_scores[4]

        # Convert cumulative scores into
        # individual quarter scores.

        home_q1 = q1_home
        home_q2 = q2_home - q1_home
        home_q3 = q3_home - q2_home
        home_q4 = q4_home - q3_home

        away_q1 = q1_away
        away_q2 = q2_away - q1_away
        away_q3 = q3_away - q2_away
        away_q4 = q4_away - q3_away

        # Reject impossible observations.
        quarter_values = [
            home_q1,
            home_q2,
            home_q3,
            home_q4,
            away_q1,
            away_q2,
            away_q3,
            away_q4
        ]

        if any(
            value < 0
            for value in quarter_values
        ):

            continue

        results.append(
            {
                "game_id": game_id,
                "home_q1": home_q1,
                "home_q2": home_q2,
                "home_q3": home_q3,
                "home_q4": home_q4,
                "away_q1": away_q1,
                "away_q2": away_q2,
                "away_q3": away_q3,
                "away_q4": away_q4
            }
        )

    return pd.DataFrame(
        results
    )


def validate_dataset(df):

    required = [
        "game_id",
        "home_q1",
        "home_q2",
        "home_q3",
        "home_q4",
        "away_q1",
        "away_q2",
        "away_q3",
        "away_q4"
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise RuntimeError(
            f"Missing required columns: {missing}"
        )

    df = df.dropna(
        subset=required
    ).copy()

    score_columns = [
        "home_q1",
        "home_q2",
        "home_q3",
        "home_q4",
        "away_q1",
        "away_q2",
        "away_q3",
        "away_q4"
    ]

    for column in score_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=score_columns
    )

    for column in score_columns:

        df = df[
            df[column] >= 0
        ]

    df["home_final"] = (
        df["home_q1"]
        + df["home_q2"]
        + df["home_q3"]
        + df["home_q4"]
    )

    df["away_final"] = (
        df["away_q1"]
        + df["away_q2"]
        + df["away_q3"]
        + df["away_q4"]
    )

    df = df.drop_duplicates(
        subset=["game_id"]
    )

    return df


def main():

    all_seasons = []

    for season in SEASONS:

        try:

            pbp = load_nba_data(
                season
            )

            season_games = extract_quarter_scores(
                pbp
            )

            if season_games.empty:

                print(
                    f"WARNING: No games extracted "
                    f"for {season}."
                )

                continue

            season_games["season"] = season

            print(
                f"  Extracted "
                f"{len(season_games):,} games."
            )

            all_seasons.append(
                season_games
            )

        except Exception as error:

            print(
                f"\nERROR while processing "
                f"{season}:"
            )

            print(error)

            raise

    if not all_seasons:

        raise RuntimeError(
            "No season data was successfully processed."
        )

    combined = pd.concat(
        all_seasons,
        ignore_index=True
    )

    combined = validate_dataset(
        combined
    )

    combined = combined.sort_values(
        ["season", "game_id"]
    ).reset_index(
        drop=True
    )

    columns = [
        "game_id",
        "season",
        "home_q1",
        "home_q2",
        "home_q3",
        "home_q4",
        "away_q1",
        "away_q2",
        "away_q3",
        "away_q4",
        "home_final",
        "away_final"
    ]

    combined = combined[
        columns
    ]

    combined.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 60)
    print("QUARTER DATASET CREATED")
    print("=" * 60)

    print(
        f"Total games: "
        f"{len(combined):,}"
    )

    print(
        f"Output: {OUTPUT_FILE}"
    )

    print("\nGames by season:")

    print(
        combined.groupby("season")
        .size()
        .to_string()
    )

    print("\nFirst five games:")

    print(
        combined.head().to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()